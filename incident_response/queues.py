"""Build CESAL's anomaly queues from the HDFS collaborative LAD outputs (paper Sec. 3.1).

A test block is detected as abnormal when CESAL's final block decision (edge Q-BAT, with the
routed blocks decided by the cloud BAT) flags it. Each detected block becomes an incident record:

  Q_C  queue_cloud.csv   the block was verified by the cloud-side BAT
  Q_E  queue_edge.csv    the block was decided locally by the edge-side Q-BAT

Records hold the block ID, its template events in log order (data/HDFS/test_blocks.csv, written by
tools/build_hdfs.py) and detection metadata. `ground_truth` (1 = abnormal block) is kept for
evaluation only.

Usage (from project root):
  python -m incident_response.queues --config configs/llm/hdfs.yaml
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cesal_core.utils import steps
from cesal_core.utils.config import load_config, setup_logging
from cesal_core.utils.steps import StepReporter

_ABOUT = """
Turn raw detections into incidents, classify each one, and select a response.

Flagged blocks are filed into two queues: Q_E for what the edge tier decided
alone, Q_C for what the cloud tier confirmed. Each queued block is then
matched against a library of known incident types; anything matching none of
them is kept as unknown and referred to an analyst. Known types map to a
predefined response workflow, whose higher-risk actions require administrator
approval.
"""

QUEUE_FILES = {"edge": "queue_edge.csv", "cloud": "queue_cloud.csv"}
BLOCKS_FILE = "test_blocks.csv"   # one row per test block, in the order the detector scores them


def load_blocks(data_path: str) -> pd.DataFrame:
    """The test blocks: BlockId, events in log order ("E5 E22 ..."), n_events, label."""
    path = os.path.join(data_path, BLOCKS_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found — build the HDFS data first: python run.py data hdfs")
    return pd.read_csv(path)


def final_predictions(out_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-block edge decisions, final hybrid decisions and the routed-to-cloud mask
    (as cesal_inference_pipeline/cloud_runner.py combines them)."""
    edge = np.load(os.path.join(out_dir, "edge_preds_raw.npy")).astype(np.int8)
    routed = np.zeros(len(edge), dtype=bool)
    hybrid = edge.copy()
    ri_path, cp_path = os.path.join(out_dir, "routed_indices.npy"), os.path.join(out_dir, "cloud_preds.npy")
    if os.path.exists(ri_path) and os.path.exists(cp_path):
        cloud = np.load(cp_path).astype(np.int8)
        used = np.load(ri_path)[:len(cloud)]
        hybrid[used] = cloud
        routed[used] = True
    else:
        logging.warning("No cloud predictions in %s — queues use edge predictions only.", out_dir)
    return edge, hybrid, routed


def build_queues(blocks: pd.DataFrame, ground_truth: np.ndarray, edge: np.ndarray,
                 hybrid: np.ndarray, routed: np.ndarray, energy: np.ndarray) -> pd.DataFrame:
    if not (len(blocks) == len(hybrid) == len(ground_truth)):
        raise ValueError(f"{len(blocks):,} test blocks, but {len(hybrid):,} block decisions: the detection "
                         "outputs do not belong to this data folder.")
    if not np.array_equal(blocks["label"].to_numpy(), ground_truth):
        raise ValueError("test_blocks.csv labels differ from the detector's ground truth.")
    rows = []
    for i in np.flatnonzero(hybrid == 1):
        rows.append({
            "block_index": int(i),
            "block_id": blocks["BlockId"].iat[i],
            "queue": "cloud" if routed[i] else "edge",
            "template_sequence": blocks["events"].iat[i],
            "n_events": int(blocks["n_events"].iat[i]),
            "edge_decision": int(edge[i]),
            "edge_energy": json.dumps([round(float(v), 6) for v in energy[i]]),
            "ground_truth": int(ground_truth[i]),
        })
    return pd.DataFrame(rows, columns=["block_index", "block_id", "queue", "template_sequence", "n_events",
                                       "edge_decision", "edge_energy", "ground_truth"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CESAL anomaly queues from HDFS detection outputs.")
    parser.add_argument("--config", default="configs/llm/hdfs.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    det_cfg = load_config(cfg["detection_config"])
    data_path, out_dir = det_cfg["data_path"], det_cfg["output_dir"]

    rep = StepReporter("respond", dataset=det_cfg.get("dataset", "HDFS"),
                       steps=steps.RESPOND_STEPS, about=_ABOUT)

    with rep.step("queue") as st:
        st.phase("reading the detector predictions")
        blocks = load_blocks(data_path)
        edge, hybrid, routed = final_predictions(out_dir)
        ground_truth = np.load(os.path.join(out_dir, "ground_truth.npy")).astype(int)
        energy = np.load(os.path.join(out_dir, "energy_matrix.npy"), mmap_mode="r")
        st.detail("test blocks", f"{len(blocks):,}")
        st.detail("blocks flagged", f"{int(hybrid.sum()):,}")
        # routed counts every block sent to the cloud, not just the flagged ones.
        st.detail("blocks re-verified in cloud", f"{int(routed.sum()):,}")

        st.phase("queueing each detected block by originating tier")
        records = build_queues(blocks, ground_truth, edge, hybrid, routed, energy)
        os.makedirs(cfg["queue_dir"], exist_ok=True)
        counts = {}
        pad = " " * (steps.body_indent() or 3)
        logging.info("%s%-8s%12s%16s%14s", pad,
                     "queue", "incidents", "truly abnormal", "false alarms")
        for queue, fname in QUEUE_FILES.items():
            part = records[records["queue"] == queue]
            path = os.path.join(cfg["queue_dir"], fname)
            part.to_csv(path, index=False)
            counts[queue] = len(part)
            logging.info("%s%-8s%12s%16s%14s", pad, queue, f"{len(part):,}",
                         f"{int(part['ground_truth'].sum()):,}",
                         f"{int((part['ground_truth'] == 0).sum()):,}")
        missed = int(ground_truth.sum() - records["ground_truth"].sum())
        if missed:
            st.warn(f"{missed} abnormal blocks were not detected.")

        st.outcome(**{
            "incidents queued": len(records),
            "caught at the edge": counts.get("edge", 0),
            "verified in the cloud": counts.get("cloud", 0),
            "unique sequences": records["template_sequence"].nunique(),
        })

    # Steps 2-4 run in process_queues.py; the handoff makes them one numbered run.
    handoff = os.environ.get("CESAL_STEP_HANDOFF") or os.path.join(
        cfg["queue_dir"], ".run_steps.json")
    rep.export(handoff)
    logging.info("")
    logging.info("   Queues built — handing over to the classification step.")
    logging.info("")


if __name__ == "__main__":
    setup_logging("queues")
    main()
