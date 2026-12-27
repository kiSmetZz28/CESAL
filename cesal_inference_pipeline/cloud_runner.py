#!/usr/bin/env python3
"""Cloud inference phase — runs in the cloud conda env (cesal-cloud).

Reads the intermediate files saved by the edge phase (cesal_inference_pipeline/run.py) and
runs the BAT ensemble on the routed blocks, then merges the verdicts.

Usage (from project root):
    python cesal_inference_pipeline/cloud_runner.py --config outputs/os/s59/detect/effective_config.yaml
"""
import argparse
import logging
import os
import sys
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="CESAL cloud inference phase.")
    parser.add_argument("--config", required=True, help="Inference YAML config path.")
    args = parser.parse_args()

    os.chdir(str(ROOT))

    from cesal_core.utils import steps
    from cesal_core.utils.config import load_config, setup_logging
    from cesal_core.utils.metrics import evaluate
    from cesal_core.utils.steps import StepReporter
    from cesal_inference_pipeline import lad_bat_cloud

    setup_logging("cloud")
    cfg      = load_config(args.config)
    dataset  = cfg["dataset"]
    out_base = cfg["output_dir"]

    # When spawned by the edge runner, continue that run's numbering and summary.
    # Run standalone, this starts a fresh report in which steps 1-2 show as not run.
    rep = StepReporter("infer", dataset=dataset, steps=steps.INFER_STEPS,
                       adopt=os.environ.get("CESAL_STEP_HANDOFF", ""))

    def _load(fname: str) -> np.ndarray:
        path = os.path.join(out_base, fname)
        if not os.path.exists(path):
            logging.error(
                "Required file not found: %s\n"
                "Run the edge phase first (Phase 1/2).", path
            )
            sys.exit(1)
        return np.load(path)

    ground_truth   = _load("ground_truth.npy")
    routed_indices = _load("routed_indices.npy")
    edge_preds_raw = _load("edge_preds_raw.npy")

    cloud_cfg = cfg.get("cloud")
    if not cloud_cfg:
        reason = "No 'cloud' section in the config — nothing to re-check."
        rep.skip("cloud", reason)
        rep.skip("hybrid", reason)
        rep.finish(outputs=out_base)
        return

    # routed_indices are blocks, each routed whole (all its inputs) with its real-event mask.
    windows = _load("routed_windows.npy")
    masks = _load("routed_masks.npy")
    # Present when a routed block spans several inputs (block_chunk): each input's routed block.
    groups_path = os.path.join(out_base, "routed_groups.npy")
    groups = np.load(groups_path) if os.path.exists(groups_path) else None

    if len(windows) == 0:
        reason = "No routed blocks reached the cloud, so there is nothing to re-check."
        rep.skip("cloud", reason)
        rep.skip("hybrid", reason)
        rep.finish(outputs=out_base)
        return

    cloud_cfg.setdefault("dataset", dataset)
    cloud_cfg.setdefault("win_size", cfg["win_size"])
    cloud_cfg.setdefault("input_c", windows.shape[2])

    # ── Step 3: Cloud BAT verification ────────────────────────────────────
    with rep.step("cloud"):
        cloud_preds = lad_bat_cloud.run(windows, cloud_cfg, real_mask=masks, groups=groups)
        np.save(os.path.join(out_base, "cloud_preds.npy"), cloud_preds)

    # ── Step 4: Hybrid merge & final scoring ──────────────────────────────
    with rep.step("hybrid") as st:
        edge_flagged = int(edge_preds_raw.sum())

        st.phase("superseding edge verdicts with cloud verdicts")
        # One verdict per routed block replaces the edge's verdict for that block.
        hybrid_preds = edge_preds_raw.copy()
        hybrid_preds[routed_indices] = cloud_preds
        st.detail("edge verdicts replaced", len(routed_indices))

        hybrid_flagged = int(hybrid_preds.sum())
        st.phase("scoring the merged prediction against ground truth")
        # One decision per block: no detection spreads across blocks.
        np.save(os.path.join(out_base, "hybrid_preds.npy"), hybrid_preds)
        evaluate(ground_truth, hybrid_preds, prefix="Hybrid")

        st.outcome(**{
            "flagged by edge alone": edge_flagged,
            "flagged after cloud": hybrid_flagged,
            "net change": f"{hybrid_flagged - edge_flagged:+,}",
            "scored blocks": len(hybrid_preds),
        })

    rep.finish(outputs=out_base)


if __name__ == "__main__":
    main()
