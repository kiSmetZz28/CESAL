"""Inference pipeline orchestrator.

1. edge   : the Q-BAT trio scores every test block          [cesal-edge]
2. route  : Mahalanobis routing selects blocks              [cesal-edge]
3. cloud  : BAT re-scores the routed blocks                 [cesal-cloud, subprocess]
4. hybrid : merge predictions and report metrics            [cesal-cloud, subprocess]

Steps 3-4 run cloud_runner.py under the interpreter from _detect_cloud_python().
"""
import argparse
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import yaml

from cesal_core.data.loaders import get_loader_segment
from cesal_core.utils import steps
from cesal_core.utils.config import load_config, setup_logging
from cesal_core.utils.energy import split_blocks
from cesal_core.utils.io import mkdir
from cesal_core.utils.metrics import evaluate
from cesal_core.utils.steps import StepReporter
from cesal_inference_pipeline import lad_qbat_edge
from cesal_inference_pipeline.routing import compute_inv_cov, select_indices_by_distance

# lad_bat_cloud is NOT imported here — BAT models always run in the cesal-cloud env.


_ABOUT = """
Run the full CESAL detection pipeline: edge detection, uncertainty routing,
cloud verification, and the merge of the two.

The quantized Q-BAT trio scores every test block. Distance-based routing selects a
share of the blocks for the full-precision BAT ensemble. Cloud-verified blocks
receive BAT verdicts; the remaining blocks keep their edge verdicts.
"""


def conda_env_python(name: str) -> str:
    """The python of conda environment `name` (under the active conda's base, else ~/miniconda3,
    ~/miniforge3 or ~/anaconda3), or '' when there is none."""
    bases = [Path(os.environ["CONDA_EXE"]).resolve().parents[1]] if os.environ.get("CONDA_EXE") else []
    bases += [Path.home() / base for base in ("miniconda3", "miniforge3", "anaconda3")]
    for base in bases:
        candidate = base / "envs" / name / "bin" / "python"
        if candidate.exists():
            return str(candidate)
    return ""


def _detect_cloud_python() -> str:
    """cesal-cloud interpreter: $CESAL_CLOUD_PYTHON, else the conda environment cesal-cloud,
    else sys.executable (single-environment setups)."""
    return os.environ.get("CESAL_CLOUD_PYTHON") or conda_env_python("cesal-cloud") or sys.executable


def _load_edge_result(cfg: dict, source_dir: str) -> lad_qbat_edge.EdgeResult:
    """Rebuild an EdgeResult from a previous run's arrays. The edge scan (the costliest
    stage) does not depend on the routing ratio; only the test inputs are re-built,
    since the routed blocks are cut from them."""
    import yaml as _yaml

    energy = np.load(os.path.join(source_dir, 'energy_matrix.npy'))
    preds  = np.load(os.path.join(source_dir, 'edge_preds_raw.npy'))
    gt     = np.load(os.path.join(source_dir, 'ground_truth.npy'))

    thresh_path = cfg['threshold_output']
    stored = {e['name']: float(e['threshold'])
              for e in (_yaml.safe_load(open(thresh_path)) or {}).get('models', [])}
    thresholds = np.array([stored[m['name']] for m in cfg.get('edge_models', [])
                           if m['name'] in stored], dtype=float)

    loader = get_loader_segment(cfg, 'test')
    windows = np.concatenate([x.numpy() for x, _ in loader], axis=0)
    real_mask = loader.dataset.window_targets >= 0
    groups = getattr(getattr(loader, 'dataset', None), 'input_groups', None)
    groups = np.asarray(groups) if split_blocks(groups) else None

    return lad_qbat_edge.EdgeResult(
        predictions=preds, ground_truth=gt, energy_matrix=energy,
        train_energy_matrix=energy, thresholds=thresholds, test_windows=windows,
        real_mask=real_mask, input_groups=groups,
    )


def run_inference(
    inference_config_path: str,
    ratio: Optional[float] = None,
    distance: Optional[str] = None,
    output_dir: Optional[str] = None,
    reuse_edge_from: Optional[str] = None,
) -> None:
    """Run the inference pipeline for one dataset (configs/inference/*.yaml).

    ``ratio`` (the paper's routing ratio), ``distance`` ('ma'/'eu') and ``output_dir``
    override the config; ``reuse_edge_from`` reuses a previous run's edge scan.
    """
    cfg      = load_config(inference_config_path)
    dataset  = cfg['dataset']
    if ratio is not None:
        cfg['routing_tolerance'] = ratio
    if distance is not None:
        cfg['routing_distance'] = distance
    if output_dir is not None:
        cfg['output_dir'] = output_dir
    out_base = cfg['output_dir']
    mkdir(out_base)

    # The cloud stage runs as a subprocess and reads the config itself, so the
    # overrides have to reach it on disk; this also records exactly what ran.
    effective_cfg_path = os.path.join(out_base, 'effective_config.yaml')
    with open(effective_cfg_path, 'w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    rep = StepReporter("infer", dataset=dataset, steps=steps.INFER_STEPS,
                       about=_ABOUT)

    # ── Step 1: Edge Q-BAT inference ──────────────────────────────────────
    if reuse_edge_from:
        rep.skip("edge", f"Reusing the edge scan already computed in {reuse_edge_from} "
                         f"— it does not depend on the routing ratio.")
        result = _load_edge_result(cfg, reuse_edge_from)
        for name in ('edge_preds_raw.npy', 'ground_truth.npy', 'energy_matrix.npy'):
            src = os.path.join(reuse_edge_from, name)
            if os.path.exists(src) and os.path.abspath(reuse_edge_from) != os.path.abspath(out_base):
                shutil.copyfile(src, os.path.join(out_base, name))
    else:
        with rep.step("edge") as st:
            st.detail("config", inference_config_path)
            result = lad_qbat_edge.run(cfg)

            # One decision per block: no detection spreads across blocks.
            np.save(os.path.join(out_base, 'edge_preds_raw.npy'), result.predictions)
            np.save(os.path.join(out_base, 'ground_truth.npy'),   result.ground_truth)
            np.save(os.path.join(out_base, 'energy_matrix.npy'),  result.energy_matrix)
            evaluate(result.ground_truth, result.predictions, prefix="Edge")

    # ── Step 2: Mahalanobis routing ───────────────────────────────────────
    tolerance     = cfg.get('routing_tolerance', 0.1)
    distance_type = cfg.get('routing_distance', 'ma')
    routed_indices: list = []

    with rep.step("route") as st:
        st.detail("distance", "Mahalanobis" if distance_type == "ma" else "Euclidean")
        st.detail("tolerance", f"{tolerance * 100:.0f}% of blocks")

        # Routing on the blocks' score vectors → routed_indices are block indices.
        if result.energy_matrix.shape[1] >= 2:
            try:
                st.phase("estimating the score covariance from the edge block scores")
                _, inv_cov = compute_inv_cov(result.train_energy_matrix)
                st.phase("computing each block-score vector's distance from the thresholds")
                routed_indices = select_indices_by_distance(
                    test_scores=result.energy_matrix,
                    thresholds=result.thresholds,
                    inv_covmat=inv_cov,
                    distance_type=distance_type,
                    tolerance=tolerance,
                )
            except np.linalg.LinAlgError:
                st.warn("Covariance matrix is singular; routing all predicted anomalies instead.")
                routed_indices = list(np.where(result.predictions == 1)[0])
        else:
            st.note("Only one edge learner is configured; falling back to a "
                    "single-score margin.")
            margin  = result.energy_matrix[:, 0] - result.thresholds[0]
            n_route = max(1, int(len(margin) * tolerance))
            routed_indices = sorted(np.argsort(margin)[-n_route:].tolist())

        st.phase("collecting the routed blocks for cloud verification")
        np.save(
            os.path.join(out_base, 'routed_indices.npy'),
            np.array(routed_indices, dtype=int),
        )

        # routed_indices are blocks, sent whole with their real-event masks; the cloud's block
        # verdict replaces the edge's. A block cut into several inputs (block_chunk) sends all
        # of them, and routed_groups.npy maps each input to its routed block.
        if routed_indices:
            inputs = np.asarray(routed_indices)
            if result.input_groups is not None:
                rank = np.full(int(result.input_groups[-1]) + 1, -1)
                rank[inputs] = np.arange(len(inputs))
                inputs = np.where(rank[result.input_groups] >= 0)[0]
                np.save(os.path.join(out_base, 'routed_groups.npy'), rank[result.input_groups[inputs]])
            else:
                stale = os.path.join(out_base, 'routed_groups.npy')
                if os.path.exists(stale):
                    os.remove(stale)
            np.save(os.path.join(out_base, 'routed_windows.npy'),
                    result.test_windows[inputs].astype(np.float32))
            np.save(os.path.join(out_base, 'routed_masks.npy'), result.real_mask[inputs])

        n_total = len(result.predictions)
        st.outcome(**{
            "blocks considered": n_total,
            "routed to cloud": f"{len(routed_indices):,} "
                               f"({len(routed_indices) / max(n_total, 1) * 100:.1f}%)",
            "kept at edge": n_total - len(routed_indices),
        })

    # ── Steps 3+4: Cloud BAT inference + hybrid merge ──────────────────────

    # A caller that sets CESAL_STEP_HANDOFF runs cloud_runner.py itself: hand the steps
    # over instead of reporting 3-4 as skipped.
    external_handoff = os.environ.get("CESAL_STEP_HANDOFF")

    cloud_cfg = cfg.get('cloud')
    if not cloud_cfg:
        if external_handoff:
            rep.export(external_handoff)
            logging.info("")
            logging.info("   Steps 1-2 complete — handing over to the cloud environment.")
            return
        reason = "No 'cloud' section in the config — this is an edge-only run."
        rep.skip("cloud", reason)
        rep.skip("hybrid", reason)
        rep.finish(outputs=out_base)
        return

    if not routed_indices:
        reason = "No blocks were routed to the cloud, so there is nothing to re-check."
        rep.skip("cloud", reason)
        rep.skip("hybrid", reason)
        rep.finish(outputs=out_base)
        return

    # The handoff lets the cloud process number steps 3-4 and print one summary.
    handoff = external_handoff or os.path.join(out_base, '.run_steps.json')
    rep.export(handoff)

    cloud_py     = _detect_cloud_python()
    runner       = str(Path(__file__).parent / "cloud_runner.py")
    project_root = str(Path(__file__).parent.parent)

    logging.info("")
    logging.info("   Handing steps 3-4 to the cloud environment:")
    logging.info("   %s", cloud_py)

    try:
        subprocess.run(
            [cloud_py, runner, "--config", effective_cfg_path],
            cwd=project_root,
            env={**os.environ, "CESAL_STEP_HANDOFF": handoff},
            check=True,
        )
    except (subprocess.CalledProcessError, OSError) as exc:
        with rep.step("cloud") as st:
            st.fail(f"Cloud verification did not complete: {exc}")
        rep.skip("hybrid", "Cloud verification failed; no hybrid result was produced by this run.")
        rep.finish(outputs=out_base)
        raise


if __name__ == '__main__':
    setup_logging('inference')

    parser = argparse.ArgumentParser(description="CESAL inference pipeline.")
    parser.add_argument(
        '--config',
        type=str,
        default='configs/inference/os.yaml',
        help='Path to inference YAML config.',
    )
    parser.add_argument('--ratio', type=float, default=None,
                        help="Fraction of blocks escalated to the cloud (the paper's "
                             "routing ratio); overrides routing_tolerance in the config.")
    parser.add_argument('--distance', choices=['ma', 'eu'], default=None,
                        help='Routing distance; overrides routing_distance in the config.')
    parser.add_argument('--output-dir', default=None,
                        help='Where to write results; overrides output_dir in the config.')
    parser.add_argument('--reuse-edge-from', default=None,
                        help='Reuse the edge scan saved in this directory instead of '
                             're-running it (it does not depend on the routing ratio).')
    args, _ = parser.parse_known_args()
    run_inference(args.config, ratio=args.ratio, distance=args.distance,
                  output_dir=args.output_dir, reuse_edge_from=args.reuse_edge_from)
