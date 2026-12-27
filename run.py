"""CESAL command-line entry point (python run.py help)."""

import os
import subprocess
import sys
from itertools import product
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_PY = sys.executable  # same interpreter that launched this script
sys.path.insert(0, str(_ROOT))

DATASETS = ("os", "hdfs")


def _run(*args: str) -> None:
    result = subprocess.run([_PY, *args], cwd=str(_ROOT))
    sys.exit(result.returncode)


def _run_keep_going(*args: str) -> int:
    """Like _run, but returns the exit code instead of exiting the process."""
    return subprocess.run([_PY, *args], cwd=str(_ROOT)).returncode


def _run_module(module: str, *args: str) -> None:
    _run("-m", module, *args)


def _dataset(argv: list) -> str:
    dataset = argv[1] if len(argv) > 1 else "os"
    if dataset not in DATASETS:
        print(f"[run] Unknown dataset '{dataset}': use os or hdfs.", file=sys.stderr)
        sys.exit(1)
    return dataset


# ── seeds and resolved configs ────────────────────────────────────────────────

def _raw(path: Path) -> dict:
    import yaml
    return yaml.safe_load(path.read_text())


def _template(dataset: str, kind: str) -> Path:
    path = _ROOT / "configs" / kind / f"{dataset}.yaml"
    if not path.exists():
        print(f"[run] No {kind} config for dataset '{dataset}': {path.relative_to(_ROOT)}", file=sys.stderr)
        sys.exit(1)
    return path


def _split_flags(argv: list) -> tuple:
    """(positional args, seeds from --seed or None, --redo)."""
    rest, seeds, redo, i = [], None, False, 0
    while i < len(argv):
        if argv[i] == "--seed" and i + 1 < len(argv):
            seeds = [int(s) for s in argv[i + 1].split(",") if s.strip()]
            i += 2
            continue
        if argv[i].startswith("--seed="):
            seeds = [int(s) for s in argv[i].split("=", 1)[1].split(",") if s.strip()]
        elif argv[i] == "--redo":
            redo = True
        else:
            rest.append(argv[i])
        i += 1
    return rest, seeds, redo


def _seeds(dataset: str, only=None) -> list:
    from cesal_core.utils.config import config_seeds
    listed = config_seeds(_raw(_template(dataset, "training")))
    if not only:
        return listed
    extra = [s for s in only if s not in listed]
    if extra:
        print(f"[run] Note: seed(s) {', '.join(map(str, extra))} are not among the reported seeds "
              f"({', '.join(map(str, listed))}) of {dataset}.")
    return list(only)


def _configs(dataset: str, seed: int) -> dict:
    """Resolve both templates for one seed, write them to outputs/<dataset>/s<seed>/config/, and
    return the resolved dicts and their paths (relative to the project root)."""
    import yaml
    from cesal_core.utils.config import for_seed, inputs_mismatch
    out = {kind: for_seed(_raw(_template(dataset, kind)), seed) for kind in ("training", "inference")}
    differ = inputs_mismatch(out["training"], out["inference"])
    if differ:
        print(f"[run] configs/training/{dataset}.yaml and configs/inference/{dataset}.yaml build different "
              f"model inputs ({', '.join(differ)}); make them agree.", file=sys.stderr)
        sys.exit(1)
    seed_dir = Path(out["training"]["threshold_output"]).parent
    (_ROOT / seed_dir / "config").mkdir(parents=True, exist_ok=True)
    for kind in ("training", "inference"):
        rel = seed_dir / "config" / f"{kind}.yaml"
        text = (f"# Resolved by run.py from configs/{kind}/{dataset}.yaml for master seed {seed}; "
                f"edit the template, not this file.\n" + yaml.safe_dump(out[kind], sort_keys=False))
        target = _ROOT / rel
        if not target.exists() or target.read_text() != text:
            tmp = target.with_suffix(".yaml.tmp")
            tmp.write_text(text)
            tmp.replace(target)
        out[f"{kind}_path"] = str(rel)
    out["dir"] = seed_dir
    return out


def _learners(cfg: dict) -> list:
    return [f"e{e}_k{k}_l{l}_b{b}" for e, k, l, b in
            product(cfg["num_epochs"], cfg["k"], cfg["e_layer_num"], cfg["batch_size"])]


def _bat_missing(c: dict) -> list:
    t = c["training"]
    return [n for n in _learners(t)
            if not (_ROOT / t["model_save_path"] / f"{t['dataset']}_{n}_checkpoint.pth").is_file()]


def _qbat_missing(c: dict) -> list:
    return [m for m in c["inference"]["edge_models"] if not (_ROOT / m["checkpoint"]).is_file()]


def _banner(dataset: str, seed: int, i: int, n: int, what: str) -> None:
    print(f"\n[run] ── {what} — dataset {dataset}, master seed {seed} ({i}/{n}) ──", flush=True)


def _each_seed(dataset: str, seeds: list, what: str, fn) -> int:
    for i, seed in enumerate(seeds, 1):
        _banner(dataset, seed, i, len(seeds), what)
        rc = fn(seed, _configs(dataset, seed))
        if rc:
            print(f"[run] {what} failed for seed {seed} (exit {rc}).", file=sys.stderr)
            return rc
    return 0


# ── data ───────────────────────────────────────────────────────────────────────

def _logparser_python() -> str:
    """An interpreter with Loghub's logparser (the OpenStack builder's Drain): $CESAL_LOGPARSER_PYTHON,
    this interpreter if it has logparser, else the conda environment 'logparser'."""
    env_var = os.environ.get("CESAL_LOGPARSER_PYTHON")
    if env_var:
        return env_var
    try:
        import logparser.Drain  # noqa: F401
        return _PY
    except ImportError:
        pass
    bases = [Path(os.environ["CONDA_EXE"]).resolve().parents[1]] if os.environ.get("CONDA_EXE") else []
    bases += [Path.home() / name for name in ("miniconda3", "miniforge3", "anaconda3")]
    for base in bases:
        candidate = base / "envs" / "logparser" / "bin" / "python"
        if candidate.exists():
            return str(candidate)
    return ""


def _build_data(dataset: str, extra: list) -> int:
    # The raw logs go to data/<dataset>/raw; with --raw_dir they are taken from that folder.
    if not any(a == "--raw_dir" or a.startswith("--raw_dir=") for a in extra):
        from tools.download_data import fetch_raw
        if not fetch_raw(dataset):
            return 1
    if dataset == "hdfs":
        return _run_keep_going(str(_ROOT / "tools" / "build_hdfs.py"), *extra)
    py = _logparser_python()
    if not py:
        print("[run] The OpenStack builder parses the raw logs with Loghub's logparser (Drain), which needs "
              "its own Python 3.7 environment. Create it once:\n"
              "        conda create -yn logparser python=3.7\n"
              "        conda run -n logparser pip install -r environment/logparser/requirements.txt\n"
              "      (install.sh does this), or point CESAL_LOGPARSER_PYTHON to such an interpreter.",
              file=sys.stderr)
        return 1
    return subprocess.run([py, str(_ROOT / "tools" / "build_openstack.py"), *extra], cwd=str(_ROOT)).returncode


def _data_ready(dataset: str) -> bool:
    data = _ROOT / _raw(_template(dataset, "training"))["data_path"]
    return all((data / f).is_file() for f in ("train.txt", "test.txt", "test_labels.txt"))


# ── stages (one seed each) ─────────────────────────────────────────────────────

def _train(seed: int, c: dict) -> int:
    missing = _bat_missing(c)
    if not missing:
        print(f"[run] All {len(_learners(c['training']))} BAT checkpoints of seed {seed} are present in "
              f"{c['training']['model_save_path']}; not retraining (move them away to retrain).")
        return 0
    return _run_keep_going("-m", "training_pipeline.train", "--config", c["training_path"],
                           "--seed", str(seed))


def _eval(seed: int, c: dict, voting: str = "majority") -> int:
    rc = _run_keep_going("-m", "training_pipeline.evaluate", "--config", c["training_path"],
                         "--voting", voting, "--report")
    if rc:
        return rc
    # Eval rewrites the cloud thresholds and each .pte reuses its .pth threshold, so
    # re-derive the edge thresholds; they must never come from older weights.
    print(f"[run] Re-deriving the Q-BAT edge thresholds from the cloud thresholds — seed {seed}")
    return _run_keep_going("-m", "tools.calibrate_edge", "--training-config", c["training_path"],
                           "--inference-config", c["inference_path"], "--force")


def _convert(seed: int, c: dict, everything: bool = False) -> int:
    edge = c["inference"]["edge_models"]
    out_dir = str(Path(edge[0]["checkpoint"]).parent)
    if everything:
        return _run_keep_going(str(_ROOT / "quantization" / "qbat_export.py"), "--config", c["training_path"],
                               "--all", "--output_dir", out_dir)
    missing = _qbat_missing(c)
    if not missing:
        print(f"[run] The deployed Q-BAT trio of seed {seed} is already exported in {out_dir}.")
        return 0
    names = ",".join(m["name"][len("qbat_"):] for m in missing)
    return _run_keep_going(str(_ROOT / "quantization" / "qbat_export.py"), "--config", c["training_path"],
                           "--learners", names, "--output_dir", out_dir)


def _infer(seed: int, c: dict, ratio=None) -> int:
    extra = ["--ratio", ratio] if ratio else []
    return _run_keep_going("-m", "cesal_inference_pipeline.run", "--config", c["inference_path"], *extra)


def _trios(seed: int, c: dict) -> int:
    # Scores 81 learners twice (full precision and A8W4): on the GPU of the cloud environment.
    from cesal_inference_pipeline.run import _detect_cloud_python
    return subprocess.run([_detect_cloud_python(), "-m", "cesal_inference_pipeline.all_trios",
                           "--training-config", c["training_path"], "--inference-config", c["inference_path"]],
                          cwd=str(_ROOT)).returncode


def _sweep(seed: int, c: dict, ratios: str) -> int:
    return _run_keep_going("-m", "cesal_inference_pipeline.sweep", "--config", c["inference_path"],
                           "--ratios", ratios)


# ── summary ────────────────────────────────────────────────────────────────────

def _cell(f1, fp=None, fn=None) -> str:
    return f"{f1:6.2f}" + (f" ({fp}/{fn})" if fp is not None else "")


def _f1(pred, true) -> tuple:
    import numpy as np
    pred, true = np.asarray(pred).astype(int), np.asarray(true).astype(int)
    tp = int(((pred == 1) & (true == 1)).sum()); fp = int(((pred == 1) & (true == 0)).sum())
    fn = int(((pred == 0) & (true == 1)).sum())
    return (200 * tp / max(2 * tp + fp + fn, 1) if tp else 0.0), fp, fn


def _summary(dataset: str, seeds: list) -> int:
    """BAT, Q-BAT and hybrid per seed (and their mean over seeds): outputs/<dataset>/summary.txt."""
    import json
    import numpy as np
    rows, missing = [], []
    report = None
    for seed in seeds:
        c = _configs(dataset, seed)
        report = c["inference"].get("report_trios", "deployed")
        d = _ROOT / c["dir"]
        row = {"seed": seed}
        bat = d / "bat_evaluation.json"
        if bat.exists():
            s = json.loads(bat.read_text())["scores"]
            row["bat"] = (s["f1"], s.get("fp"), s.get("fn"))
        else:
            missing.append(f"seed {seed}: BAT ({bat.relative_to(_ROOT)}; run.py eval)")
        det = _ROOT / c["inference"]["output_dir"]
        if (det / "hybrid_preds.npy").exists():
            gt = np.load(det / "ground_truth.npy")
            row["dep_qbat"] = _f1(np.load(det / "edge_preds_raw.npy"), gt)
            row["dep_hyb"] = _f1(np.load(det / "hybrid_preds.npy"), gt)
        elif report != "all":
            missing.append(f"seed {seed}: detection ({det.relative_to(_ROOT)}; run.py infer)")
        if report == "all":
            tj = d / "trios" / "trios.json"
            if tj.exists():
                t = json.loads(tj.read_text())
                row["qbat"] = (t["qbat_all_trios"]["f1"],)
                row["hyb"] = (t["hybrid_all_trios"]["f1"],)
            else:
                missing.append(f"seed {seed}: all trios ({tj.relative_to(_ROOT)}; run.py trios)")
        else:
            row["qbat"], row["hyb"] = row.get("dep_qbat"), row.get("dep_hyb")
        rows.append(row)

    label = ("mean over all trios" if report == "all" else "deployed trio")
    lines = [f"CESAL {dataset} results: F1 % (FP/FN); Q-BAT and hybrid = {label}",
             f"{'seed':>6}  {'BAT':>16}  {'Q-BAT':>16}  {'hybrid':>16}"]
    for r in rows:
        cells = [(_cell(*r[k]) if r.get(k) else "—") for k in ("bat", "qbat", "hyb")]
        lines.append(f"{r['seed']:>6}  {cells[0]:>16}  {cells[1]:>16}  {cells[2]:>16}")
    if len(rows) > 1 and all(r.get(k) for r in rows for k in ("bat", "qbat", "hyb")):
        means = [np.mean([r[k][0] for r in rows]) for k in ("bat", "qbat", "hyb")]
        lines.append(f"{'mean':>6}  {means[0]:>16.2f}  {means[1]:>16.2f}  {means[2]:>16.2f}"
                     f"   (over {len(rows)} seeds)")
    if report == "all" and any(r.get("dep_qbat") for r in rows):
        lines.append("deployed trio end to end on the edge runtime (run.py infer):")
        for r in rows:
            if r.get("dep_qbat"):
                lines.append(f"{r['seed']:>6}  Q-BAT {_cell(*r['dep_qbat'])}  hybrid {_cell(*r['dep_hyb'])}")
    if missing:
        lines.append("not available yet: " + "; ".join(missing))
    text = "\n".join(lines)
    print("\n" + text)
    if len(seeds) == len(_seeds(dataset)):
        (_ROOT / "outputs" / dataset).mkdir(parents=True, exist_ok=True)
        (_ROOT / "outputs" / dataset / "summary.txt").write_text(text + "\n")
        print(f"\n[run] Summary written to outputs/{dataset}/summary.txt")
    return 0 if not missing else 3


# ── full pipeline ──────────────────────────────────────────────────────────────

def _all(dataset: str, seeds: list, redo: bool) -> int:
    from tools.setup_executorch import executorch_present, setup_executorch
    from cesal_inference_pipeline.run import _detect_cloud_python

    print(f"[run] Full pipeline — dataset: {dataset}, master seed(s): {', '.join(map(str, seeds))}\n")
    if _data_ready(dataset):
        print(f"[run] 0/5  Data — {_raw(_template(dataset, 'training'))['data_path']} is present")
    else:
        print(f"[run] 0/5  Data — building {_raw(_template(dataset, 'training'))['data_path']} "
              "from the Loghub raw logs")
        rc = _build_data(dataset, [])
        if rc:
            return rc
    cloud_py = _detect_cloud_python()
    seed_cfgs = {s: _configs(dataset, s) for s in seeds}
    report = seed_cfgs[seeds[0]]["inference"].get("report_trios", "deployed")

    def cloud(stage: str, seed: int) -> int:
        return subprocess.run([cloud_py, str(_ROOT / "run.py"), stage, dataset, "--seed", str(seed)],
                              cwd=str(_ROOT)).returncode

    # 1. Checkpoints: every seed's 81 BAT learners.
    need_bat = [s for s in seeds if _bat_missing(seed_cfgs[s])]
    if not need_bat:
        print("[run] 1/5  BAT checkpoints — present for every seed, skipping")
    for s in need_bat:
        print(f"[run] 1/5  BAT training — seed {s}  ({cloud_py})")
        rc = cloud("train", s)
        if rc:
            return rc

    # 2. BAT: evaluation (cloud thresholds, edge thresholds, BAT F1) per seed.
    for s in seeds:
        c = seed_cfgs[s]
        done = (_ROOT / c["dir"] / "bat_evaluation.json").exists() and \
               (_ROOT / c["inference"]["threshold_output"]).exists()
        if done and not redo:
            print(f"[run] 2/5  BAT evaluation — seed {s}: done earlier ({c['dir']}/bat_evaluation.json)")
            continue
        print(f"[run] 2/5  BAT evaluation — seed {s}  ({cloud_py})")
        rc = cloud("eval", s)
        if rc:
            return rc

    # 3. Q-BAT: the deployed trio exported for the edge runtime.
    if not executorch_present() and not setup_executorch():
        return 1
    for s in seeds:
        if _qbat_missing(seed_cfgs[s]):
            print(f"[run] 3/5  Q-BAT export — seed {s}")
            rc = _convert(s, seed_cfgs[s])
            if rc:
                return rc
        else:
            print(f"[run] 3/5  Q-BAT export — seed {s}: present")

    # 4. Detection: the deployed trio end to end (edge → routing → cloud → hybrid).
    for i, s in enumerate(seeds, 1):
        c = seed_cfgs[s]
        if (_ROOT / c["inference"]["output_dir"] / "hybrid_preds.npy").exists() and not redo:
            print(f"[run] 4/5  Detection — seed {s}: done earlier ({c['inference']['output_dir']})")
            continue
        _banner(dataset, s, i, len(seeds), "4/5  Detection")
        rc = _infer(s, c)
        if rc:
            return rc

    # 5. Q-BAT / hybrid over every trio (report_trios: all).
    if report == "all":
        for i, s in enumerate(seeds, 1):
            c = seed_cfgs[s]
            if (_ROOT / c["dir"] / "trios" / "trios.json").exists() and not redo:
                print(f"[run] 5/5  All trios — seed {s}: done earlier ({c['dir']}/trios)")
                continue
            _banner(dataset, s, i, len(seeds), "5/5  Q-BAT and hybrid over every trio")
            rc = _trios(s, c)
            if rc:
                return rc
    else:
        print("[run] 5/5  All trios — this dataset reports the deployed trio, skipping")

    return _summary(dataset, seeds)


_HELP = """Cross-platform entry point for CESAL pipelines.

Usage
-----
  python run.py check                      # software checks, grouped by component
  python run.py data     [DATASET] [--raw_dir DIR]   # download the Loghub raw logs, build data/<dataset>
  python run.py smoke                      # small real OpenStack edge-to-cloud experiment
  python run.py all      [DATASET]          # data → BAT → Q-BAT → detection → summary (hdfs also classifies + responds)
  python run.py download [DATASET] [bat|qbat]   # the prepared BAT and Q-BAT models (Google Drive)
  python run.py train    [DATASET]
  python run.py eval     [DATASET] [VOTING]
  python run.py convert  [DATASET] [all]
  python run.py infer    [DATASET] [RATIO]
  python run.py trios    [DATASET]          # Q-BAT and hybrid over every trio (OpenStack's reported rows)
  python run.py summary  [DATASET]          # BAT, Q-BAT and hybrid per seed (and the mean over seeds)
  python run.py sweep    [DATASET] [RATIOS]
  python run.py classify [MODELS]
  python run.py respond  [MODEL]
  python run.py help

DATASET is os (OpenStack, the default) or hdfs.

Seeds
-----
  Every stage runs each master seed its configs list (configs/training/<dataset>.yaml, `seeds`):
  OpenStack 59 82 11 67 80 (reported: the mean over the 5 seeds), HDFS 44. Add --seed N (or
  --seed 59,82) to run only those. Each seed's resolved configs and results are in
  outputs/<dataset>/s<seed>/. all is resumable: stages whose results exist are skipped; --redo
  runs them again.

Examples
--------
  python run.py data os                   # OpenStack.tar.gz -> data/OpenStack/raw -> data/OpenStack
  python run.py data hdfs --raw_dir ~/loghub/HDFS_v1   # an unpacked HDFS_v1.zip elsewhere
  python run.py all os                    # 5 seeds: BAT, Q-BAT, hybrid, then the 5-seed summary
  python run.py all hdfs                  # seed 44: detection → classification → response
  python run.py download os               # prepared models of the 5 seeds; all os then skips train/convert
  python run.py train os --seed 59
  python run.py eval hdfs all
  python run.py convert os                # export the deployed Q-BAT trio of every seed
  python run.py infer os 0.2              # escalate 20% of the blocks to the cloud
  python run.py trios os
  python run.py summary os
  python run.py sweep hdfs 0.05,0.1,0.2,0.3
  python run.py classify qwen2.5-14b-instruct
  python run.py respond
"""


def main() -> None:
    argv, only_seeds, redo = _split_flags(sys.argv[1:])
    command = argv[0] if argv else "help"

    if command == "check":
        _run_module("tools.check_install")

    elif command == "data":
        dataset = _dataset(argv)
        sys.exit(_build_data(dataset, argv[2:]))

    elif command == "smoke":
        _run_module("tools.smoke")

    elif command == "download":
        from tools.download_models import KINDS, fetch_models
        datasets = [_dataset(argv)] if len(argv) > 1 else list(DATASETS)
        kinds = argv[2:3] or list(KINDS)
        if kinds[0] not in KINDS:
            print(f"[run] Unknown model kind '{kinds[0]}': use bat or qbat.", file=sys.stderr)
            sys.exit(1)
        ok = [fetch_models(ds, s, kind) for ds in datasets for s in _seeds(ds, only_seeds) for kind in kinds]
        sys.exit(0 if all(ok) else 1)

    elif command == "train":
        dataset = _dataset(argv)
        seeds = _seeds(dataset, only_seeds)
        print(f"[run] Training BAT ensemble — dataset: {dataset}  seed(s): {', '.join(map(str, seeds))}")
        sys.exit(_each_seed(dataset, seeds, "Training", _train))

    elif command == "eval":
        dataset = _dataset(argv)
        # Majority voting is what the paper reports; pass "all", "consensus" or
        # "at least one" as a third argument to evaluate the other rules too.
        voting = argv[2] if len(argv) > 2 else "majority"
        seeds = _seeds(dataset, only_seeds)
        print(f"[run] Evaluating BAT ensemble — dataset: {dataset}  voting: {voting}  "
              f"seed(s): {', '.join(map(str, seeds))}")
        sys.exit(_each_seed(dataset, seeds, "BAT evaluation", lambda s, c: _eval(s, c, voting)))

    elif command == "convert":
        dataset = _dataset(argv)
        everything = len(argv) > 2 and argv[2] == "all"
        seeds = _seeds(dataset, only_seeds)
        print(f"[run] Quantizing EM-AT checkpoints → Q-BAT ({'all learners' if everything else 'deployed trio'})"
              f" — dataset: {dataset}")
        sys.exit(_each_seed(dataset, seeds, "Q-BAT export", lambda s, c: _convert(s, c, everything)))

    elif command == "infer":
        dataset = _dataset(argv)
        ratio = argv[2] if len(argv) > 2 else None
        sys.exit(_each_seed(dataset, _seeds(dataset, only_seeds), "Detection",
                            lambda s, c: _infer(s, c, ratio)))

    elif command == "trios":
        dataset = _dataset(argv)
        rc = _each_seed(dataset, _seeds(dataset, only_seeds), "Q-BAT and hybrid over every trio", _trios)
        sys.exit(rc or _summary(dataset, _seeds(dataset, only_seeds)))

    elif command == "summary":
        dataset = _dataset(argv)
        sys.exit(_summary(dataset, _seeds(dataset, only_seeds)))

    elif command == "sweep":
        dataset = _dataset(argv)
        ratios = argv[2] if len(argv) > 2 else "0.05,0.1,0.2,0.3"
        sys.exit(_each_seed(dataset, _seeds(dataset, only_seeds), "Routing sweep",
                            lambda s, c: _sweep(s, c, ratios)))

    elif command == "classify":
        models = argv[1] if len(argv) > 1 else None
        print(f"[run] LLM open-set incident classification — models: {models or 'all in configs/llm/hdfs.yaml'}")
        _run_module("incident_response.evaluate", "--config", "configs/llm/hdfs.yaml",
                    *(["--models", models] if models else []))

    elif command == "respond":
        model = argv[1] if len(argv) > 1 else None
        # queues.py runs step 1 and process_queues.py steps 2-4, sharing one handoff file.
        os.environ.setdefault(
            "CESAL_STEP_HANDOFF",
            str(_ROOT / "outputs" / "hdfs" / "llm" / "queues" / ".run_steps.json"),
        )
        rc = _run_keep_going("-m", "incident_response.queues", "--config", "configs/llm/hdfs.yaml")
        if rc != 0:
            sys.exit(rc)
        _run_module("incident_response.process_queues", "--config", "configs/llm/hdfs.yaml",
                    *(["--model", model] if model else []))

    elif command == "all":
        # Every seed's BAT, deployed-trio detection and (report_trios: all) all-trio Q-BAT /
        # hybrid, then the summary; hdfs also classifies and responds.
        dataset = _dataset(argv)
        seeds = _seeds(dataset, only_seeds)
        rc = _all(dataset, seeds, redo)
        if rc or dataset != "hdfs":
            if dataset != "hdfs" and not rc:
                print("\n[run] Classification and response — skipped: the open-set anomaly types and "
                      "knowledge base are HDFS-only.")
            sys.exit(rc)
        # respond needs torch + transformers, so it runs in the cloud environment.
        from cesal_inference_pipeline.run import _detect_cloud_python
        cloud_py = _detect_cloud_python()
        print(f"\n[run] Classification and response  ({cloud_py})")
        sys.exit(subprocess.run([cloud_py, str(_ROOT / "run.py"), "respond"], cwd=str(_ROOT)).returncode)

    elif command in ("help", "--help", "-h"):
        print(_HELP)

    else:
        print(f"[run] Unknown command: '{command}'", file=sys.stderr)
        print(_HELP, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
