"""Fetch and install the pre-built ExecuTorch 0.5.0 runtime.

The edge stage runs the Q-BAT `.pte` models through it (`run.py convert`/`infer`/`all`).

Usage (from project root):
  python tools/setup_executorch.py
"""

import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EXECUTORCH_DIR    = ROOT / "cesal_inference_pipeline" / "executorch"
EXECUTOR_RUNNER   = EXECUTORCH_DIR / "cmake-out" / "executor_runner"
EXECUTORCH_GDRIVE = "1YyFOhLxOYOJJCxN6yxTEyMKSHhgaLWuh"  # ExecuTorch 0.5.0 pre-built


def executorch_present() -> bool:
    """True when the pre-built C++ executor_runner is installed."""
    return EXECUTOR_RUNNER.is_file()


def runner_has_input_c() -> bool:
    """True when the installed executor_runner takes --input_c (features per position: 10 for
    OpenStack, 46 for HDFS). Runners without it read 10 features only."""
    return EXECUTOR_RUNNER.is_file() and b"--input_c" in EXECUTOR_RUNNER.read_bytes()


def _warn_if_outdated(prefix: str = "") -> None:
    if not runner_has_input_c():
        print(f"{prefix}WARNING: this executor_runner has no --input_c option, so it runs only "
              "10-feature (OpenStack) models. Delete cesal_inference_pipeline/executorch and rerun "
              "python tools/setup_executorch.py to install the current runtime.")


def ensure_gdown() -> None:
    try:
        import gdown  # noqa: F401
    except ImportError:
        print("Installing gdown …")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown>=4.6"], check=True)


def gdrive_download(file_id: str, dest: Path) -> bool:
    import gdown
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        gdown.download(url=f"https://drive.google.com/uc?id={file_id}",
                       output=str(dest), quiet=False)
        return dest.exists()
    except Exception as exc:
        print(f"  ERROR: {exc}", file=sys.stderr)
        return False


def extract_zip(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Extracting → {out_dir} …")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(str(out_dir))
        # ZipFile drops Unix permissions; restore them, or cmake-out/executor_runner
        # is left non-executable and the edge stage finds no runtime.
        for info in zf.infolist():
            mode = (info.external_attr >> 16) & 0o777
            if mode and not info.is_dir():
                (out_dir / info.filename).chmod(mode)
    zip_path.unlink(missing_ok=True)


def install_python_bindings() -> bool:
    """Optional: the edge stage falls back to the C++ runner when these are absent."""
    install_script = EXECUTORCH_DIR / "install_requirements.py"
    if not install_script.exists():
        print("  WARNING: install_requirements.py not found — Python bindings skipped.")
        return False
    print("  Installing ExecuTorch Python bindings …")
    result = subprocess.run([sys.executable, str(install_script)], cwd=str(EXECUTORCH_DIR))
    if result.returncode == 0:
        edge_req = ROOT / "environment" / "edge" / "requirements.txt"
        if edge_req.exists():
            subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                            "-r", str(edge_req)], check=False)
        print("  ExecuTorch Python bindings installed.")
        return True
    print("  WARNING: Python binding install failed — C++ executor_runner fallback will be used.")
    return False


def setup_executorch(prefix: str = "") -> bool:
    """Install the runtime if missing (``prefix`` labels the line for numbered output).
    An existing C++ runtime suffices; missing optional Python bindings never trigger a
    reinstall (e.g. in a read-only container)."""
    if executorch_present():
        print(f"{prefix}ExecuTorch runtime already installed — no setup needed.")
        _warn_if_outdated(prefix)
        return True

    bindings_ok = False
    try:
        from executorch.runtime import Runtime  # noqa: F401
        bindings_ok = True
    except ImportError:
        pass

    print(f"{prefix}Downloading the ExecuTorch 0.5.0 runtime from Google Drive …")
    ensure_gdown()
    zip_path = ROOT / "cesal_inference_pipeline" / "executorch.zip"
    if not gdrive_download(EXECUTORCH_GDRIVE, zip_path):
        print("  WARNING: ExecuTorch download failed — edge inference unavailable.")
        return False
    extract_zip(zip_path, ROOT / "cesal_inference_pipeline")
    if not executorch_present():
        print("  WARNING: executor_runner not found after extraction.")
        return False
    _warn_if_outdated("  ")

    if not bindings_ok:
        install_python_bindings()

    print("  ExecuTorch ready.")
    return True


if __name__ == "__main__":
    sys.exit(0 if setup_executorch() else 1)
