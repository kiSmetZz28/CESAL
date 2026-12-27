import datetime
import logging
import os
from typing import Any, Dict

import yaml

from cesal_core.utils import steps

_LOG_DIR = "logs"

# Config keys that shape the model inputs (cesal_core/data/loaders.py): a dataset's training and
# inference configs must agree on them.
INPUT_KEYS = ('dataset', 'data_path', 'win_size', 'data_seq_len', 'input_c', 'event_mapping',
              'duration_feature', 'count_features', 'block_chunk')


def inputs_mismatch(training: Dict[str, Any], inference: Dict[str, Any]) -> list:
    """The INPUT_KEYS on which an inference config differs from its training config."""
    return [key for key in INPUT_KEYS if training.get(key) != inference.get(key)]


def config_seeds(config: Dict[str, Any]) -> list:
    """The master seeds a config is run with: its ``seeds`` list, else its single ``seed``."""
    if config.get('seeds'):
        return [int(s) for s in config['seeds']]
    return [int(config['seed'])]


def for_seed(config: Dict[str, Any], seed: int) -> Dict[str, Any]:
    """The config of one master seed: every '{seed}' in its strings (checkpoint and output paths)
    replaced, ``seed`` (and the cloud section's ``seed``) set, ``seeds`` dropped."""
    def sub(value):
        if isinstance(value, str):
            return value.replace('{seed}', str(seed))
        if isinstance(value, dict):
            return {k: sub(v) for k, v in value.items()}
        if isinstance(value, list):
            return [sub(v) for v in value]
        return value
    out = sub({k: v for k, v in config.items() if k != 'seeds'})
    out['seed'] = int(seed)
    if isinstance(out.get('cloud'), dict):
        out['cloud']['seed'] = int(seed)
    return out


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file and return its contents as a dict.

    A config that lists master ``seeds`` is a template ('{seed}' in its paths): loaded directly
    it resolves to its own ``seed`` if it sets one, else to its first listed seed. ``run.py``
    writes one resolved config per seed (outputs/<dataset>/s<seed>/config/) and runs each, so
    every stage sees concrete paths."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    if isinstance(config, dict) and config.get('seeds'):
        config = for_seed(config, int(config.get('seed', config_seeds(config)[0])))
    return config


class _ConsoleFormatter(logging.Formatter):
    """Terminal formatter: bare messages so step banners stay aligned. Pipeline warnings
    arrive already marked (``   ! ...``) and pass through; others (e.g. from libraries)
    get a level prefix. The log file keeps the full timestamped format."""

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        if record.levelno >= logging.WARNING and not message.startswith(" "):
            return f"{record.levelname}: {message}"
        return message


class _ConsoleHandler(logging.StreamHandler):
    """Console handler that erases the progress bar, writes the line, then redraws the bar."""

    def emit(self, record: logging.LogRecord) -> None:
        steps.clear_bar()
        try:
            super().emit(record)
        finally:
            steps.redraw_bar()


def setup_logging(prefix: str) -> None:
    """Configure root logger to write to a timestamped file under logs/ and to stdout."""
    os.makedirs(_LOG_DIR, exist_ok=True)
    log_filename = os.path.join(
        _LOG_DIR,
        f'{prefix}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.log',
    )

    # The file keeps everything at DEBUG (including per-model lines); the console
    # stays at INFO so a run reads as a clean sequence of steps.
    file_handler = logging.FileHandler(log_filename)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    )

    console_handler = _ConsoleHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(_ConsoleFormatter())

    # force=True: importing torch/executorch/torchao may install a root handler first,
    # making basicConfig a silent no-op.
    logging.basicConfig(level=logging.DEBUG,
                        handlers=[file_handler, console_handler], force=True)

    # Third-party DEBUG output would bury the pipeline's own record in the file.
    for noisy in ("matplotlib", "urllib3", "transformers", "filelock",
                  "huggingface_hub", "PIL", "asyncio", "fsspec"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
