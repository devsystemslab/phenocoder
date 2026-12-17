"""Per-epoch training checkpoints, and resuming a run from them.

``Phenocoder.train`` writes, under ``<model_dir>/checkpoints/`` after every epoch:

- ``last.weights.h5``: the weights after the epoch;
- ``best.weights.h5``: the weights of the epoch with the lowest ``val_loss`` so far;
- ``state.yaml``: ``epoch`` (epochs completed), ``val_loss``, ``best_val_loss`` and the
  ``learning_rate`` the next epoch starts with.

Each file is written to a temporary name and then renamed, so a job killed mid-write leaves the
previous version intact. ``train(resume_from=<old model_dir>)`` continues from such a run.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import keras
import yaml

CHECKPOINT_DIR = 'checkpoints'
STATE = 'state.yaml'
LAST = 'last.weights.h5'
BEST = 'best.weights.h5'

#: Config keys that fix the weights' shapes: a run is only resumed into the same architecture.
ARCHITECTURE_KEYS = (
    'input_shape',
    'n_latent_dim',
    'n_dense_dim',
    'conv_layers',
    'conditional',
    'conditions_dim',
)


def _atomic_replace(write, path: Path, suffix: str) -> None:
    """Call ``write(tmp)`` on a temporary path next to ``path``, then rename it to ``path``."""
    tmp = path.with_name(f'.{path.name.removesuffix(suffix)}.tmp{suffix}')
    write(tmp)
    os.replace(tmp, path)


class EpochCheckpoint(keras.callbacks.Callback):
    """Save ``last``/``best`` weights and ``state.yaml`` after every epoch.

    List it after ``ReduceLROnPlateau`` so the recorded learning rate is the one the next epoch
    uses.

    Args:
        directory (Path | str): Where to write; created if missing.
        monitor (str, optional): Metric deciding ``best``. Defaults to ``'val_loss'``.
        best (float | None, optional): Best value so far (when resuming). Defaults to None.
        input_shape (tuple | None, optional): Passed to ``model.build`` before the first save:
            phenocoder's subclassed models are not marked built by ``fit`` (``build`` only marks
            them; the encoder and decoder already hold their weights). Defaults to None.
    """

    def __init__(
        self,
        directory: Path | str,
        monitor: str = 'val_loss',
        best: float | None = None,
        input_shape: tuple | None = None,
    ):
        super().__init__()
        self.input_shape = input_shape
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.monitor = monitor
        self.best = math.inf if best is None else float(best)

    def _save_weights(self, name: str) -> None:
        if not self.model.built and self.input_shape is not None:
            self.model.build(self.input_shape)
        _atomic_replace(self.model.save_weights, self.directory / name, '.weights.h5')

    def on_epoch_end(self, epoch, logs=None):
        value = (logs or {}).get(self.monitor)
        value = None if value is None else float(value)
        self._save_weights(LAST)
        if value is not None and value < self.best:
            self.best = value
            self._save_weights(BEST)
        state = {
            'epoch': epoch + 1,
            self.monitor: value,
            f'best_{self.monitor}': self.best if math.isfinite(self.best) else None,
            'learning_rate': float(
                keras.ops.convert_to_numpy(self.model.optimizer.learning_rate)
            ),
        }
        _atomic_replace(
            lambda p: p.write_text(yaml.safe_dump(state, sort_keys=False)),
            self.directory / STATE,
            '.yaml',
        )


def _as_plain(value):
    """Tuples and lists compare equal after a YAML round trip."""
    return list(value) if isinstance(value, tuple | list) else value


def read_resume_point(run_dir: Path | str, model_config: dict) -> tuple[dict, Path]:
    """The ``state.yaml`` and ``last.weights.h5`` path of a run to resume.

    Raises:
        ValueError: If the run has no checkpoint, or its architecture differs from
            ``model_config`` (the weights would not fit).
    """
    run_dir = Path(run_dir)
    state_path = run_dir / CHECKPOINT_DIR / STATE
    weights = run_dir / CHECKPOINT_DIR / LAST
    if not (state_path.exists() and weights.exists()):
        raise ValueError(
            f'{run_dir} has no checkpoint ({CHECKPOINT_DIR}/{STATE} and {CHECKPOINT_DIR}/{LAST})'
        )
    with open(run_dir / 'config.yaml') as f:
        old = yaml.load(f, Loader=yaml.FullLoader)
    differ = {
        k: (_as_plain(old.get(k)), _as_plain(model_config.get(k)))
        for k in ARCHITECTURE_KEYS
        if _as_plain(old.get(k)) != _as_plain(model_config.get(k))
    }
    if differ:
        raise ValueError(
            f'cannot resume {run_dir}: architecture differs (checkpoint, this model): {differ}'
        )
    return yaml.safe_load(state_path.read_text()), weights
