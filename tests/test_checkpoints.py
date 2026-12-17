"""Per-epoch checkpoints in train(), and resuming a run from them."""

import numpy as np
import pytest
import yaml

from phenocoder.checkpoints import BEST, CHECKPOINT_DIR, LAST, STATE
from tests.conftest import example_3d


def _initialized(project, n_latent_dim=8):
    pheno = example_3d()
    pheno.dir_project = str(project)
    if not (project / 'test_dataset').exists():
        pheno.generate_dataset(
            dataset='test_dataset', spatial_key_index='spatial_index'
        )
    else:
        pheno.datasets = ['test_dataset']
    pheno.initialize_model(n_latent_dim=n_latent_dim, n_dense_dim=16, conditions=[])
    return pheno


def _weights(path, like):
    """The weights stored in ``path``, loaded into a copy of ``like``'s model."""
    like.model.load_weights(path)
    return [w.copy() for w in like.model.get_weights()]


def test_checkpoints_every_epoch(tmp_path):
    pheno = _initialized(tmp_path)
    pheno.train(n_epochs=2, plot=False)
    ckpt = pheno.model_dir / CHECKPOINT_DIR
    assert (ckpt / LAST).exists() and (ckpt / BEST).exists()
    state = yaml.safe_load((ckpt / STATE).read_text())
    assert state['epoch'] == 2
    assert (
        np.isfinite(state['val_loss']) and state['best_val_loss'] <= state['val_loss']
    )
    assert state['learning_rate'] == pytest.approx(0.001)
    assert not list(ckpt.glob('.*'))  # no temporary files left behind


def test_build_keeps_the_trained_weights(tmp_path):
    """The callback (and train() at the end) call model.build on a trained model."""
    pheno = _initialized(tmp_path)
    pheno.train(n_epochs=1, plot=False)
    before = [w.copy() for w in pheno.model.get_weights()]
    pheno.model.build(tuple(pheno.model_config['input_shape']))
    for a, b in zip(before, pheno.model.get_weights(), strict=True):
        np.testing.assert_array_equal(a, b)


def test_resume_loads_the_last_weights_and_continues(tmp_path):
    first = _initialized(tmp_path)
    first.train(n_epochs=2, plot=False)
    last = first.model_dir / CHECKPOINT_DIR / LAST

    # nothing left to train: the resumed model then holds exactly the checkpointed weights
    same = _initialized(tmp_path)
    with pytest.warns(UserWarning, match='nothing to train'):
        same.train(n_epochs=2, plot=False, resume_from=first.model_dir)
    saved = same.model_dir / 'model.weights.h5'
    for a, b in zip(_weights(saved, first), _weights(last, first), strict=True):
        np.testing.assert_array_equal(a, b)

    # one more epoch: numbered 3, recorded in the new run's checkpoint and config
    more = _initialized(tmp_path)
    more.train(n_epochs=3, plot=False, resume_from=first.model_dir)
    state = yaml.safe_load((more.model_dir / CHECKPOINT_DIR / STATE).read_text())
    assert state['epoch'] == 3
    config = yaml.load(
        (more.model_dir / 'config.yaml').read_text(), Loader=yaml.FullLoader
    )
    assert config['resumed_from'] == {'model_dir': str(first.model_dir), 'epoch': 2}


def test_resume_refuses_another_architecture_or_no_checkpoint(tmp_path):
    first = _initialized(tmp_path)
    first.train(n_epochs=1, plot=False)
    other = _initialized(tmp_path, n_latent_dim=4)
    with pytest.raises(ValueError, match='n_latent_dim'):
        other.train(n_epochs=2, plot=False, resume_from=first.model_dir)
    fresh = _initialized(tmp_path)
    with pytest.raises(ValueError, match='no checkpoint'):
        fresh.train(n_epochs=2, plot=False, resume_from=tmp_path / 'models' / 'missing')
