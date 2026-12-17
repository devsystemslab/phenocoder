"""Per-channel parts of the reconstruction loss: they sum to it, and reach TensorBoard."""

import keras
import numpy as np
import pytest
from keras import ops

from phenocoder.model import CVAE
from tests.conftest import example_3d


def test_channel_losses_sum_to_the_reconstruction_loss():
    model = CVAE(
        input_shape=(32, 32, 4), latent_dim=4, dense_dim=8, conv_layers=(8, 16)
    )
    data = np.random.default_rng(0).random((5, 32, 32, 4)).astype(np.float32)
    data[..., :3] = data[..., :3] > 0.5  # binary channels next to a continuous one
    _, _, z = model.encoder(data)
    reconstruction = model.decoder(z)
    # the reconstruction loss exactly as train_step computes it
    total = (
        ops.mean(
            ops.sum(keras.losses.binary_crossentropy(data, reconstruction), axis=(1, 2))
        )
        * 4
    )
    parts = ops.convert_to_numpy(model.channel_losses(data, reconstruction))
    assert parts.shape == (4,) and (parts > 0).all()
    assert parts.sum() == pytest.approx(float(total), rel=1e-5)


def _epoch_scalars(run_dir):
    """The last value of every scalar TensorBoard logged in ``run_dir``."""
    import tensorflow as tf
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    out = {}
    for f in run_dir.glob('events.out.tfevents.*'):
        acc = EventAccumulator(str(f), size_guidance={'tensors': 0})
        acc.Reload()
        for tag in acc.Tags()['tensors']:
            out[tag] = float(tf.make_ndarray(acc.Tensors(tag)[-1].tensor_proto))
    return out


@pytest.mark.parametrize('conditions', [[], ['dataset']])
def test_channel_losses_logged_for_training_and_validation(tmp_path, conditions):
    pheno = example_3d()
    pheno.dir_project = str(tmp_path)
    pheno.generate_dataset(dataset='test_dataset', spatial_key_index='spatial_index')
    pheno.initialize_model(n_latent_dim=8, n_dense_dim=16, conditions=conditions)
    pheno.train(n_epochs=1, plot=False)
    n_channels = pheno.model_config['input_shape'][-1]
    for split in ('train', 'validation'):
        logged = _epoch_scalars(pheno.dir_tensorboard / split)
        parts = [logged[f'epoch_reconstruction_loss_ch{i}'] for i in range(n_channels)]
        # epoch means of the parts sum to the epoch mean of the reconstruction loss
        assert sum(parts) == pytest.approx(
            logged['epoch_reconstruction_loss'], rel=1e-4
        )
