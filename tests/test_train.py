import shutil

from tests.conftest import example_3d


def test_train():
    pheno = example_3d()
    pheno.dir_project = 'tests/data/tmp'
    pheno.generate_dataset(
        dataset='test_dataset',
        spatial_key_index='spatial_index',
    )
    pheno.initialize_model(
        n_latent_dim=32,
        n_dense_dim=64,
        conditions=['dataset', 'z'],
        flip=True,
        shuffle=True,
    )
    pheno.train(n_epochs=3)
    shutil.rmtree('tests/data/tmp')


def _image_tags(dir_tensorboard):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    tags = set()
    for f in dir_tensorboard.glob('events.out.tfevents.*'):
        acc = EventAccumulator(str(f), size_guidance={'tensors': 0})
        acc.Reload()
        tags.update(acc.Tags()['tensors'])
    return tags


def test_train_unconditional_writes_training_plots(tmp_path):
    """train(plot=True) on an unconditional model wrote the reconstructions, then failed
    in plot_latent_space: the generator yields patches only and there is no encoder of
    conditions to label the UMAP with."""
    pheno = example_3d()
    pheno.dir_project = str(tmp_path)
    pheno.generate_dataset(dataset='test_dataset', spatial_key_index='spatial_index')
    pheno.initialize_model(n_latent_dim=8, n_dense_dim=16, conditions=[])
    pheno.train(n_epochs=1, plot=True, plot_frac=1)
    assert {'input vs reconstruction', 'latent space'} <= _image_tags(
        pheno.dir_tensorboard
    )


if __name__ == '__main__':
    test_train()
