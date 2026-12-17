from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import anndata as ad
import bbknn
import joblib
import keras
import numpy as np
import pandas as pd
import scanpy as sc
import spatialdata as sd
import yaml
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from umap import UMAP

from phenocoder.checkpoints import CHECKPOINT_DIR, EpochCheckpoint, read_resume_point
from phenocoder.generator import (
    DatasetLoader,
    PatchGenerator,
    PatchTransform,
    patch_transform_name,
)
from phenocoder.model import CVAE, CondCVAE
from phenocoder.reference import (
    apply_transform,
    check_stats_config,
    load_transform,
)
from phenocoder.reference import save_transform as save_reference_transform
from phenocoder.spatial import (
    EmptyGraphError,
    SpatialGraphAnalyzer,
    spatial_message_passing,
)
from phenocoder.utils import (
    _coerce_stringdtype_uns,
    write_training_plots_to_tensorboard,
)


class Phenocoder:
    """
    A class for performing unsupervised morphometric spatial phenotyping on microscopy image data.

    The Phenocoder class provides a complete workflow for spatial phenotyping using variational
    autoencoders. It supports both conditional and non-conditional models, and integrates with
    SpatialData objects for handling spatial omics data.

    All artifacts produced by a Phenocoder run live under a single ``dir_project``::

        dir_project/
        ├── <dataset>/              patches.csv, dataset.yaml, *.npy, stats.csv (scale=True only)
        ├── models/<model_name>/    config.yaml, model.weights.h5, oh_encoder.joblib
        ├── tensorboard_logs/<model_name>/
        ├── reference/              saved spatial-graph embedding transforms
        └── zarr/                   conventional location for the SpatialData store

    ``dir_project`` can be set directly in the constructor, which is what a workflow that
    never extracts image patches (e.g. a simulation-derived reference) needs.

    Attributes:
        sdata (SpatialData | None): The SpatialData object containing spatial omics data.
        adata (AnnData | None): AnnData object (deprecated, data should be in sdata.tables).
        model (CVAE | CondCVAE | None): The variational autoencoder model for phenotyping.
        model_dir (str | Path | None): Path to model directory for saving/loading models.
        model_oh_enc: One-hot encoder for conditional model inputs.
        model_config (dict | None): Configuration parameters for the model.
        sample_key (str | None): The key for identifying samples in the SpatialData object.
        dir_project (Path | None): Root directory for all artifacts (see layout above).
        datasets (list[str] | None): Names of the generated datasets.
        dir_datasets (dict[str, Path]): Per-dataset directory overrides, for datasets stored
            outside ``dir_project``. Datasets not listed here live at ``dir_project/<name>``.
        data_generator_train: Training data generator for model training.
        data_generator_val: Validation data generator for model training.
        df_conditions (DataFrame | None): DataFrame containing condition information for conditional models.

    Example:
        >>> phenocoder = Phenocoder(
        ...     table_key="nuclei_features",
        ...     sample_key="well",
        ...     image_key="IF",
        ...     dir_project="data/phenocoder",
        ... )
        >>> phenocoder.add_sdata(sdata)
        >>> phenocoder.generate_dataset(
        ...     dataset="dataset_1",
        ...     spatial_key_index="spatial_index",
        ... )
        >>> phenocoder.initialize_model(n_latent_dim=64, n_dense_dim=256, conditions=[])
        >>> phenocoder.train(n_epochs=100)
        >>> phenocoder.encode()  # writes latents to sdata.tables['phenocoder']
    """

    def __init__(self, **kwargs: Any) -> None:
        """
        Initialize a new Phenocoder instance.

        Args:
            **kwargs: Optional keyword arguments to set initial attributes. Supported keys:
                - sdata: SpatialData instance
                - adata: AnnData instance
                - model: preconstructed model (CVAE or CondCVAE)
                - model_dir: path to model directory
                - model_oh_enc: one-hot encoder for conditional models
                - model_config: model configuration dict or path to config
                - sample_key: key used to identify samples in sdata tables
                - spatial_key: spatial key name/index
                - table_key: table key in sdata.tables
                - dir_project: root directory for all artifacts
                - datasets: list of dataset identifiers
                - dir_datasets: dataset name -> directory, for out-of-tree datasets
                - data_generator_train: training data generator
                - data_generator_val: validation data generator
                - df_conditions: DataFrame of condition labels
                - image_key: key of images in sdata.images

        Any attributes not provided in kwargs will be initialized to None.
        """
        # Core data containers. The three statistics tables are kept separate so a
        # subunit run does not overwrite a sample-level one, and so each can be
        # embedded on its own (see the target argument on spatialgraph_embedding):
        #   adata               one row per whole sample
        #   adata_subunits      one row per spatial subunit
        #   adata_subunits_agg  one row per sample, columns describing how each
        #                       feature is distributed across that sample's subunits
        self.sdata: sd.SpatialData | None = kwargs.get('sdata', None)
        self.adata: ad.AnnData | None = kwargs.get('adata', None)
        self.adata_subunits: ad.AnnData | None = kwargs.get('adata_subunits', None)
        self.adata_subunits_agg: ad.AnnData | None = kwargs.get(
            'adata_subunits_agg', None
        )

        # Model-related
        self.model: CVAE | CondCVAE | None = kwargs.get('model', None)
        self.model_dir: str | Path | None = kwargs.get('model_dir', None)
        self.model_oh_enc = kwargs.get('model_oh_enc', None)

        self.model_config = kwargs.get('model_config', None)

        # Keys for sdata access
        self.sample_key: str | None = kwargs.get('sample_key', None)
        self.spatial_key: str | None = kwargs.get('spatial_key', None)
        self.table_key: str | None = kwargs.get('table_key', None)
        self.image_key: str | None = kwargs.get('image_key', None)

        # Dataset and generator related
        self.dir_project = kwargs.get('dir_project', None)
        self.datasets: list[str] | None = kwargs.get('datasets', None)
        self.dir_datasets: dict[str, Path] = {
            name: Path(path)
            for name, path in (kwargs.get('dir_datasets', None) or {}).items()
        }
        self.data_generator_train = kwargs.get('data_generator_train', None)
        self.data_generator_val = kwargs.get('data_generator_val', None)
        self.df_conditions = kwargs.get('df_conditions', None)
        self.patch_generator = kwargs.get('patch_generator', None)

        # Other optional attributes that may be set later
        self.model_name: str | None = kwargs.get('model_name', None)
        self.dir_tensorboard: Path | None = kwargs.get('dir_tensorboard', None)
        self.data_loader = kwargs.get('data_loader', None)
        # How the statistics in self.adata were computed; set by spatialgraph_stats and
        # used to validate a query against a saved reference space.
        self.stats_config: dict | None = kwargs.get('stats_config', None)

    @property
    def dir_project(self) -> Path | None:
        """Path | None: Root directory for all artifacts. Coerced to ``Path`` on assignment.

        :meta private:
        """
        return self._dir_project

    @dir_project.setter
    def dir_project(self, value: str | Path | None) -> None:
        self._dir_project = Path(value) if value is not None else None

    def require_dir_project(self) -> Path:
        """
        Return ``self.dir_project``, raising a helpful error if it is unset.

        Returns:
            Path: The project root directory.

        Raises:
            ValueError: If ``dir_project`` has not been set.
        """
        if self.dir_project is None:
            raise ValueError(
                'dir_project must be set, either in the constructor '
                "(Phenocoder(dir_project='...')) or by assignment."
            )
        return self.dir_project

    def dir_dataset(self, dataset: str) -> Path:
        """
        Resolve the directory holding a dataset's ``patches.csv`` / ``stats.csv`` / patches.

        Datasets live at ``dir_project/<dataset>`` unless an explicit override was
        registered in ``self.dir_datasets`` (see ``generate_dataset``). This is the single
        place dataset paths are resolved; ``initialize_model``, ``encode`` and
        ``DatasetLoader`` all go through it.

        Args:
            dataset (str): Dataset name.

        Returns:
            Path: Directory containing that dataset.
        """
        if dataset in self.dir_datasets:
            return Path(self.dir_datasets[dataset])
        return Path(self.require_dir_project(), dataset)

    @property
    def dir_reference(self) -> Path:
        """Path: Directory holding saved spatial-graph embedding transforms."""
        return Path(self.require_dir_project(), 'reference')

    def __repr__(self) -> str:
        """
        Return a formatted string representation of the Phenocoder instance.

        Returns:
            str: A summary of the Phenocoder object's structure and configuration.
        """
        lines = ['Phenocoder object with:']

        # SpatialData info
        if self.sdata is not None:
            lines.append(f'sdata: {self.sdata}')
        else:
            lines.append('sdata: None')
        # Adata info
        if self.adata is not None:
            lines.append(f'adata: {self.adata}')
        else:
            lines.append('adata: None')
        # Subunit-level tables, only once they exist
        if self.adata_subunits is not None:
            lines.append(f'adata_subunits: {self.adata_subunits}')
        if self.adata_subunits_agg is not None:
            lines.append(f'adata_subunits_agg: {self.adata_subunits_agg}')
        # Model info
        if self.model is not None:
            model_type = type(self.model).__name__
            lines.append(f'model: {model_type}')
        else:
            lines.append('model: None')

        # Configuration keys
        config_info = []
        if self.sample_key is not None:
            config_info.append(f'sample_key={repr(self.sample_key)}')
        if self.table_key is not None:
            config_info.append(f'table_key={repr(self.table_key)}')
        if self.image_key is not None:
            config_info.append(f'image_key={repr(self.image_key)}')
        if self.spatial_key is not None:
            config_info.append(f'spatial_key={repr(self.spatial_key)}')

        if config_info:
            lines.append(f'config: {", ".join(config_info)}')

        # Project root
        if self.dir_project is not None:
            lines.append(f'dir_project: {self.dir_project}')

        # Dataset info
        if self.datasets is not None and len(self.datasets) > 0:
            lines.append(f'datasets: {len(self.datasets)} dataset(s)')

        return '\n'.join(lines)

    def add_sdata(self, sdata: sd.SpatialData) -> None:
        """
        Add a SpatialData object to the Phenocoder instance.

        Args:
            sdata (SpatialData): The SpatialData object containing spatial omics data
                and microscopy images to be processed.

        Returns:
            None

        Example:
            >>> phenocoder = Phenocoder()
            >>> phenocoder.add_sdata(sdata)
        """
        self.sdata = sdata

    def generate_dataset(
        self,
        dataset: str,
        dir_dataset: str | Path | None = None,
        patch_size: tuple[int, int] = (128, 128),
        spatial_key_index: str | None = None,
        scale: bool = True,
        metadata_keys: list[str] | None = None,
        scale_percentile: float = 1,
        scale_per_sample: bool = True,
        n_samples: int | None = None,
        n_patches: int | None = None,
        patch_transform: PatchTransform | None = None,
        n_workers: int = 1,
    ) -> None:
        """
        Generate an image patch dataset for phenotyping from input microscopy images.

        Creates image patches from input images and segmentation masks, with options for
        sampling strategies and multi-channel processing. The generated dataset is used
        for training the variational autoencoder model.

        Args:
            dataset (str): Name/identifier for the dataset being generated.
            dir_dataset (str | Path | None, optional): Where to write this dataset. Defaults to
                ``dir_project/<dataset>``, which is what you want unless the patches need to
                live elsewhere (a scratch disk, or a dataset shared read-only between
                projects). Passing it registers an override in ``self.dir_datasets`` for this
                dataset only and does **not** change ``self.dir_project``.
            patch_size (tuple[int, int], optional): Patch (height, width) extracted around each
                object. Must match the height/width of the model's input_shape. Defaults to (128, 128).
            spatial_key_index (str | None, optional): Spatial key index to use, integer relating to z-index in image array.
            If None, uses the instance's spatial_key attribute. Defaults to None.
            scale (bool, optional): Whether to scale the image patches. Defaults to True. With
                ``scale=False`` no image statistics are computed and no ``stats.csv`` is written.
            metadata_keys (list[str] | None, optional): Additional columns from the table's
                ``.obs`` to carry into ``patches.csv`` so they can be used as conditioning
                variables (e.g. a ``sample``/donor column). Defaults to None.
            scale_percentile (float, optional): Percentile (0-100) for the per-slice low/high
                used in normalization; the high uses ``100 - scale_percentile``. Defaults to 1
                (1/99 stretch).
            scale_per_sample (bool, optional): If True (default), normalize each sample to its
                own intensity range (per sample+channel). If False, use one global range per
                channel across all samples (original behaviour). NOTE: pass the SAME value to
                ``encode`` so training and inference scale identically.
            n_samples (int | None, optional): Number of samples to randomly select. Defaults to
                None (all samples).
            n_patches (int | None, optional): Number of patches to randomly select. Defaults to
                None (all patches).
            patch_transform (callable | None, optional): ``patch_transform(patch, obs_row)``,
                applied to each cut (and, if ``scale``, scaled) (c, h, w) patch; ``obs_row`` is
                the object's row of the table's ``.obs``. What it returns is what is written,
                so it may change the number of channels (set ``input_shape`` to match) and the
                dtype. Its name is written to ``dataset.yaml`` and from there to the model's
                ``config.yaml``; pass the same transform to ``encode``. Defaults to None.
            n_workers (int, optional): Number of processes writing patches, one sample each at
                a time; memory is about ``n_workers`` times the largest image. The files are
                identical to ``n_workers=1``. With ``n_workers > 1``, ``patch_transform`` must
                be a module-level function or a ``functools.partial`` of one. Defaults to 1.

        Returns:
            None

        Raises:
            ValueError: If neither ``dir_project`` nor ``dir_dataset`` is set.

        Example:
            >>> phenocoder.generate_dataset(
            ...     dataset="experiment_001",
            ...     patch_size=(32, 32),
            ...     spatial_key_index="spatial_index",
            ... )
        """
        if spatial_key_index is None:
            spatial_key_index = self.spatial_key

        if dir_dataset is not None:
            self.dir_datasets[dataset] = Path(dir_dataset)
        elif self.dir_project is None:
            raise ValueError(
                'Set dir_project (e.g. Phenocoder(dir_project=...)) or pass '
                'dir_dataset to generate_dataset().'
            )

        # `datasets` records names; the same dataset regenerated must not be listed twice.
        if self.datasets is None:
            self.datasets = []
        if dataset not in self.datasets:
            self.datasets.append(dataset)
        self.patch_generator = PatchGenerator(
            sdata=self.sdata,
            sample_key=self.sample_key,
            table_key=self.table_key,
            image_key=self.image_key,
            spatial_key=spatial_key_index,
            scale=scale,
            patch_size=patch_size,
            metadata_keys=metadata_keys,
            scale_percentile=scale_percentile,
            scale_per_sample=scale_per_sample,
            patch_transform=patch_transform,
        )
        self.patch_generator.generate_dataset(
            dataset,
            dir_dataset=self.dir_dataset(dataset),
            n_samples=n_samples,
            n_patches=n_patches,
            n_workers=n_workers,
        )

    def initialize_model(
        self,
        n_latent_dim: int,
        n_dense_dim: int,
        conditions: list[str],
        dropout: float = 0.25,
        batch_size: int = 64,
        n_workers: int = 1,
        input_shape: tuple[int, ...] = (128, 128, 4),
        conv_layers: tuple[int, ...] = (8, 16, 32, 64, 128),
        beta: float = 0.01,
        flip: bool = False,
        shuffle: bool = True,
    ) -> None:
        """
        Initialize a CVAE or conditional CVAE model with specified parameters.

        Sets up the model architecture, data generators, and saves configuration files.
        Creates model directory structure and prepares the model for training.

        Args:
            n_latent_dim (int): Dimensionality of the latent space.
            n_dense_dim (int): Dimensionality of dense layers in the model.
            conditions (list[str]): List of column names in the data to use as conditions
                for conditional VAE. If empty list or None, uses non-conditional CVAE.
            dropout (float, optional): Dropout rate for regularization. Defaults to 0.25.
            batch_size (int, optional): Batch size for training. Defaults to 64.
            n_workers (int, optional): Number of workers for data loading. Defaults to 1.
            input_shape (tuple[int, int, int], optional): Input image shape (height, width, channels).
                Defaults to (128, 128, 4).
            conv_layers (tuple[int, ...], optional): Number of filters in each convolutional layer.
                Defaults to (8, 16, 32, 64, 128).
            beta (float, optional): Beta parameter for beta-VAE (controls KL divergence weight).
                Defaults to 0.01.
            flip (bool, optional): Whether to flip images horizontally during training. Defaults to False.
            shuffle (bool, optional): Whether to shuffle the training data. Defaults to True.

        Returns:
            None

        Raises:
            ValueError: If dir_project is not specified.
            ValueError: If datasets is not specified.

        Example:
            >>> # Non-conditional model
            >>> phenocoder.initialize_model(
            ...     n_latent_dim=64,
            ...     n_dense_dim=256,
            ...     conditions=[],
            ...     dropout=0.25,
            ...     beta=0.01
            ... )
            >>> # Conditional model
            >>> phenocoder.initialize_model(
            ...     n_latent_dim=64,
            ...     n_dense_dim=256,
            ...     conditions=['dataset', 'z'],
            ...     dropout=0.25,
            ...     beta=0.01
            ... )
        """
        self.model_name = f'latent_{n_latent_dim}_dense_{n_dense_dim}_dropout_{dropout}_beta_{beta}_{pd.Timestamp.now().strftime("%Y%m%d-%H%M%S")}'
        if conditions:
            self.model_name = f'cond_{self.model_name}'
        dir_project = self.require_dir_project()
        if not self.datasets:
            raise ValueError('.datasets must be specified')
        self.model_dir = Path(dir_project, 'models', self.model_name)
        self.model_dir.mkdir(parents=True, exist_ok=True)

        self.data_loader = DatasetLoader(
            datasets=self.datasets,
            dir_datasets={ds: self.dir_dataset(ds) for ds in self.datasets},
            sample_key=self.sample_key,
        )
        # set_train_val_split loads the datasets itself (patches.csv / stats.csv), so they
        # are read once. Pass batch_size through: the split truncation and the generators
        # must agree on it, or patches are dropped to align with 64 while batching happens
        # at another size.
        self.data_loader.set_train_val_split(batch_size=batch_size)
        # What `encode` needs from the training datasets, kept with the model so it can
        # encode without them (e.g. on a node where only the model directory is available):
        # the image statistics, where the datasets have them (none with scale=False), and the
        # dataset each sample was generated into, from the full patches.csv files (the split
        # above drops a remainder of the patches).
        if self.data_loader.stats is not None:
            self.data_loader.stats.to_csv(Path(self.model_dir, 'stats.csv'), index=False)
        pd.DataFrame(
            list(self._datasets_sample_to_dataset().items()),
            columns=[self.sample_key, 'dataset'],
        ).to_csv(Path(self.model_dir, 'sample_datasets.csv'), index=False)

        self.model_config = {
            'n_latent_dim': n_latent_dim,
            'n_dense_dim': n_dense_dim,
            'input_shape': list(input_shape),
            'conv_layers': list(conv_layers),
            'dropout': dropout,
            # Dataset *names*; resolved against dir_project at load time so a project
            # directory stays relocatable. Only genuine out-of-tree overrides are stored
            # as paths, in `dir_datasets`.
            'datasets': list(self.datasets),
            'dir_datasets': {
                name: str(path) for name, path in self.dir_datasets.items()
            },
            'batch_size': batch_size,
            'n_workers': n_workers,
            'beta': beta,
            # name of the transform the training patches were made with (from each
            # dataset's dataset.yaml); encode() warns if given a different one
            'patch_transform': self.data_loader.get_patch_transform(),
        }

        if conditions:
            (
                self.data_generator_train,
                self.data_generator_val,
                self.model_oh_enc,
            ) = self.data_loader.get_generators(
                conditions=conditions,
                batch_size=batch_size,
                dim=input_shape[:2],
                n_channels=input_shape[-1],
                flip=flip,
                shuffle=shuffle,
                n_workers=n_workers,
            )
            self.model_config.update(
                {
                    'conditional': True,
                    'conditions_dim': self.data_generator_train.conditions.shape[-1],
                }
            )
        else:
            self.data_generator_train, self.data_generator_val = (
                self.data_loader.get_generators(
                    batch_size=batch_size,
                    dim=input_shape[:2],
                    n_channels=input_shape[-1],
                    flip=flip,
                    shuffle=shuffle,
                    n_workers=n_workers,
                )
            )
            self.model_config.update({'conditional': False})

        with open(Path(self.model_dir, 'config.yaml'), 'w') as file:
            yaml.dump(self.model_config, file)

        # set up model
        if self.model_config['conditional']:
            self.model = CondCVAE(
                n_classes=self.data_generator_train.conditions.shape[-1],
                input_shape=input_shape,
                latent_dim=n_latent_dim,
                dense_dim=n_dense_dim,
                conv_layers=conv_layers,
                dropout=dropout,
                beta=beta,
            )
            joblib.dump(self.model_oh_enc, Path(self.model_dir, 'oh_encoder.joblib'))
        else:
            self.model = CVAE(
                input_shape=input_shape,
                latent_dim=n_latent_dim,
                dense_dim=n_dense_dim,
                conv_layers=conv_layers,
                dropout=dropout,
                beta=beta,
            )

    def load_model(self) -> None:
        """
        Load a pre-trained phenocoder model from disk.

        Reconstructs the model architecture from saved configuration and loads
        the trained weights. Also loads the one-hot encoder for conditional models.

        ``dir_project``, ``datasets`` and ``dir_datasets`` are restored from the config's
        location and contents, so a loaded model can be used with ``encode`` directly. The
        config lives at ``dir_project/models/<model_name>/config.yaml``, so the project root
        is recovered from the path rather than stored, keeping the directory relocatable.

        Returns:
            None

        Note:
            Requires model_config to be set to the path of the configuration file.

        Example:
            >>> phenocoder.model_config = "path/to/config.yaml"
            >>> phenocoder.load_model()
        """
        config_path = Path(self.model_config)
        self.model_dir = config_path.parent

        with open(self.model_config, 'r') as file:
            self.model_config = yaml.load(file, Loader=yaml.FullLoader)

        # dir_project/models/<model_name>/config.yaml -> dir_project
        if self.dir_project is None:
            self.dir_project = config_path.parent.parent.parent
        # A config written before the dir_* rename carries `dataset_dirs`. Reading it with
        # .get('dir_datasets') would silently ignore the overrides and resolve those datasets
        # under dir_project instead, so say so rather than quietly looking in the wrong place.
        if 'dataset_dirs' in self.model_config:
            raise ValueError(
                f'{config_path} uses the old "dataset_dirs" key; it is now "dir_datasets". '
                'Rename it in the config, or regenerate the model.'
            )
        # Restore dataset bookkeeping; `encode` iterates these to find patches.csv/stats.csv.
        if self.model_config.get('datasets'):
            self.datasets = list(self.model_config['datasets'])
        for name, path in (self.model_config.get('dir_datasets') or {}).items():
            self.dir_datasets.setdefault(name, Path(path))

        if self.model_config['conditional']:
            self.model = CondCVAE(
                input_shape=tuple(self.model_config['input_shape']),
                latent_dim=self.model_config['n_latent_dim'],
                dense_dim=self.model_config['n_dense_dim'],
                conv_layers=tuple(self.model_config['conv_layers']),
                n_classes=self.model_config['conditions_dim'],
            )
            self.model_oh_enc = joblib.load(Path(self.model_dir, 'oh_encoder.joblib'))
            # Encoders saved before `handle_unknown='ignore'` became the default would refuse
            # a condition value the training patches never had (e.g. a sparse z plane).
            self.model_oh_enc.handle_unknown = 'ignore'
        else:
            self.model = CVAE(
                input_shape=tuple(self.model_config['input_shape']),
                latent_dim=self.model_config['n_latent_dim'],
                dense_dim=self.model_config['n_dense_dim'],
                conv_layers=tuple(self.model_config['conv_layers']),
            )
        self.model.compile()
        self.model.build(tuple(self.model_config['input_shape']))
        self.model.load_weights(Path(self.model_dir, 'model.weights.h5'))

    def summarize_model(self) -> None:
        """
        Display model architecture and configuration summary.

        Prints the model configuration parameters and architecture summaries
        for both encoder and decoder components.

        Returns:
            None

        Example:
            >>> phenocoder.summarize_model()
        """
        print('Model summary:')
        for key, value in self.model_config.items():
            print(f'{key}: {value}')
        self.model.encoder.summary()
        self.model.decoder.summary()

    def train(
        self,
        n_epochs: int = 100,
        learning_rate: float = 0.001,
        min_learning_rate: float = 0.0001,
        factor_learning_rate: float = 0.2,
        learning_rate_patience: int = 3,
        early_stopping_patience: int = 5,
        plot: bool = True,
        n_preview: int = 300,
        plot_frac: float = 0.001,
        resume_from: str | Path | None = None,
    ) -> None:
        """
        Train the initialized model with specified hyperparameters and callbacks.

        Performs model training with early stopping, learning rate reduction, and
        TensorBoard logging. Optionally generates visualization plots.

        After every epoch the weights are checkpointed under ``<model_dir>/checkpoints/``
        (``last.weights.h5``, ``best.weights.h5``, ``state.yaml``; see
        ``phenocoder.checkpoints``), so a run that is stopped (e.g. by a job time limit)
        loses at most one epoch.

        Args:
            n_epochs (int, optional): Maximum number of training epochs. Defaults to 100.
            learning_rate (float, optional): Initial learning rate for optimizer. Defaults to 0.001.
            min_learning_rate (float, optional): Minimum learning rate for learning rate scheduler.
                Defaults to 0.0001.
            factor_learning_rate (float, optional): Multiplicative factor by which the learning
                rate is reduced on plateau (ReduceLROnPlateau). Defaults to 0.2.
            learning_rate_patience (int, optional): Number of epochs without improvement before
                reducing learning rate. Defaults to 3.
            early_stopping_patience (int, optional): Number of epochs without improvement before
                stopping training. Defaults to 5.
            plot (bool, optional): Whether to generate visualization plots after training.
                Defaults to True.
            n_preview (int, optional): Number of samples to use for reconstruction plots.
                Defaults to 300.
            plot_frac (float, optional): Fraction of data to use for latent space visualization.
                Defaults to 0.001.
            resume_from (str | Path | None, optional): ``model_dir`` of an earlier run with the
                same architecture. Its last checkpointed weights and learning rate are loaded and
                training continues at the next epoch (counting on to ``n_epochs`` in total); the
                new run's checkpoints go to this model's own ``model_dir``, and its config records
                ``resumed_from``. Adam's moment estimates and the early-stopping / learning-rate
                patience counters start afresh. Defaults to None.

        Returns:
            None

        Raises:
            ValueError: If ``resume_from`` has no checkpoint or a different architecture.

        Example:
            >>> phenocoder.train(
            ...     n_epochs=200,
            ...     learning_rate=0.0005,
            ...     early_stopping_patience=10,
            ...     plot=True
            ... )
        """
        self.dir_tensorboard = Path(
            self.require_dir_project(), 'tensorboard_logs', self.model_name
        )

        if not self.dir_tensorboard.exists():
            self.dir_tensorboard.mkdir(parents=True, exist_ok=True)

        initial_epoch, best = 0, None
        if resume_from is not None:
            state, weights = read_resume_point(resume_from, self.model_config)
            self.model.build(tuple(self.model_config['input_shape']))
            self.model.load_weights(weights)
            initial_epoch = int(state['epoch'])
            learning_rate = float(state['learning_rate'])
            best = state.get('best_val_loss')
            self.model_config['resumed_from'] = {
                'model_dir': str(resume_from),
                'epoch': initial_epoch,
            }
            with open(Path(self.model_dir, 'config.yaml'), 'w') as file:
                yaml.dump(self.model_config, file)
            if n_epochs <= initial_epoch:
                warnings.warn(
                    f'resume_from has {initial_epoch} epochs already, n_epochs={n_epochs}: '
                    'nothing to train; raise n_epochs to continue',
                    stacklevel=2,
                )

        self.model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate))

        self.model.fit(
            self.data_generator_train,
            validation_data=self.data_generator_val,
            epochs=n_epochs,
            initial_epoch=initial_epoch,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=early_stopping_patience,
                    restore_best_weights=True,
                ),
                keras.callbacks.TensorBoard(log_dir=self.dir_tensorboard),
                keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=factor_learning_rate,
                    patience=learning_rate_patience,
                    min_lr=min_learning_rate,
                ),
                # after ReduceLROnPlateau, so it records the rate the next epoch starts with
                EpochCheckpoint(
                    Path(self.model_dir, CHECKPOINT_DIR),
                    best=best,
                    input_shape=tuple(self.model_config['input_shape']),
                ),
            ],
        )

        self.model.build(self.model_config['input_shape'])
        self.model.save_weights(Path(self.model_dir, 'model.weights.h5'))

        if plot:
            write_training_plots_to_tensorboard(
                self.model,
                self.data_generator_train,
                self.model_oh_enc,
                self.dir_tensorboard,
                n_preview=n_preview,
                plot_frac=plot_frac,
            )

    def _datasets_sample_to_dataset(self) -> dict:
        """
        Map each sample to the dataset it was generated into, from the datasets themselves.

        Read from the saved ``patches.csv`` files, so a project with several datasets
        labels every sample with its own rather than with one name for all of them.

        Returns:
            dict: ``{sample: dataset}`` over every sample in ``self.datasets``.

        Raises:
            ValueError: If ``.datasets`` is empty.
        """
        if not self.datasets:
            raise ValueError(
                '.datasets is empty -- encode() needs the training datasets to '
                'recover per-sample scaling and dataset labels. Set it explicitly, '
                'or load a model whose config.yaml records them.'
            )
        patches_meta = pd.concat(
            [
                pd.read_csv(Path(self.dir_dataset(ds), 'patches.csv'))
                for ds in self.datasets
            ],
            ignore_index=True,
        )
        return patches_meta.groupby(self.sample_key)['dataset'].first().to_dict()

    def _sample_to_dataset(self) -> dict:
        """
        Map each training sample to the dataset it was generated into.

        Read from ``sample_datasets.csv`` in the model directory, which ``initialize_model``
        keeps so that the training datasets need not be present to encode; models saved
        before then fall back to the datasets' ``patches.csv`` files.

        Returns:
            dict: ``{sample: dataset}``.
        """
        if self.model_dir is not None and Path(self.model_dir, 'sample_datasets.csv').exists():
            kept = pd.read_csv(Path(self.model_dir, 'sample_datasets.csv'))
            return kept.groupby(self.sample_key)['dataset'].first().to_dict()
        return self._datasets_sample_to_dataset()

    def _dataset_labels(self, patches: pd.DataFrame, dataset: str | None) -> pd.Series:
        """
        The ``dataset`` label of every patch, for the ``'dataset'`` condition.

        Training samples keep their own dataset. A sample the model was not trained on gets
        ``dataset``, else the model's only training dataset; with several and none given,
        a model conditioned on ``'dataset'`` cannot encode it.

        Args:
            patches (pd.DataFrame): The patch table, with the sample column.
            dataset (str | None): The label of samples the model was not trained on.

        Returns:
            pd.Series: One label per patch (NaN where none applies).

        Raises:
            ValueError: If a sample needs a label that cannot be told.
        """
        labels = patches[self.sample_key].map(self._sample_to_dataset())
        unseen = labels.isna()
        if not unseen.any():
            return labels
        fill = dataset
        if fill is None and len(self.datasets or []) == 1:
            fill = self.datasets[0]
        conditioned_on_dataset = self.model_config['conditional'] and (
            'dataset' in self.model_oh_enc.feature_names_in_
        )
        if fill is None and conditioned_on_dataset:
            raise ValueError(
                f'{patches.loc[unseen, self.sample_key].nunique()} sample(s) are not in the '
                f"model's training datasets {self.datasets}, and the model is conditioned "
                'on "dataset": pass encode(dataset=...) to say which dataset they belong to.'
            )
        return labels if fill is None else labels.fillna(fill)

    def encode(
        self,
        batch_size: int = 64,
        scale: bool = True,
        spatial_key_index: str = None,
        scale_percentile: int = 1,
        scale_per_sample: bool = True,
        spatial_message_passing_radius: int = None,
        patch_transform: PatchTransform | None = None,
        dataset: str | None = None,
    ) -> None:
        """
        Encode nuclei patches into latent space representations using the trained model.

        Processes all samples in the SpatialData object, extracts nuclei patches,
        and encodes them into the learned latent space. Results are aggregated
        by nucleus label and returned as an AnnData object.

        Args:
            batch_size (int, optional): Batch size for encoding predictions. Defaults to 64.
            scale (bool, optional): Whether to intensity-scale patches before encoding. Used
                only when the patch_generator is (re)built here. Defaults to True.
                A patch_generator left by ``generate_dataset`` is reused with its own scaling,
                but its patch table is rebuilt in full, so every object is encoded even after
                ``generate_dataset(n_patches=...)``.
            spatial_key_index (str | None, optional): obsm key (integer z-index coords) used to
                extract patches. If None, falls back to self.spatial_key. Defaults to None.
            scale_percentile (float, optional): Percentile (0-100) for per-slice low/high, used
                only when the patch_generator is (re)built here. MUST match the value used in
                ``generate_dataset`` for this model's dataset. Defaults to 1.
            scale_per_sample (bool, optional): Per-sample vs global normalization, used only when
                the patch_generator is (re)built here. MUST match ``generate_dataset`` for this
                model's dataset, else inference scales differently than training. Defaults to True.
            spatial_message_passing_radius (int | None, optional): If set, smooth each sample's
                latents over a spatial neighborhood graph of this radius (degree-normalized
                aggregation), stored in ``.layers['spatial_message_passing']``. If None, no
                message passing is applied. Defaults to None.
            patch_transform (callable | None, optional): The transform the training patches
                were made with (see ``generate_dataset``); applied to every patch before
                encoding, also when the patch_generator from ``generate_dataset`` is reused.
                A warning is raised if its name differs from the one in the model's
                ``config.yaml``. Defaults to None.
            dataset (str | None, optional): The ``dataset`` label of samples the model was not
                trained on. Needed only when the model is conditioned on ``'dataset'`` and was
                trained on several; with a single training dataset that one is used. Samples
                the model was trained on keep their own. Defaults to None.

        Returns:
            None: The encoded latents are written to ``self.sdata.tables['phenocoder']`` as an
                AnnData object (latents in ``.X``, object metadata carried in ``.obs``/``.obsm``,
                latent dimensions named ``phc_latent_{i}`` in ``.var``).

        Note:
            The condition names ``'z'`` and ``'dataset'`` are treated specially: ``'z'`` is
            derived from the spatial coordinates and ``'dataset'`` is reconstructed from the
            training patches. Any other condition columns are carried over from the
            table's ``.obs``.

            The scaling ranges and dataset labels are read from what ``initialize_model``
            saved in the model directory (``stats.csv``, ``sample_datasets.csv``), so the
            training datasets need not be present; models saved before then fall back to the
            datasets' own ``stats.csv`` / ``patches.csv``. With ``scale_per_sample``, a sample
            missing from those statistics is scaled to the range of its own image.

        Example:
            >>> phenocoder.encode(batch_size=128, spatial_message_passing_radius=50)
            >>> phenocoder.sdata.tables['phenocoder']  # AnnData of latents
        """
        trained_with = self.model_config.get('patch_transform')
        given = patch_transform_name(patch_transform)
        if given != trained_with:
            warnings.warn(
                f'encode() was given patch_transform={given!r}, but the model was trained '
                f'on patches made with {trained_with!r}. The latents will not be '
                'comparable to training; pass the same transform to encode().',
                stacklevel=2,
            )
        adatas = []
        samples = self.sdata.tables[self.table_key].obs[self.sample_key].unique()
        if self.patch_generator is not None:
            # A reused generator keeps the scaling it was built with; encode()'s own
            # scale argument is not applied to it, so say so rather than returning
            # latents that silently disagree with what was asked for.
            if bool(self.patch_generator.scale) != bool(scale):
                warnings.warn(
                    f'encode(scale={scale!r}) is reusing the patch generator from '
                    f'generate_dataset(scale={self.patch_generator.scale!r}), whose '
                    'scaling is kept. Encode from a fresh Phenocoder to apply '
                    f'scale={scale!r}.',
                    stacklevel=2,
                )
            self.patch_generator.patch_transform = patch_transform
            # Reuse the generator from generate_dataset, with its scaling percentiles, but
            # rebuild its full patch table: generate_dataset(n_patches=...) leaves only the
            # sampled patches in it, and every object must be encoded.
            self.patch_generator.init_patches()
            # Label each sample from the saved patches.csv rather than from the
            # generator's own `dataset`, which only names the last one generated.
            self.patch_generator.patches['dataset'] = self._dataset_labels(
                self.patch_generator.patches, dataset
            )
        else:
            if spatial_key_index is None:
                spatial_key_index = self.spatial_key
            # condition columns the encoder was trained on that must be carried
            # from obs into the patches dataframe; 'z' comes from spatial coords and
            # 'dataset' is reconstructed from the saved patches.csv below.
            metadata_keys = None
            if self.model_config['conditional']:
                metadata_keys = [
                    c
                    for c in self.model_oh_enc.feature_names_in_
                    if c not in ('z', 'dataset')
                ]
            self.patch_generator = PatchGenerator(
                sdata=self.sdata,
                sample_key=self.sample_key,
                table_key=self.table_key,
                image_key=self.image_key,
                spatial_key=spatial_key_index,
                scale=scale,
                patch_size=tuple(self.model_config['input_shape'][:2]),
                metadata_keys=metadata_keys,
                scale_percentile=scale_percentile,
                scale_per_sample=scale_per_sample,
                patch_transform=patch_transform,
            )
            self.patch_generator.init_patches()
            self.patch_generator.patches['dataset'] = self._dataset_labels(
                self.patch_generator.patches, dataset
            )
            if scale:
                missing = self._missing_training_stats()
                if missing:
                    # Drop the half-built generator: it is cached with scale=True and no
                    # percentiles, so the retry this message asks for would reuse it and
                    # fail again with a different error.
                    self.patch_generator = None
                    raise ValueError(
                        f"encode(scale=True) needs each dataset's stats.csv, but "
                        f'{missing} have none: they were generated with scale=False. '
                        'Call encode(scale=False), or regenerate them with scale=True.'
                    )
                self.patch_generator.df_stats = self._training_stats()
                if scale_per_sample:
                    # Each sample is scaled to its own range, so a sample the model was not
                    # trained on gets its range from its own image, as training would have.
                    known = set(
                        self.patch_generator.df_stats['sample_id'].astype(str)
                    )
                    for sample in samples:
                        if str(sample) not in known:
                            self.patch_generator.generate_image_stats(sample)
                self.patch_generator.get_scaling_percentiles()
        for sample in samples:
            patches, df_patches = self.patch_generator.get_patches(sample)
            if df_patches.empty:
                continue
            if self.model_config['conditional']:
                conditions = self.model_oh_enc.transform(
                    df_patches[self.model_oh_enc.feature_names_in_]
                )
                _, _, z = self.model.encoder.predict(
                    [patches, conditions], batch_size=batch_size
                )
            else:
                _, _, z = self.model.encoder.predict(patches, batch_size=batch_size)
            adata = ad.AnnData(
                X=z,
                obs=self.sdata.tables[self.table_key][df_patches.index].obs,
                obsm=self.sdata.tables[self.table_key][df_patches.index].obsm,
                uns=self.sdata.tables[self.table_key][df_patches.index].uns,
                var=pd.DataFrame(
                    index=[f'phc_latent_{i + 1}' for i in range(z.shape[-1])]
                ),
            )
            if spatial_message_passing_radius is not None:
                adata = spatial_message_passing(
                    adata, radius=spatial_message_passing_radius
                )
            adatas.append(adata)
        self.sdata.tables['phenocoder'] = ad.concat(adatas)

    def _missing_training_stats(self) -> list[str]:
        """
        Training datasets whose image statistics ``encode`` cannot read.

        None when the model directory keeps them (``stats.csv``, saved by
        ``initialize_model``); else the datasets without a ``stats.csv`` (generated with
        ``scale=False``).
        """
        if self.model_dir is not None and Path(self.model_dir, 'stats.csv').exists():
            return []
        return [
            ds
            for ds in self.datasets or []
            if not Path(self.dir_dataset(ds), 'stats.csv').exists()
        ]

    def _training_stats(self) -> pd.DataFrame:
        """
        The per-slice image statistics of the training samples, for scaling in ``encode``.

        From the model directory's ``stats.csv``, else (models saved before it was kept)
        from the training datasets' own ``stats.csv``.
        """
        if self.model_dir is not None and Path(self.model_dir, 'stats.csv').exists():
            return pd.read_csv(Path(self.model_dir, 'stats.csv'))
        return pd.concat(
            [pd.read_csv(Path(self.dir_dataset(ds), 'stats.csv')) for ds in self.datasets],
            ignore_index=True,
        )

    def spatialgraph_stats(
        self,
        cluster_key: str = 'leiden',
        spatial_key: str = 'spatial',
        radii: tuple[int, ...] = (25, 50),
        table_key: str | None = None,
        stats: list[str] | None = None,
        chull_min_nds: int = 10,
        chull_min_degree: int = 3,
        percentiles: tuple[float, ...] = (25, 50, 75),
        use_subunits: bool = False,
        dim_subunit: tuple[int, int, int] = (500, 500, 100),
        min_obs_per_subunit: int = 100,
        max_obs_per_subunit: int | None = None,
        subunit_random_state: int | None = 0,
        verbose: bool = False,
        progress: bool = True,
        min_clusters: int = 2,
    ) -> None:
        """
        Generate statistics for spatial neighborhood graphs of each sample or subunit.

        Computes spatial graph-based statistics such as neighborhood composition,
        spatial clustering coefficients, and other graph-based metrics for each
        sample (or spatial subunit within samples) using the SpatialGraphAnalyzer.

        Args:
            cluster_key (str, optional): Key in adata.obs containing cluster labels.
                Defaults to 'leiden'.
            spatial_key (str, optional): Key in adata.obsm containing spatial coordinates.
                Defaults to 'spatial'.
            radii (tuple[int, ...], optional): Tuple of radii to use for spatial neighbor
                calculations. Defaults to (25, 50).
            table_key (str | None, optional): Key in sdata.tables to analyze. If None,
                uses self.table_key. Defaults to None.
            stats (list[str] | None, optional): Which stat groups to compute. Valid options:
                'interactions', 'centrality', 'connectivity', 'moran_features',
                'moran_clusters', 'distribution_interactions', 'distribution_features',
                'chull', 'counts'. If None, all groups are computed. Defaults to None. The
                two 'distribution_' groups describe the per-node distributions behind the
                graph-wide statistics, and can be dropped independently of them. Note
                'counts' (cluster composition) and the raw-value half of
                'distribution_features' are radius-independent, so those columns carry no
                ``radius:`` prefix.
            chull_min_nds (int, optional): Minimum number of nodes per connected component for
                convex-hull statistics. Only used if 'chull' is in stats. Defaults to 10.
            chull_min_degree (int, optional): Minimum node degree before extracting convex-hull
                connected components. Only used if 'chull' is in stats. Defaults to 3.
            percentiles (tuple[float, ...], optional): Percentiles reported by the
                'distribution_interactions' and 'distribution_features' groups, on a 0-100
                scale (note ``aggregate_subunits`` takes its own percentiles in [0, 1]).
                Both groups always report the mean and sd; each percentile adds a further
                ``n_clusters ** 2 * 2`` columns per radius to 'distribution_interactions'
                and ``n_vars`` to each half of 'distribution_features'. Pass () for mean
                and sd only. Recorded in ``stats_config``; a reference and its queries must
                use the same value. Defaults to (25, 50, 75).
            use_subunits (bool, optional): Whether to partition samples into spatial
                subunits and compute statistics per subunit instead of per sample.
                Defaults to False.
            dim_subunit (tuple[int, int, int], optional): Dimensions (x, y, z) of each
                spatial subunit in micrometers. Only used if use_subunits=True.
                Defaults to (500, 500, 100).
            min_obs_per_subunit (int, optional): Minimum number of observations required
                per subunit. Subunits with fewer observations are filtered out.
                Only used if use_subunits=True. Defaults to 100.
            max_obs_per_subunit (int | None, optional): Maximum number of observations
                per subunit. Subunits with more observations are randomly subsampled.
                If None, no subsampling is performed. Only used if use_subunits=True.
                Defaults to None.
            subunit_random_state (int | None, optional): Seed for the per-subunit
                random subsampling draw, so a run with max_obs_per_subunit set is
                reproducible. Each sample is seeded from this value combined with its
                sample name, so a sample's draw does not depend on the other samples
                in the run. Pass None to draw from OS entropy. Only used if
                use_subunits=True and max_obs_per_subunit is not None. Defaults to 0.
            verbose (bool, optional): Whether to print progress information during
                subunit partitioning. Defaults to False.
            progress (bool, optional): Whether to display tqdm progress bars while
                partitioning samples and computing statistics. Defaults to True.
            min_clusters (int, optional): Skip a sample or subunit with fewer clusters than
                this. With 1, a one-cluster sample is encoded: its interactions and
                cluster autocorrelation are trivial, but counts, connectivity, centrality,
                hulls and feature autocorrelation are defined. Recorded in
                ``stats_config``; a reference and its queries must use the same value.
                Defaults to 2.

        Returns:
            None

        Raises:
            ValueError: If table_key is not specified and self.table_key is None.
            ValueError: If cluster_key is not found in the table's obs.

        Note:
            Results are stored in self.adata as an AnnData object with one row per
            sample (if use_subunits=False) or per subunit (if use_subunits=True)
            containing all computed spatial statistics.

            A sample or subunit is skipped, with a warning, when it has no cells, when it
            has fewer than ``min_clusters`` clusters, or when no cell lies within any
            requested radius of another. The last case leaves no spatial structure to measure -- every
            graph-derived statistic would be 0 -- and usually means ``radii`` does not
            match the units of the spatial coordinates. If every sample is skipped this
            way, the per-sample warnings name the radius involved.

        Example:
            >>> # Sample-level analysis
            >>> phenocoder.spatialgraph_stats(
            ...     cluster_key='leiden',
            ...     radii=(25, 50, 100)
            ... )
            >>> # Subunit-level analysis
            >>> phenocoder.spatialgraph_stats(
            ...     cluster_key='leiden',
            ...     radii=(25, 50),
            ...     use_subunits=True,
            ...     dim_subunit=(500, 500, 100),
            ...     min_obs_per_subunit=100
            ... )
        """
        if table_key is None:
            table_key = self.table_key

        if table_key is None:
            raise ValueError('table_key must be specified or set in self.table_key')

        if table_key not in self.sdata.tables:
            raise ValueError(f'Table {table_key} not found in sdata.tables')

        adata = self.sdata.tables[table_key]
        # NumPy StringDType arrays in uns (e.g. scanpy *_colors) crash copy.deepcopy,
        # which AnnData.copy() uses when subsetting per sample/subunit below.
        _coerce_stringdtype_uns(adata)

        if cluster_key not in adata.obs.columns:
            raise ValueError(
                f'cluster_key "{cluster_key}" not found in adata.obs. '
                f'Available columns: {list(adata.obs.columns)}'
            )

        # Several statistics name their columns from `cluster_key`'s *categories* rather
        # than from the labels a given sample happens to contain (see
        # SpatialGraphAnalyzer.get_interactions / get_centrality / get_connectivity), which
        # is what keeps the feature set identical across samples. AnnData subsetting keeps
        # unused categories, so that holds -- but only if the column is Categorical.
        # get_moran_cluster uses pd.get_dummies, which silently emits only-observed columns
        # for an object/string column. Coerce once, here, so the invariant is guaranteed
        # rather than assumed.
        if not isinstance(adata.obs[cluster_key].dtype, pd.CategoricalDtype):
            adata.obs[cluster_key] = pd.Categorical(adata.obs[cluster_key])
        cluster_categories = [
            str(c) for c in adata.obs[cluster_key].cat.categories.tolist()
        ]

        if spatial_key not in adata.obsm.keys():
            raise ValueError(
                f'spatial_key "{spatial_key}" not found in adata.obsm. '
                f'Available keys: {list(adata.obsm.keys())}'
            )

        if self.sample_key is None:
            raise ValueError('sample_key must be specified')

        if self.sample_key not in adata.obs.columns:
            raise ValueError(
                f'sample_key "{self.sample_key}" not found in adata.obs. '
                f'Available columns: {list(adata.obs.columns)}'
            )

        # Get unique samples, and the row positions belonging to each.
        #
        # Both loops below need one sample's rows at a time. Selecting them with a
        # boolean mask (`adata[adata.obs[sample_key] == sample]`) rescans the whole
        # sample column once per sample, making the loop O(n_samples * n_obs) in the
        # indexing alone. On a 38M-row table with 82k samples that is ~1.7 s per
        # sample -- more than the statistics themselves cost. One grouping pass up
        # front makes each selection O(rows in that sample).
        #
        # `samples` still comes from .unique() so the iteration order, and the
        # handling of a sample_key value that groupby drops (NaN -> no rows -> the
        # "has no cells" warning below), are exactly as before.
        samples = adata.obs[self.sample_key].unique()
        sample_rows = adata.obs.groupby(
            self.sample_key, sort=False, observed=True
        ).indices
        no_rows = np.empty(0, dtype=int)

        results = []

        if use_subunits:
            # Import SpatialSubunitSampler
            from phenocoder.sampling import SpatialSubunitSampler, sample_seed

            # Pass 1: partition every sample so the total subunit count (and thus a
            # meaningful progress total) is known before any statistics are computed.
            adata_samples = {}
            work_items = []
            for sample in tqdm(
                samples, desc='Partitioning samples', disable=not progress
            ):
                # Subset data for this sample
                adata_sample = adata[sample_rows.get(sample, no_rows)].copy()

                # Check if sample has enough cells
                if len(adata_sample) == 0:
                    tqdm.write(f'Warning: Sample {sample} has no cells, skipping.')
                    continue

                # Partition into subunits. Each sample gets its own sampler, so the
                # seed is derived per sample rather than shared; see sample_seed().
                seed = (
                    None
                    if subunit_random_state is None
                    else sample_seed(subunit_random_state, sample)
                )
                sampler = SpatialSubunitSampler(
                    adata=adata_sample,
                    dim_subunit=dim_subunit,
                    min_obs=min_obs_per_subunit,
                    spatial_key=spatial_key,
                    verbose=verbose,
                    random_state=seed,
                )
                sampler.partition()
                sampler.filter()

                if max_obs_per_subunit is not None:
                    sampler.sample(max_obs=max_obs_per_subunit)

                if len(sampler.subunits) == 0:
                    tqdm.write(
                        f'Warning: Sample {sample} has no valid subunits after filtering, skipping.'
                    )
                    continue

                if verbose:
                    tqdm.write(
                        f'Sample {sample}: {len(sampler.subunits)} subunits after filtering'
                    )

                # Keep one copy per sample; work items reference it by key so large
                # AnnData objects are not duplicated per subunit.
                adata_samples[sample] = adata_sample
                for subunit_key, subunit_data in sampler.subunits.items():
                    work_items.append((sample, subunit_key, subunit_data))

            # Pass 2: compute statistics for every collected subunit under one bar.
            for sample, subunit_key, subunit_data in tqdm(
                work_items,
                desc='Computing spatial graph stats',
                disable=not progress,
            ):
                adata_sample = adata_samples[sample]
                # Get observations for this subunit
                subunit_obs_indices = subunit_data['obs_indices']
                adata_subunit = adata_sample[subunit_obs_indices].copy()

                # Check if subunit has enough cells and clusters
                if len(adata_subunit) == 0:
                    continue

                n_clusters = len(adata_subunit.obs[cluster_key].unique())
                if n_clusters < min_clusters:
                    if verbose:
                        tqdm.write(
                            f'Warning: Sample {sample}, subunit {subunit_key} has '
                            f'{n_clusters} cluster(s), skipping (min_clusters={min_clusters}).'
                        )
                    continue

                # Run spatial graph analysis for this subunit
                try:
                    subunit_index = f'{sample}_subunit_{subunit_data["id"]}'
                    sga = SpatialGraphAnalyzer(
                        adata=adata_subunit,
                        cluster_key=cluster_key,
                        spatial_key=spatial_key,
                        radii=radii,
                        index=subunit_index,
                        stats=stats,
                        chull_min_nds=chull_min_nds,
                        chull_min_degree=chull_min_degree,
                        percentiles=percentiles,
                    )
                    sga.run()
                    df_subunit = sga.to_df()

                    # Add metadata columns
                    df_subunit[self.sample_key] = sample
                    df_subunit['subunit_id'] = subunit_data['id']
                    df_subunit['subunit_key'] = str(subunit_key)
                    df_subunit['subunit_n_obs'] = len(subunit_obs_indices)

                    results.append(df_subunit)
                except EmptyGraphError as e:
                    # Not a failure: there is genuinely nothing spatial to measure. Always
                    # reported, unlike the verbose-gated warnings around it -- an edgeless
                    # graph usually means radii does not match the coordinate units, which
                    # would otherwise silently drop every subunit.
                    tqdm.write(
                        f'Warning: Sample {sample}, subunit {subunit_key} skipped: {e}'
                    )
                    continue
                except Exception as e:
                    if verbose:
                        tqdm.write(
                            f'Warning: Failed to compute stats for sample {sample}, '
                            f'subunit {subunit_key}: {str(e)}'
                        )
                    continue

            if len(results) == 0:
                print('Warning: No spatial statistics computed for any subunits.')
                return

            df_stats = pd.concat(results, axis=0, join='outer')
            df_stats = df_stats.fillna(0)

            # Set index but keep sample_key and subunit metadata as columns
            df_stats = df_stats.reset_index(drop=True)

            # Separate metadata from stats
            metadata_cols = [
                self.sample_key,
                'subunit_id',
                'subunit_key',
                'subunit_n_obs',
            ]
            stat_cols = [col for col in df_stats.columns if col not in metadata_cols]

            adata_subunits = ad.AnnData(
                X=df_stats[stat_cols].values,
                obs=df_stats[metadata_cols].reset_index(drop=True),
                var=pd.DataFrame(index=stat_cols),
            )
            self.adata_subunits = adata_subunits
            # self.adata is kept pointing at the subunit table as well: callers written
            # before adata_subunits existed read the result from here. Built once and
            # assigned to both names, so neither is a view of the other.
            self.adata = adata_subunits

        else:
            # sample-level analysis
            for sample in tqdm(
                samples,
                desc='Computing spatial graph stats',
                disable=not progress,
            ):
                # Subset data for this sample
                adata_sample = adata[sample_rows.get(sample, no_rows)].copy()

                # Check if sample has enough cells and clusters
                if len(adata_sample) == 0:
                    tqdm.write(f'Warning: Sample {sample} has no cells, skipping.')
                    continue

                n_clusters = len(adata_sample.obs[cluster_key].unique())
                if n_clusters < min_clusters:
                    tqdm.write(
                        f'Warning: Sample {sample} has {n_clusters} cluster(s), '
                        f'skipping (min_clusters={min_clusters}).'
                    )
                    continue

                # Run spatial graph analysis
                try:
                    sga = SpatialGraphAnalyzer(
                        adata=adata_sample,
                        cluster_key=cluster_key,
                        spatial_key=spatial_key,
                        radii=radii,
                        index=str(sample),
                        stats=stats,
                        chull_min_nds=chull_min_nds,
                        chull_min_degree=chull_min_degree,
                        percentiles=percentiles,
                    )
                    sga.run()
                    df_sample = sga.to_df()
                    results.append(df_sample)
                except EmptyGraphError as e:
                    # Not a failure; see the subunit branch above.
                    tqdm.write(f'Warning: Sample {sample} skipped: {e}')
                    continue
                except Exception as e:
                    tqdm.write(
                        f'Warning: Failed to compute stats for sample {sample}: {str(e)}'
                    )
                    continue

            if len(results) == 0:
                raise ValueError(
                    'Warning: No spatial statistics computed for any samples.'
                )
                return

            df_stats = pd.concat(results, axis=0, join='outer')
            df_stats = df_stats.fillna(0)
            df_stats.index.name = self.sample_key
            df_stats = df_stats.loc[:, ~df_stats.columns.duplicated()]

            self.adata = ad.AnnData(
                X=df_stats.values,
                obs=pd.DataFrame(index=df_stats.index),
                var=pd.DataFrame(index=df_stats.columns),
            )

        # Record how these statistics were produced. A matching feature *set* is not enough
        # to make two runs comparable -- statistics at different radii carry identical
        # column names -- so reference mapping validates this config too.
        self.stats_config = {
            'cluster_key': cluster_key,
            'radii': tuple(radii),
            'stats': list(stats) if stats is not None else None,
            'cluster_categories': cluster_categories,
            'min_clusters': min_clusters,
            'percentiles': list(percentiles),
        }

    # Which attribute each public target name refers to, and the call that fills it.
    _TARGETS = {
        'adata': ('adata', 'spatialgraph_stats()'),
        'subunits': ('adata_subunits', 'spatialgraph_stats(use_subunits=True)'),
        'subunits_agg': ('adata_subunits_agg', 'aggregate_subunits()'),
    }

    def _resolve_target(self, target: str) -> str:
        """
        Map a public target name to the attribute holding that statistics table.

        Args:
            target (str): One of ``'adata'``, ``'subunits'``, ``'subunits_agg'``.

        Returns:
            str: Name of the attribute to read and write.

        Raises:
            ValueError: If the name is unknown, or that table has not been computed.
        """
        if target not in self._TARGETS:
            raise ValueError(
                f'Unknown target {target!r}. Valid targets: {sorted(self._TARGETS)}.'
            )
        attr, producer = self._TARGETS[target]
        if getattr(self, attr) is None:
            raise ValueError(
                f'self.{attr} is None. Run {producer} first to compute the statistics '
                f'to embed.'
            )
        return attr

    def aggregate_subunits(
        self,
        descriptors: tuple[str, ...] = ('mean', 'median', 'sd', 'skew'),
        percentiles: tuple[float, ...] = (0.25, 0.75),
        min_subunits: int = 2,
        verbose: bool = False,
    ) -> None:
        """
        Summarize how each subunit-level feature is distributed within every sample.

        Takes the per-subunit statistics in ``self.adata_subunits`` and reduces them to
        one row per sample, where each column describes the distribution of one feature
        across that sample's subunits (its mean, spread, skewness and so on). The result
        is written to ``self.adata_subunits_agg`` and can be embedded with
        ``spatialgraph_embedding(target='subunits_agg')``.

        Where a subunit-level embedding compares regions, this compares whole samples by
        their internal spatial heterogeneity: two organoids with the same average
        composition but different variability across subunits separate here and not in
        the per-subunit table.

        Args:
            descriptors (tuple[str, ...], optional): Which distribution descriptors to
                compute. Supported: ``'mean'``, ``'median'``, ``'sd'``, ``'var'``,
                ``'min'``, ``'max'``, ``'skew'``, ``'kurt'``, ``'percentile'``.
                ``'percentile'`` expands to one column per entry in ``percentiles``.
                Column order follows this argument. Defaults to
                ``('mean', 'median', 'sd', 'skew')``; ``'kurt'`` is omitted by default as
                it needs at least 4 subunits and is the noisiest at this feature width.
            percentiles (tuple[float, ...], optional): Quantiles in [0, 1] to compute when
                ``'percentile'`` is in ``descriptors``. Defaults to ``(0.25, 0.75)``.
            min_subunits (int, optional): Skip any sample with fewer than this many
                subunits. Raised automatically where a requested descriptor needs more
                (``sd``/``var`` need 2, ``skew`` 3, ``kurt`` 4), since below that pandas
                returns NaN and a zero-fill would report a fabricated spread of 0.
                Defaults to 2.
            verbose (bool, optional): Print the per-sample subunit counts and the
                resulting feature count. Defaults to False.

        Returns:
            None: Writes ``self.adata_subunits_agg``, with one row per surviving sample.
                ``self.adata`` and ``self.adata_subunits`` are left untouched.

        Raises:
            ValueError: If ``self.adata_subunits`` is unset, if ``sample_key`` is missing
                from it, if a descriptor name or percentile is invalid, or if no sample
                has enough subunits for the requested descriptors.

        Note:
            Features are named ``desc:<descriptor>_<original feature>`` (percentiles as
            ``desc:p25_...``). The prefix form is deliberate: 588 of the existing subunit
            features already end in ``_mean``/``_sd``/``_var``, so a suffix could not be
            told apart from a feature natively named that way.

        Example:
            >>> pheno.spatialgraph_stats(cluster_key='leiden', use_subunits=True)
            >>> pheno.aggregate_subunits(descriptors=('mean', 'sd'))
            >>> pheno.spatialgraph_embedding(
            ...     n_dim=10, target='subunits_agg', min_variance=0.0
            ... )
        """
        if self.adata_subunits is None:
            raise ValueError(
                'self.adata_subunits is None. Run '
                'spatialgraph_stats(use_subunits=True) first to compute the per-subunit '
                'statistics to aggregate.'
            )
        if self.sample_key is None:
            raise ValueError(
                'sample_key is not set on this Phenocoder, so subunits cannot be '
                'grouped into samples.'
            )
        if self.sample_key not in self.adata_subunits.obs.columns:
            raise ValueError(
                f'sample_key {self.sample_key!r} not found in adata_subunits.obs. '
                f'Available columns: {list(self.adata_subunits.obs.columns)}'
            )

        # Minimum subunits each descriptor needs before pandas returns NaN. sd/var use
        # ddof=1, skew and kurt need the third and fourth moments to be defined.
        required = {
            'mean': 1,
            'median': 1,
            'min': 1,
            'max': 1,
            'percentile': 1,
            'sd': 2,
            'var': 2,
            'skew': 3,
            'kurt': 4,
        }

        descriptors = tuple(descriptors)
        if not descriptors:
            raise ValueError('descriptors is empty; pass at least one.')
        unknown = [d for d in descriptors if d not in required]
        if unknown:
            raise ValueError(
                f'Unknown descriptor(s) {unknown}. '
                f'Valid descriptors: {sorted(required)}.'
            )
        duplicates = sorted({d for d in descriptors if descriptors.count(d) > 1})
        if duplicates:
            raise ValueError(f'Duplicate descriptor(s) {duplicates} in descriptors.')
        if 'percentile' in descriptors:
            if not len(percentiles):
                raise ValueError(
                    "descriptors includes 'percentile' but percentiles is empty."
                )
            bad = [q for q in percentiles if not 0.0 <= q <= 1.0]
            if bad:
                raise ValueError(f'percentiles must lie in [0, 1]; got {bad}.')

        df = self.adata_subunits.to_df()
        sample_ids = self.adata_subunits.obs[self.sample_key].astype(str)
        df[self.sample_key] = sample_ids.values

        # Refuse samples that cannot support the requested descriptors rather than
        # emitting NaN: the downstream zero-fill would turn an unknown spread into a
        # reported spread of exactly 0, indistinguishable from a uniform sample. This
        # mirrors how spatialgraph_stats refuses edgeless graphs and sparse clusters.
        counts = sample_ids.value_counts()
        needed = max(required[d] for d in descriptors)
        threshold = max(needed, min_subunits)
        binding = max(descriptors, key=lambda d: required[d])
        keep_samples = counts[counts >= threshold].index.tolist()
        for sample, n in counts.items():
            if n < threshold:
                reason = (
                    f'{binding!r} needs >= {required[binding]}'
                    if required[binding] >= min_subunits
                    else f'min_subunits={min_subunits}'
                )
                print(
                    f'Warning: Sample {sample} has {n} subunit(s); {reason}. '
                    f'Skipping sample.'
                )
        if not keep_samples:
            raise ValueError(
                f'No sample has the {threshold} subunits required by '
                f'descriptors={descriptors} (min_subunits={min_subunits}). '
                f'Subunit counts: {counts.to_dict()}. Lower min_obs_per_subunit or '
                f'use a smaller dim_subunit in spatialgraph_stats, or request fewer '
                f'descriptors.'
            )

        # Preserve the order samples appear in, rather than value_counts' frequency order.
        ordered = [s for s in dict.fromkeys(sample_ids.tolist()) if s in keep_samples]
        df = df[df[self.sample_key].isin(keep_samples)]
        grouped = df.groupby(self.sample_key, observed=True)
        feature_names = list(self.adata_subunits.var_names)

        def _labelled(frame: pd.DataFrame, label: str) -> pd.DataFrame:
            frame = frame.reindex(index=ordered, columns=feature_names)
            frame.columns = [f'desc:{label}_{name}' for name in frame.columns]
            return frame

        parts: list[pd.DataFrame] = []
        for descriptor in descriptors:
            if descriptor == 'mean':
                parts.append(_labelled(grouped.mean(), 'mean'))
            elif descriptor == 'median':
                parts.append(_labelled(grouped.median(), 'median'))
            elif descriptor == 'sd':
                parts.append(_labelled(grouped.std(), 'sd'))
            elif descriptor == 'var':
                parts.append(_labelled(grouped.var(), 'var'))
            elif descriptor == 'min':
                parts.append(_labelled(grouped.min(), 'min'))
            elif descriptor == 'max':
                parts.append(_labelled(grouped.max(), 'max'))
            elif descriptor == 'skew':
                parts.append(_labelled(grouped.skew(), 'skew'))
            elif descriptor == 'kurt':
                # kurt is not exposed on GroupBy, unlike skew, so it goes through apply.
                parts.append(
                    _labelled(
                        grouped.apply(lambda d: d.kurt(), include_groups=False), 'kurt'
                    )
                )
            elif descriptor == 'percentile':
                for q in percentiles:
                    # p25 rather than p0.25; strip the trailing zeros of e.g. 0.50.
                    label = f'p{q * 100:g}'
                    parts.append(_labelled(grouped.quantile(q), label))

        df_agg = pd.concat(parts, axis=1)

        # A constant feature gives skew == 0.0 rather than NaN, so anything NaN here is a
        # genuinely undefined descriptor and the sample filter above should have caught it.
        n_nan = int(df_agg.isna().to_numpy().sum())
        if n_nan:
            print(
                f'Warning: {n_nan} aggregated value(s) are NaN and were set to 0. This '
                f'is unexpected after the subunit-count filter -- check for all-NaN '
                f'features in adata_subunits.'
            )
            df_agg = df_agg.fillna(0)

        obs = pd.DataFrame(index=pd.Index(ordered, name=self.sample_key))
        obs[self.sample_key] = ordered
        obs['n_subunits'] = counts.reindex(ordered).to_numpy()
        if 'subunit_n_obs' in self.adata_subunits.obs.columns:
            # Cells behind each sample's retained subunits, summed.
            obs['subunit_n_obs'] = (
                self.adata_subunits.obs.assign(**{self.sample_key: sample_ids.values})
                .groupby(self.sample_key, observed=True)['subunit_n_obs']
                .sum()
                .reindex(ordered)
                .to_numpy()
            )

        self.adata_subunits_agg = ad.AnnData(
            X=df_agg.to_numpy(dtype=float),
            obs=obs,
            var=pd.DataFrame(index=list(df_agg.columns)),
        )

        if verbose:
            print(
                f'Aggregated {len(ordered)} sample(s) from '
                f'{self.adata_subunits.n_obs} subunits: '
                f'{len(feature_names)} features x {len(descriptors)} descriptor(s) '
                f'-> {self.adata_subunits_agg.n_vars} columns.'
            )
            for sample in ordered:
                print(f'  {sample}: {counts[sample]} subunits')

        # Recorded so reference mapping can reject a query aggregated differently. Unlike
        # the subsampling seed, a differing descriptor set is a genuine incompatibility:
        # align_features would zero-fill the missing descriptor columns and the mismatch
        # would pass silently.
        if self.stats_config is None:
            self.stats_config = {}
        self.stats_config['aggregation'] = {
            'descriptors': list(descriptors),
            'percentiles': list(percentiles) if 'percentile' in descriptors else [],
        }

    def spatialgraph_embedding(
        self,
        n_dim: int,
        scale: bool = True,
        batch_correction: bool = False,
        batch_key: str = None,
        confounder_key: str = None,
        n_neighbors: int = 15,
        umap: bool = True,
        obs_keys: str | list[str] | None = None,
        save_transform: bool = False,
        transform_path: str | Path | None = None,
        min_variance: float | None = None,
        target: str = 'adata',
    ) -> None:
        """
        Generate spatial graph embeddings from all samples.

        Creates low-dimensional embeddings that capture spatial relationships
        between nuclei across all samples in the dataset. This can be used
        for sample-level comparisons and spatial pattern analysis.

        This is the **fit** path: the scaler, PCA and UMAP are fitted on whatever samples
        ``self.adata`` holds. Pass ``save_transform=True`` to persist them, then project new
        samples into that frozen space with
        :meth:`~phenocoder.Phenocoder.spatialgraph_map_query` instead of re-running this.

        Args:
            n_dim (int): Number of principal components to compute.
            scale (bool, optional): Whether to scale the data. Defaults to True.
            batch_correction (bool, optional): Whether to apply batch correction using BBKNN.
                Defaults to False.
            batch_key (str | None, optional): Column name in adata.obs or sdata.tables to use
                for batch correction. Required if batch_correction=True. Defaults to None.
            confounder_key (str | list[str] | None, optional): Column name(s) to use as
                confounders in batch correction. Defaults to None.
            n_neighbors (int, optional): Number of neighbors for neighbor graph construction.
                Used in both bbknn.bbknn and sc.pp.neighbors. Defaults to 15.
            umap (bool, optional): Whether to compute UMAP embedding. Defaults to True.
            obs_keys (str | list[str] | None, optional): Column name(s) in
                ``sdata.tables[table_key].obs`` to carry into ``self.adata.obs`` as
                per-sample metadata (e.g. condition/treatment groups), so the UMAP
                can be colored by them. Each value is taken per sample via
                ``groupby(sample_key).first()`` and must be constant within a sample.
                Defaults to None.
            save_transform (bool, optional): Persist the fitted scaler/PCA/UMAP so new
                samples can later be projected into this exact space. Switches scaling and
                PCA from scanpy to the equivalent sklearn estimators (see Note). Requires
                ``spatialgraph_stats`` to have been run in this session, and is incompatible
                with ``batch_correction``. Defaults to False.
            transform_path (str | Path | None, optional): Where to write the transform.
                Defaults to ``dir_project/reference/embedding_transform.joblib``.
            min_variance (float | None, optional): Drop features whose variance across
                samples (raw values, ddof=0) is at or below this before scaling. Intended
                as a numerical guard rather than a feature-selection knob: in a saved
                reference, a feature with standard deviation 1e-4 turns a raw query
                difference of 0.01 into 92 standard deviations, which then dominates the
                projection. A small absolute value (e.g. ``1e-8``) removes those without
                touching anything that genuinely varies. Dropped features leave
                ``var_names``, and
                :meth:`~phenocoder.Phenocoder.spatialgraph_map_query` then drops them from
                the query too. Defaults to None (keep all).

                The threshold is compared against raw variance, so it is not comparable
                across statistics measured in different units. Median variances differ by
                orders of magnitude between feature families -- composition proportions
                around 0.02, centralities around 0.08, interaction z-scores around 2,
                distances in the hundreds -- so ``min_variance=0.1`` drops essentially
                every composition and centrality feature while leaving every distance and
                count feature in place. Filtering after scaling is not an alternative:
                scaling sets every non-constant feature to variance 1, so the threshold
                would carry no information.
            target (str, optional): Which statistics table to embed. ``'adata'`` (the
                default) embeds ``self.adata``, ``'subunits'`` embeds
                ``self.adata_subunits`` and ``'subunits_agg'`` embeds
                ``self.adata_subunits_agg`` from
                :meth:`~phenocoder.Phenocoder.aggregate_subunits`. Results are written
                back to the table that was embedded. Defaults to ``'adata'``.

        Returns:
            None

        Raises:
            ValueError: If self.adata is None or not set.
            ValueError: If batch_correction=True but batch_key is None.
            ValueError: If batch_key is not found in adata.obs or sdata.tables.
            ValueError: If save_transform=True together with batch_correction=True, or
                without a preceding spatialgraph_stats() call.

        Note:
            ``save_transform=True`` changes the numbers slightly. Scaling switches from
            ``sc.pp.scale`` (ddof=1) to ``StandardScaler`` (ddof=0), a factor of
            ``sqrt(n/(n-1))`` per feature -- 2.6% at 20 samples. PCA *directions* are
            unaffected, absolute coordinates are not, so embeddings fitted with and without
            ``save_transform`` are not directly comparable.

        Note:
            Results are stored in self.adata with:
            - .layers['raw']: Raw data before scaling
            - .obsm['X_pca']: PCA coordinates
            - .obsm['X_umap']: UMAP coordinates (if umap=True)
            plus the neighbor graph in .obsp. (Clustering, e.g. leiden, is left to the caller.)

        Example:
            >>> phenocoder.spatialgraph_embedding(
            ...     n_dim=50,
            ...     batch_correction=True,
            ...     batch_key='plate_id',
            ...     n_neighbors=20
            ... )
        """

        if target == 'adata' and self.adata is None:
            raise ValueError(
                'self.adata is None. Run spatialgraph_stats() first to compute '
                'spatial statistics before generating embeddings.'
            )
        attr = self._resolve_target(target)
        if attr != 'adata':
            # The body below works on self.adata throughout and rebinds it once (the
            # min_variance branch). Point it at the requested table for the duration and
            # restore afterwards, so the result lands on the table that was asked for and
            # a failure part-way cannot leave self.adata aliased to another table.
            previous_adata = self.adata
            self.adata = getattr(self, attr)
            try:
                self._spatialgraph_embedding_impl(
                    n_dim=n_dim,
                    scale=scale,
                    batch_correction=batch_correction,
                    batch_key=batch_key,
                    confounder_key=confounder_key,
                    n_neighbors=n_neighbors,
                    umap=umap,
                    obs_keys=obs_keys,
                    save_transform=save_transform,
                    transform_path=transform_path,
                    min_variance=min_variance,
                )
            finally:
                setattr(self, attr, self.adata)
                self.adata = previous_adata
            return

        self._spatialgraph_embedding_impl(
            n_dim=n_dim,
            scale=scale,
            batch_correction=batch_correction,
            batch_key=batch_key,
            confounder_key=confounder_key,
            n_neighbors=n_neighbors,
            umap=umap,
            obs_keys=obs_keys,
            save_transform=save_transform,
            transform_path=transform_path,
            min_variance=min_variance,
        )

    def _spatialgraph_embedding_impl(
        self,
        n_dim: int,
        scale: bool,
        batch_correction: bool,
        batch_key: str | None,
        confounder_key: str | None,
        n_neighbors: int,
        umap: bool,
        obs_keys: str | list[str] | None,
        save_transform: bool,
        transform_path: str | Path | None,
        min_variance: float | None,
    ) -> None:
        """
        Fit the embedding on ``self.adata``.

        Split out from :meth:`spatialgraph_embedding` so the public method can point
        ``self.adata`` at another statistics table (see its ``target`` argument) without
        this logic needing to know which one it is working on.
        """
        if save_transform and batch_correction:
            # bbknn.ridge_regression mutates .X before PCA and is inherently pooled -- there
            # is no transform-only form, so a saved space could not be reproduced for a
            # query. Leave the reference uncorrected; the batch effect then shows up as a
            # shift in the projected coordinates, which is usually the quantity of interest.
            raise ValueError(
                'save_transform=True is incompatible with batch_correction=True: '
                'bbknn.ridge_regression has no transform-only form, so the fitted space '
                'could not be applied to a query.'
            )
        if save_transform and self.stats_config is None:
            raise ValueError(
                'save_transform requires spatialgraph_stats() to have been run in this '
                'session, so the radii/stats/cluster labels behind these features are '
                'known and can be validated against at query time.'
            )

        # Carry per-sample metadata (e.g. condition groups) into adata.obs so the
        # embedding can be inspected/colored by them. spatialgraph_stats builds the
        # sample-level adata with an empty obs, so these columns are looked up from
        # the source table and mapped on by sample.
        if obs_keys is not None:
            if isinstance(obs_keys, str):
                obs_keys = [obs_keys]
            if self.sdata is None or self.table_key is None:
                raise ValueError(
                    'obs_keys requires self.sdata and self.table_key to look up '
                    'per-sample metadata.'
                )
            table = self.sdata.tables[self.table_key]
            if self.sample_key not in table.obs.columns:
                raise ValueError(
                    f'sample_key "{self.sample_key}" not found in '
                    f'sdata.tables["{self.table_key}"].obs'
                )
            # per-row sample identifier: the sample_key column if present
            # (subunit-level adata), otherwise the index (sample-level adata)
            if self.sample_key in self.adata.obs.columns:
                sample_ids = self.adata.obs[self.sample_key].astype(str)
            else:
                sample_ids = self.adata.obs.index.to_series().astype(str)
            for key in obs_keys:
                if key not in table.obs.columns:
                    raise ValueError(
                        f'obs_key "{key}" not found in '
                        f'sdata.tables["{self.table_key}"].obs. '
                        f'Available columns: {list(table.obs.columns)}'
                    )
                mapping = table.obs.groupby(self.sample_key)[key].first()
                mapping.index = mapping.index.astype(str)
                self.adata.obs[key] = sample_ids.map(mapping.to_dict()).values

        if min_variance is not None:
            X = self.adata.X
            X = X.toarray() if hasattr(X, 'toarray') else np.asarray(X)
            var = np.nanvar(X, axis=0)
            keep = var > min_variance
            if not keep.any():
                raise ValueError(
                    f'min_variance={min_variance} drops all {keep.size} features.'
                )
            print(
                f'Dropping {int((~keep).sum())} of {keep.size} features with variance '
                f'<= {min_variance}.'
            )
            self.adata = self.adata[:, keep].copy()

        # Store raw data
        self.adata.layers['raw'] = self.adata.X.copy()

        # Scale data. When the fitted space is to be saved, use a StandardScaler so there is
        # an object to persist -- sc.pp.scale writes in place and keeps nothing. NOTE the two
        # are not numerically identical: scanpy uses ddof=1, sklearn ddof=0, a factor of
        # sqrt(n/(n-1)) on every feature. PCA directions are unaffected; absolute coordinates
        # are not. Only the save path takes the sklearn branch, so default output is unchanged.
        scaler = None
        if scale:
            if save_transform:
                scaler = StandardScaler()
                self.adata.X = scaler.fit_transform(self.adata.X)
            else:
                sc.pp.scale(self.adata)
            # NaNs here come from NaNs already in the statistics, not from constant
            # features -- both scalers map a constant feature to 0, having set its
            # divisor to 1. A single NaN input is worth zeroing because sc.pp.scale
            # spreads it: one NaN value makes that feature's mean and sd NaN, so the
            # whole column comes back NaN (sklearn leaves just the one entry).
            self.adata.X[np.isnan(self.adata.X)] = 0

        # Handle batch correction metadata
        if batch_correction:
            if confounder_key is None:
                confounder_key = []
            elif isinstance(confounder_key, str):
                confounder_key = [confounder_key]

            if batch_key is None:
                raise ValueError('batch_key must be specified for batch correction')

            # Check if batch_key is in adata.obs
            if batch_key not in self.adata.obs.columns:
                # Try to get it from sdata.tables
                if self.sdata is None or self.table_key is None:
                    raise ValueError(
                        f'batch_key "{batch_key}" not found in adata.obs and '
                        f'sdata/table_key not available for lookup.'
                    )

                if self.table_key not in self.sdata.tables:
                    raise ValueError(
                        f'table_key "{self.table_key}" not found in sdata.tables'
                    )

                table = self.sdata.tables[self.table_key]

                # Check if batch_key exists in the table
                if batch_key not in table.obs.columns:
                    raise ValueError(
                        f'batch_key "{batch_key}" not found in adata.obs or '
                        f'sdata.tables["{self.table_key}"].obs'
                    )

                # Get unique batch values per sample_key
                if self.sample_key not in table.obs.columns:
                    raise ValueError(
                        f'sample_key "{self.sample_key}" not found in '
                        f'sdata.tables["{self.table_key}"].obs'
                    )

                # Create mapping from sample_key to batch_key
                batch_mapping = (
                    table.obs.groupby(self.sample_key)[batch_key].first().to_dict()
                )

                # Map batch_key to adata.obs using the index
                self.adata.obs[batch_key] = self.adata.obs.index.map(batch_mapping)

                # Also add confounder_key if specified
                for conf_key in confounder_key:
                    if conf_key not in self.adata.obs.columns:
                        if conf_key in table.obs.columns:
                            conf_mapping = (
                                table.obs.groupby(self.sample_key)[conf_key]
                                .first()
                                .to_dict()
                            )
                            self.adata.obs[conf_key] = self.adata.obs.index.map(
                                conf_mapping
                            )

            # Apply ridge regression for batch correction
            bbknn.ridge_regression(
                self.adata,
                batch_key=[batch_key],
                confounder_key=confounder_key if confounder_key else [],
            )

        # Check and adjust n_dim if necessary
        max_dim = self.adata.obs.shape[0] - 1
        if n_dim > max_dim:
            print(
                f'Warning: n_dim ({n_dim}) exceeds maximum possible ({max_dim}). '
                f'Setting n_dim to {max_dim}.'
            )
            n_dim = max_dim

        # Compute PCA on every feature. Scanpy's highly_variable_genes is deliberately
        # not offered here: its dispersion is variance/mean, which is undefined for the
        # signed interaction z-scores among these features, and its mean-binning makes
        # the selection depend on each statistic's units. Restrict features with
        # ``min_variance``, or by the experimental design, before calling this.
        pca_model = None
        if save_transform:
            # sklearn's PCA reproduces sc.pp.pca to ~1e-6 on the same matrix, and unlike
            # scanpy leaves behind an object that can project new data. Keep 'arpack' to
            # match scanpy's solver.
            pca_model = PCA(n_components=n_dim, svd_solver='arpack', random_state=0)
            self.adata.obsm['X_pca'] = pca_model.fit_transform(self.adata.X)
        else:
            sc.pp.pca(self.adata, n_comps=n_dim)

        if batch_correction:
            bbknn.bbknn(
                self.adata, batch_key=batch_key, neighbors_within_batch=n_neighbors
            )
        else:
            sc.pp.neighbors(self.adata, n_neighbors=n_neighbors, use_rep='X_pca')

        umap_model = None
        if umap:
            if save_transform:
                # scanpy does not expose the fitted UMAP, so drive umap-learn directly.
                # random_state is pinned: with it, transform() reproduces fit_transform on
                # the reference points exactly, which is what makes the saved space stable.
                umap_model = UMAP(
                    n_components=2,
                    min_dist=0.1,
                    n_neighbors=n_neighbors,
                    random_state=0,
                )
                self.adata.obsm['X_umap'] = umap_model.fit_transform(
                    self.adata.obsm['X_pca']
                )
            else:
                sc.tl.umap(self.adata, n_components=2, min_dist=0.1)

        if save_transform:
            path = save_reference_transform(
                transform_path if transform_path is not None else self.dir_reference,
                scaler=scaler,
                pca=pca_model,
                umap_model=umap_model,
                var_names=self.adata.var_names.tolist(),
                cluster_key=self.stats_config['cluster_key'],
                cluster_categories=self.stats_config['cluster_categories'],
                radii=self.stats_config['radii'],
                stats_groups=self.stats_config['stats'],
                scale=scale,
                min_clusters=self.stats_config.get('min_clusters', 2),
                aggregation=self.stats_config.get('aggregation'),
                percentiles=self.stats_config.get('percentiles', []),
            )
            print(f'Saved embedding transform to {path}')

    def spatialgraph_map_query(
        self,
        transform_path: str | Path | None = None,
        umap: bool = True,
        allow_extra: bool = True,
        validate_config: bool = True,
        clip: float | None = 10.0,
        target: str = 'adata',
    ) -> None:
        """
        Project this object's statistics into a saved reference embedding space.

        Transform-only: the stored scaler, PCA and UMAP are applied as fitted, so the
        reference space is unchanged by whatever the query contains. Use this instead of
        :meth:`~phenocoder.Phenocoder.spatialgraph_embedding` when the axes must stay
        fixed -- for example projecting experimental samples into a space built from a
        simulation parameter sweep.

        Run :meth:`~phenocoder.Phenocoder.spatialgraph_stats` first, with the same
        ``cluster_key``, ``radii`` and ``stats`` used to build the reference.

        Args:
            transform_path (str | Path | None, optional): Transform to load. Defaults to
                ``dir_project/reference/embedding_transform.joblib``.
            umap (bool, optional): Also project into the reference UMAP, if one was saved.
                Defaults to True.
            allow_extra (bool, optional): Drop query-only features (ones the reference has
                no PCA loading for, so they cannot be projected) with a warning. Pass False
                to make them a hard error instead. Defaults to True.
            validate_config (bool, optional): Check the query's ``cluster_key``/``radii``/
                ``stats`` and cluster label set against the reference's. Defaults to True.
            clip (float | None, optional): Clip scaled values to +/- this many standard
                deviations before projecting, bounding the influence of features that barely
                varied in the reference. Pass None to disable. Defaults to 10.0.
            target (str, optional): Which statistics table to project: ``'adata'``,
                ``'subunits'`` or ``'subunits_agg'``. Must match what the reference was
                built from -- project an aggregated query into an aggregated reference.
                Defaults to ``'adata'``.

        Returns:
            None: Coordinates are written to ``self.adata.obsm['X_pca']`` and, when
                available, ``self.adata.obsm['X_umap']``. The unscaled statistics are kept
                in ``.layers['raw']``.

        Raises:
            ValueError: If ``self.adata`` is unset, if the query's features cannot be
                aligned to the reference's, or if the stats configuration differs.
            FileNotFoundError: If no transform exists at ``transform_path``.

        Note:
            Reference points re-projected through the saved UMAP land exactly where they did
            at fit time, but query points are placed by UMAP's approximate ``transform`` and
            are best treated as a visualization. Use the PCA coordinates for quantitative
            comparison.

        Example:
            >>> query.spatialgraph_stats(cluster_key='leiden', radii=(25, 50))
            >>> query.spatialgraph_map_query('ref/reference/embedding_transform.joblib')
            >>> query.adata.obsm['X_pca']  # in reference coordinates
        """
        if target == 'adata' and self.adata is None:
            raise ValueError(
                'self.adata is None. Run spatialgraph_stats() first to compute the '
                'statistics to project.'
            )
        adata = getattr(self, self._resolve_target(target))

        transform = load_transform(
            transform_path if transform_path is not None else self.dir_reference
        )

        if validate_config:
            if self.stats_config is None:
                warnings.warn(
                    'No stats_config on this object (spatialgraph_stats was not run in '
                    'this session), so the query configuration cannot be checked against '
                    'the reference. Feature alignment is still enforced.',
                    stacklevel=2,
                )
            else:
                check_stats_config(
                    transform,
                    cluster_key=self.stats_config['cluster_key'],
                    radii=self.stats_config['radii'],
                    stats_groups=self.stats_config['stats'],
                    cluster_categories=self.stats_config['cluster_categories'],
                    min_clusters=self.stats_config.get('min_clusters', 2),
                    aggregation=self.stats_config.get('aggregation'),
                    percentiles=self.stats_config.get('percentiles', []),
                )

        df = adata.to_df()
        X_pca, X_umap = apply_transform(
            df, transform, allow_extra=allow_extra, umap=umap, clip=clip
        )

        adata.layers['raw'] = adata.X.copy()
        adata.obsm['X_pca'] = X_pca
        if X_umap is not None:
            adata.obsm['X_umap'] = X_umap
