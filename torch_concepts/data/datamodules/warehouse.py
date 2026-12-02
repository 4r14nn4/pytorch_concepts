"""Data loaders for the two-corridor warehouse image benchmark."""

from ..base.datamodule import ConceptDataModule
from ..datasets.warehouse import WarehouseDataset


class WarehouseDataModule(ConceptDataModule):
    """Load cached warehouse maps and reuse the standard split and loader logic.

    Parameters
    ----------
    root : str or path-like, optional
        Directory for generated data. Defaults to ``'./data/warehouse'``.
    d_range : tuple of int, optional
        Inclusive horizontal distance range. Default: (4, 10).
    h_range : tuple of int, optional
        Inclusive detour height range. Default: (2, 5).
    repeats : int, optional
        Rendering offsets per geometry. Default: 4.
    cell_size : int, optional
        Pixels per grid cell, at least 4. Default: 8.
    generation_seed : int, optional
        Seed for map generation, separate from the split seed. Default: 42.
    concept_subset : list of str, optional
        Selection of concept and task labels. Defaults to all labels.
    **kwargs
        Arguments forwarded to :class:`ConceptDataModule`, including
        ``splitter``, ``batch_size``, ``workers``, ``max_samples`` and ``seed``.

    Notes
    -----
    To hold out entire geometries, construct a ``FixedIndicesSplitter`` using
    ``dataset.group_ids`` and assign it before calling ``setup``.

    Examples
    --------
    >>> from torch_concepts.data import WarehouseDataModule
    >>> dm = WarehouseDataModule(root='./data/warehouse', batch_size=32, seed=42)
    >>> dm.setup()
    >>> train_loader = dm.train_dataloader()
    """

    def __init__(
        self,
        root=None,
        d_range=(4, 10),
        h_range=(2, 5),
        repeats=4,
        cell_size=8,
        generation_seed=42,
        concept_subset=None,
        **kwargs,
    ):
        dataset = WarehouseDataset(
            root=root,
            d_range=d_range,
            h_range=h_range,
            repeats=repeats,
            cell_size=cell_size,
            seed=generation_seed,
            concept_subset=concept_subset,
        )
        super().__init__(dataset=dataset, **kwargs)
