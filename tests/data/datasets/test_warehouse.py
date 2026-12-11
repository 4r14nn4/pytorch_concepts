"""Verify topology independently of the generator's distance formula."""

from collections import deque
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from torch_concepts.data import WarehouseDataset, WarehouseDataModule
from torch_concepts.data.datasets.warehouse import warehouse_map
from torch_concepts.data.splitters import FixedIndicesSplitter


def neighbours(mask, point):
    x, y = point
    for xx, yy in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
        if 0 <= yy < mask.shape[0] and 0 <= xx < mask.shape[1] and mask[yy, xx]:
            yield xx, yy


@pytest.mark.parametrize("d,h", list(product(range(3, 11), range(2, 6))))
def test_shortest_paths_and_only_two_candidate_routes(d, h):
    for door, box in product((0, 1), repeat=2):
        scene = warehouse_map(d, h, door, box)
        start, goal = scene["direct"][0], scene["direct"][-1]
        distances, queue = {start: 0}, deque([start])
        while queue:
            current = queue.popleft()
            for nxt in neighbours(scene["walkable"], current):
                if nxt not in distances:
                    distances[nxt] = distances[current] + 1
                    queue.append(nxt)
        assert distances[goal] == scene["steps"]
        assert len(scene["direct"]) - 1 == d
        assert len(scene["detour"]) - 1 == d + 2 * h
        assert all(scene["walkable"][y, x] for x, y in scene["detour"])
        # With both passages clear the graph is a simple cycle: degree two
        # everywhere, and no extra edges connecting the two parallel corridors.
        if door and not box:
            assert all(len(list(neighbours(scene["walkable"], (int(x), int(y))))) == 2
                       for y, x in np.argwhere(scene["walkable"]))


def test_balanced_states_named_labels_and_reproducibility(tmp_path):
    kwargs = dict(d_range=(4, 6), h_range=(2, 3), repeats=2, seed=9)
    dataset = WarehouseDataset(root=tmp_path / "first", **kwargs)
    duplicate = WarehouseDataset(root=tmp_path / "second", **kwargs)
    torch.testing.assert_close(dataset.input_data, duplicate.input_data)
    torch.testing.assert_close(dataset.layouts, duplicate.layouts)
    torch.testing.assert_close(dataset.group_ids, duplicate.group_ids)
    torch.testing.assert_close(dataset.concepts.tensor, duplicate.concepts.tensor)
    assert dataset.input_data.shape == (48, 3, 56, 80)  # default cell_size=8
    assert dataset.input_data.dtype == torch.float32
    assert 0 <= dataset.input_data.min() <= dataset.input_data.max() <= 1
    assert set(dataset.concept_names) == {"d", "h", "door_open", "box_present", "steps"}
    for offset in range(0, len(dataset), 4):
        rows = dataset.layouts[offset:offset + 4]
        assert torch.equal(rows[:, [0, 1, 4, 5]], rows[:1, [0, 1, 4, 5]].expand(4, -1))
        assert rows[:, 2:4].tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]
        assert torch.unique(dataset.input_data[offset:offset + 4], dim=0).shape[0] == 4
    index = dataset.index_for(6, 3, True, True)
    assert dataset.concepts[index:index + 1]["steps"].tensor.item() == 12
    assert dataset.concepts[index:index + 1]["d"].tensor.item() == 6
    sample = dataset[index]
    assert set(sample) == {"inputs", "concepts"}
    assert set(sample["inputs"]) == {"x"}
    assert sample["concepts"]["c"].shape == (5,)


def test_subset_metadata_and_existing_datamodule_loaders(tmp_path):
    dataset = WarehouseDataset(root=tmp_path, d_range=(4, 6), h_range=(2, 3), repeats=1,
                               concept_subset=["d", "box_present", "steps"])
    indices = torch.tensor([5, 1, 5, 20])
    images, layouts, groups = dataset.input_data.clone(), dataset.layouts.clone(), dataset.group_ids.clone()
    dataset._subset_rows(indices)
    torch.testing.assert_close(dataset.input_data, images[indices])
    torch.testing.assert_close(dataset.layouts, layouts[indices])
    torch.testing.assert_close(dataset.group_ids, groups[indices])
    assert set(dataset.concept_names) == {"d", "box_present", "steps"}
    assert dataset.scene(0)["d"] == layouts[5, 0]

    dm = WarehouseDataModule(root=tmp_path, d_range=(4, 6), h_range=(2, 3), repeats=1, batch_size=4,
                             workers=0, splitter=FixedIndicesSplitter(list(range(16)), [16, 17], list(range(18, 24))))
    dm.setup()
    batch = next(iter(dm.train_dataloader()))
    assert batch["inputs"]["x"].shape == (4, 3, 56, 80)
    assert set(batch["concepts"]["c"].annotations.labels) == set(dm.concept_names)


def test_plot_marks_requested_infeasible_route(tmp_path):
    dataset = WarehouseDataset(root=tmp_path, d_range=(6, 6), h_range=(3, 3), repeats=1)
    index = dataset.index_for(6, 3, True, True)
    ax = dataset.plot(index, route="direct")
    assert any(line.get_marker() == "x" for line in ax.lines)
    assert len(ax.images) == 1  # The shared warehouse raster is the background.
    ax.figure.savefig(tmp_path / "warehouse.pdf")
    assert (tmp_path / "warehouse.pdf").read_bytes().startswith(b"%PDF")
    plt.close(ax.figure)


@pytest.mark.parametrize("kwargs", [dict(h_range=(1, 3)), dict(d_range=(2, 4)),
                                    dict(repeats=0), dict(repeats=True), dict(cell_size=3)])
def test_invalid_geometry_or_rendering(kwargs, tmp_path):
    with pytest.raises(ValueError):
        WarehouseDataset(root=tmp_path, **kwargs)


def test_cache_reload_and_concept_selection(tmp_path, monkeypatch):
    settings = dict(root=tmp_path, d_range=(4, 6), h_range=(2, 3), repeats=1)
    original = WarehouseDataset(**settings)
    assert original.raw_paths == []
    assert all(Path(path).is_file() for path in original.processed_paths)

    def unexpected_build(self):
        pytest.fail("A complete cache must be reused without generating images.")

    monkeypatch.setattr(WarehouseDataset, "build", unexpected_build)
    reloaded = WarehouseDataset(**settings)
    selected = WarehouseDataset(**settings, concept_subset=["door_open", "d", "steps"])
    assert reloaded.processed_paths == selected.processed_paths
    torch.testing.assert_close(reloaded.input_data, original.input_data)
    torch.testing.assert_close(reloaded.concepts.tensor, original.concepts.tensor)
    torch.testing.assert_close(reloaded.layouts, original.layouts)
    torch.testing.assert_close(reloaded.group_ids, original.group_ids)
    for name in selected.concept_names:
        torch.testing.assert_close(selected.concepts[name].tensor, original.concepts[name].tensor)
    index = reloaded.index_for(6, 3, True, False)
    assert reloaded.scene(index)["steps"] == 6
    inputs, concepts, annotations, graph = reloaded.load()
    torch.testing.assert_close(inputs, original.input_data)
    assert concepts.shape == (len(original), 5)
    assert annotations.labels == ["d", "h", "door_open", "box_present", "steps"]
    assert graph is None


@pytest.mark.parametrize("override", [dict(d_range=(4, 7)), dict(h_range=(2, 4)),
                                      dict(repeats=2), dict(cell_size=5), dict(seed=17)])
def test_generation_settings_have_independent_caches(tmp_path, override):
    settings = dict(root=tmp_path, d_range=(4, 6), h_range=(2, 3), repeats=1)
    original = WarehouseDataset(**settings)
    other = WarehouseDataset(**{**settings, **override})
    assert not set(original.processed_paths) & set(other.processed_paths)
    reloaded = WarehouseDataset(**settings)
    torch.testing.assert_close(reloaded.input_data, original.input_data)
    torch.testing.assert_close(reloaded.layouts, original.layouts)
    torch.testing.assert_close(reloaded.group_ids, original.group_ids)


def test_incomplete_cache_is_rebuilt(tmp_path):
    settings = dict(root=tmp_path, d_range=(4, 4), h_range=(2, 2), repeats=1)
    original = WarehouseDataset(**settings)
    Path(original.processed_paths[-1]).unlink()
    rebuilt = WarehouseDataset(**settings)
    torch.testing.assert_close(rebuilt.input_data, original.input_data)
    torch.testing.assert_close(rebuilt.layouts, original.layouts)
    torch.testing.assert_close(rebuilt.group_ids, original.group_ids)


def test_datamodule_subsampling_preserves_full_cache(tmp_path):
    settings = dict(root=tmp_path, d_range=(4, 6), h_range=(2, 3), repeats=1)
    original = WarehouseDataset(**settings, seed=9)
    dm = WarehouseDataModule(**settings, generation_seed=9, seed=3, max_samples=12,
                             batch_size=4, workers=0)
    assert len(dm.dataset) == 12
    for index in range(len(dm.dataset)):
        scene = dm.dataset.scene(index)
        assert scene["d"] == dm.dataset.concepts[index:index + 1]["d"].tensor.item()
        assert scene["steps"] == dm.dataset.concepts[index:index + 1]["steps"].tensor.item()
    dm.setup()
    batch = next(iter(dm.train_dataloader()))
    assert set(batch["concepts"]["c"].annotations.labels) == set(original.concept_names)
    reloaded = WarehouseDataset(**settings, seed=9)
    assert len(reloaded) == len(original)
    torch.testing.assert_close(reloaded.layouts, original.layouts)
