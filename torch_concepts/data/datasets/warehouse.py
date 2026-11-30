"""Small warehouse images with exactly two candidate robot-to-parcel routes."""

from itertools import product
import os
from typing import List, Optional, Tuple

import numpy as np
import torch

from ...annotations import Annotations
from ..base.dataset import ConceptDataset


CONCEPT_NAMES = ["d", "h", "door_open", "box_present"]
TASK_NAMES = ["steps"]
COLORS = {
    "wall": (0.83, 0.87, 0.91), "floor": (0.98, 0.98, 0.96),
    "robot": (0.13, 0.40, 0.66), "parcel": (0.94, 0.67, 0.22),
    "open": (0.12, 0.55, 0.43), "closed": (0.76, 0.25, 0.27),
    "box": (0.61, 0.39, 0.23), "direct": (0.04, 0.54, 0.57),
    "detour": (0.88, 0.48, 0.12),
}


def warehouse_map(d, h, door_open, box_present, *, left=1, top=1, shape=None):
    """Return the two cell paths and the actual traversability mask.

    Movement is four-neighbour. ``h >= 2`` leaves a wall between the parallel
    corridors; ``d >= 3`` leaves two distinct interior cells for door and box.
    The target formula belongs to the generator, never to the trained model.
    """
    if d < 3 or h < 2:
        raise ValueError("The map needs d >= 3 and h >= 2.")
    shape = (top + h + 2, left + d + 2) if shape is None else shape
    if left < 1 or top < 1 or left + d >= shape[1] - 1 or top + h >= shape[0] - 1:
        raise ValueError("The corridors must fit inside the grid with a wall border.")
    bottom = top + h
    direct = [(left + i, bottom) for i in range(d + 1)]
    detour = ([(left, y) for y in range(bottom, top - 1, -1)]
              + [(left + i, top) for i in range(1, d + 1)]
              + [(left + d, y) for y in range(top + 1, bottom + 1)])
    door, box = direct[d // 2], direct[d // 2 + 1]
    walkable = np.zeros(shape, dtype=bool)
    for x, y in direct + detour:
        walkable[y, x] = True
    if not door_open:
        walkable[door[1], door[0]] = False
    if box_present:
        walkable[box[1], box[0]] = False
    route = "direct" if door_open and not box_present else "detour"
    return dict(d=d, h=h, door_open=bool(door_open), box_present=bool(box_present),
                direct=direct, detour=detour, door=door, box=box, walkable=walkable,
                route=route, steps=d if route == "direct" else d + 2 * h)


def render_warehouse(scene, cell_size=4):
    """Render an RGB tensor without text, paths, target values or route labels."""
    floor = np.empty((*scene["walkable"].shape, 3), dtype=np.float32)
    floor[:] = COLORS["wall"]
    for x, y in scene["direct"] + scene["detour"]:
        floor[y, x] = COLORS["floor"]
    image = floor.repeat(cell_size, axis=0).repeat(cell_size, axis=1)

    def tile(position):
        x, y = position
        return image[y * cell_size:(y + 1) * cell_size,
                     x * cell_size:(x + 1) * cell_size]

    door = tile(scene["door"])
    if scene["door_open"]:
        door[1:3, 1:-1] = COLORS["open"]
    else:
        door[:, cell_size // 2 - 1:cell_size // 2 + 1] = COLORS["closed"]
    if scene["box_present"]:
        box = tile(scene["box"])
        box[1:-1, 1:-1] = COLORS["box"]
        np.fill_diagonal(box[..., 0], 0.35)
    robot = tile(scene["direct"][0])
    robot[1:-1, 1:-1] = COLORS["robot"]
    robot[1, 1] = robot[1, -2] = 1.
    parcel = tile(scene["direct"][-1])
    parcel[1:-1, 1:-1] = COLORS["parcel"]
    parcel[1:-1, cell_size // 2] = 0.95
    return torch.from_numpy(image).permute(2, 0, 1).contiguous()


def plot_warehouse(scene, *, route=None, ax=None, dimensions=True):
    """Draw a vector map; save its figure as PDF/SVG for a paper.

    ``route`` may be ``'direct'`` or ``'detour'``, including an infeasible direct
    route. A red cross then marks the blocking cell. No shortest-path oracle is
    used to change the requested route.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

    if route not in (None, "direct", "detour"):
        raise ValueError("route must be None, 'direct' or 'detour'.")
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    rows, columns = scene["walkable"].shape
    corridor = set(scene["direct"] + scene["detour"])
    for y in range(rows):
        for x in range(columns):
            color = COLORS["floor"] if (x, y) in corridor else COLORS["wall"]
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor=color,
                                   edgecolor="white", linewidth=0.7, zorder=0))
            if (x, y) not in corridor and 0 < y < rows - 1 and 0 < x < columns - 1:
                ax.plot([x + .2, x + .8], [y + .4, y + .4], color="#b9c5d2", lw=1)
                ax.plot([x + .2, x + .8], [y + .65, y + .65], color="#b9c5d2", lw=1)

    if route is not None:
        points = np.asarray(scene[route], dtype=float) + .5
        ax.plot(points[:, 0], points[:, 1], color=COLORS[route], linewidth=3.8,
                solid_capstyle="round", solid_joinstyle="round", zorder=3)
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>",
                                     mutation_scale=16, color=COLORS[route], lw=2, zorder=4))

    x, y = scene["door"]
    color = COLORS["open"] if scene["door_open"] else COLORS["closed"]
    if scene["door_open"]:
        ax.plot([x + .15, x + .85], [y + .15, y + .15], color=color, lw=4, zorder=5)
        ax.add_patch(Arc((x + .15, y + .15), 1.3, 1.3, theta1=0, theta2=90,
                         color=color, linewidth=1.2, linestyle="--", zorder=4))
    else:
        ax.plot([x + .5, x + .5], [y + .05, y + .95], color=color, lw=5, zorder=5)
        ax.add_patch(Circle((x + .62, y + .5), .045, color="white", zorder=6))
    if scene["box_present"]:
        x, y = scene["box"]
        ax.add_patch(FancyBboxPatch((x + .12, y + .12), .76, .76,
                                    boxstyle="round,pad=0.01,rounding_size=0.04",
                                    facecolor=COLORS["box"], edgecolor="#72472b", zorder=6))
        ax.plot([x + .2, x + .8], [y + .2, y + .8], color="#e6bc8e", lw=1.5, zorder=7)
        ax.plot([x + .2, x + .8], [y + .8, y + .2], color="#e6bc8e", lw=1.5, zorder=7)

    x, y = scene["direct"][0]
    ax.add_patch(FancyBboxPatch((x + .13, y + .2), .74, .62,
                                boxstyle="round,pad=0.01,rounding_size=0.12",
                                facecolor=COLORS["robot"], edgecolor="white", lw=1.4, zorder=8))
    for eye in (.34, .66):
        ax.add_patch(Circle((x + eye, y + .43), .065, color="white", zorder=9))
    ax.plot([x + .5, x + .5], [y + .2, y + .05], color=COLORS["robot"], lw=2, zorder=8)
    x, y = scene["direct"][-1]
    ax.add_patch(Rectangle((x + .17, y + .17), .66, .66, facecolor=COLORS["parcel"],
                           edgecolor="#a66b14", linewidth=1.3, zorder=8))
    ax.plot([x + .5, x + .5], [y + .17, y + .83], color="#fff0c9", lw=3, zorder=9)

    if route == "direct" and scene["route"] != "direct":
        blocked = scene["box"] if scene["box_present"] else scene["door"]
        ax.plot(blocked[0] + .5, blocked[1] + .5, marker="x", color="#9f2635",
                markersize=16, markeredgewidth=2.5, zorder=10)
    if dimensions:
        left, bottom = scene["direct"][0]
        top = scene["detour"][scene["h"]][1]
        style = dict(arrowstyle="<->", color="#42546a", lw=1)
        ax.annotate("", (left + .5, bottom + 1.05),
                    (left + scene["d"] + .5, bottom + 1.05), arrowprops=style)
        ax.text(left + scene["d"] / 2 + .5, bottom + 1.43,
                f"d = {scene['d']}", ha="center", fontsize=10, color="#42546a")
        ax.annotate("", (left - .28, top + .5), (left - .28, bottom + .5), arrowprops=style)
        ax.text(left - .65, top + scene["h"] / 2 + .5, f"h = {scene['h']}",
                rotation=90, ha="center", va="center", fontsize=10, color="#42546a")
    ax.set(xlim=(-.25, columns + .15), ylim=(rows + .1, -.2), aspect="equal")
    ax.axis("off")
    return ax


class WarehouseDataset(ConceptDataset):
    """Procedurally generated warehouse images with two candidate routes.

    All four door/box states occur for every geometry and rendering offset.
    Images contain a robot, parcel, door and optional crate. Four-neighbour
    shortest distance is ``d`` when the door is open and the crate absent,
    otherwise ``d + 2*h``. Batches expose only images, four annotated concepts
    and the task ``steps``; there is no expert or route supervision.

    Parameters
    ----------
    root : str or path-like, optional
        Directory for generated data. Defaults to ``'./data/warehouse'``.
        Matching generation settings reuse the saved data.
    d_range : tuple of int, optional
        Inclusive horizontal distance range, with minimum 3. Default: (4, 10).
    h_range : tuple of int, optional
        Inclusive detour height range, with minimum 2 to prevent shortcuts.
        Default: (2, 5).
    repeats : int, optional
        Number of rendering offsets per geometry. Default: 4.
    cell_size : int, optional
        Pixels per grid cell, at least 4. Default: 4.
    seed : int, optional
        Local NumPy generator seed. Default: 42.
    concept_subset : list of str, optional
        Selection of concept and task labels. Defaults to all labels.

    Attributes
    ----------
    layouts : torch.Tensor
        Scene parameters ``[d, h, door_open, box_present, left, top]`` per row.
    group_ids : torch.Tensor
        Geometry group per row. All states and offsets of the same ``(d, h)``
        pair share a group, allowing geometry-disjoint train/test splits.
    grid_shape : tuple of int
        Common grid height and width, in cells.

    Notes
    -----
    The standard ``load()`` / ``load_raw()`` / ``build()`` pipeline generates
    data on first use and loads it into memory on subsequent runs. Cache
    filenames include all generation settings; concept selection does not
    change the saved data. Samples and collation use :class:`ConceptDataset`.

    ``plot`` uses vector artists, so saving its figure as PDF/SVG exports a
    vector drawing. Matplotlib is imported only when plotting.

    Examples
    --------
    >>> from torch_concepts.data import WarehouseDataset
    >>> dataset = WarehouseDataset(root='./data/warehouse', repeats=1)
    >>> sample = dataset[0]
    >>> image = sample['inputs']['x']
    >>> concepts = sample['concepts']['c']
    """

    default_task_names = TASK_NAMES

    def __init__(
        self,
        root: Optional[str] = None,
        d_range: Tuple[int, int] = (4, 10),
        h_range: Tuple[int, int] = (2, 5),
        repeats: int = 4,
        cell_size: int = 4,
        seed: int = 42,
        concept_subset: Optional[List[str]] = None,
    ):
        for bounds, minimum in ((d_range, 3), (h_range, 2)):
            if (len(bounds) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in bounds)
                    or not minimum <= bounds[0] <= bounds[1]):
                raise ValueError(f"Expected an inclusive integer range starting at {minimum} or above.")
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
            raise ValueError("repeats must be a positive integer.")
        if isinstance(cell_size, bool) or not isinstance(cell_size, int) or cell_size < 4:
            raise ValueError("cell_size must be an integer of at least 4.")
        self.root = os.fspath(root) if root is not None else os.path.join(os.getcwd(), "data", "warehouse")
        self.d_range = tuple(d_range)
        self.h_range = tuple(h_range)
        self.repeats = repeats
        self.seed = seed
        self.grid_shape = (h_range[1] + 4, d_range[1] + 4)
        self.cell_size = cell_size

        input_data, concepts, annotations, graph = self.load()
        super().__init__(
            input_data=input_data,
            concepts=concepts,
            annotations=annotations,
            graph=graph,
            concept_names_subset=concept_subset,
            name="WarehouseDataset",
        )

    @property
    def raw_filenames(self) -> List[str]:
        """No raw files are needed for procedural generation."""
        return []

    @property
    def processed_filenames(self) -> List[str]:
        """Cache each generation configuration independently."""
        tag = (f"d_{self.d_range[0]}_{self.d_range[1]}"
               f"_h_{self.h_range[0]}_{self.h_range[1]}"
               f"_repeats_{self.repeats}_cell_{self.cell_size}_seed_{self.seed}")
        return [f"{name}_{tag}.pt" for name in
                ("inputs", "concepts", "annotations", "layouts", "group_ids")]

    def download(self) -> None:
        """No download is needed for this generated dataset."""
        pass

    def build(self) -> None:
        """Generate images, labels and scene metadata, then save them to disk."""
        rng = np.random.default_rng(self.seed)
        records, images, labels, groups = [], [], [], []
        geometries = product(range(self.d_range[0], self.d_range[1] + 1),
                             range(self.h_range[0], self.h_range[1] + 1))
        for group, (d, h) in enumerate(geometries):
            for _ in range(self.repeats):
                left = int(rng.integers(1, self.grid_shape[1] - d - 1))
                top = int(rng.integers(1, self.grid_shape[0] - h - 1))
                for door_open, box_present in product((0, 1), repeat=2):
                    scene = warehouse_map(d, h, door_open, box_present, left=left,
                                          top=top, shape=self.grid_shape)
                    images.append(render_warehouse(scene, self.cell_size))
                    labels.append([d, h, door_open, box_present, scene["steps"]])
                    records.append([d, h, door_open, box_present, left, top])
                    groups.append(group)
        annotations = Annotations(labels=[*CONCEPT_NAMES, *TASK_NAMES], cardinalities=[1] * 5,
                                  types=["continuous", "continuous", "binary", "binary", "continuous"])
        os.makedirs(self.root_dir, exist_ok=True)
        torch.save(torch.stack(images), self.processed_paths[0])
        torch.save(torch.tensor(labels, dtype=torch.float32), self.processed_paths[1])
        torch.save(annotations, self.processed_paths[2])
        torch.save(torch.tensor(records, dtype=torch.long), self.processed_paths[3])
        torch.save(torch.tensor(groups, dtype=torch.long), self.processed_paths[4])

    def load_raw(self):
        """Load generated data and restore the matching scene metadata."""
        self.maybe_build()
        input_data = torch.load(self.processed_paths[0], weights_only=True)
        concepts = torch.load(self.processed_paths[1], weights_only=True)
        annotations = torch.load(self.processed_paths[2], weights_only=False)
        self.layouts = torch.load(self.processed_paths[3], weights_only=True)
        self.group_ids = torch.load(self.processed_paths[4], weights_only=True)
        return input_data, concepts, annotations, None

    def scene(self, index):
        """Reconstruct the scene metadata for a dataset row."""
        d, h, door_open, box_present, left, top = self.layouts[index].tolist()
        return warehouse_map(d, h, door_open, box_present, left=left, top=top, shape=self.grid_shape)

    def index_for(self, d, h, door_open, box_present):
        """Return the first row with the requested geometry and passage state."""
        requested = torch.tensor([d, h, int(door_open), int(box_present)])
        matches = (self.layouts[:, :4] == requested).all(-1).nonzero().flatten()
        if len(matches) == 0:
            raise KeyError(f"No map matching {requested.tolist()}.")
        return int(matches[0])

    def plot(self, index, *, route=None, ax=None, dimensions=True):
        """Draw a row as a vector map, optionally showing a requested route."""
        return plot_warehouse(self.scene(index), route=route, ax=ax, dimensions=dimensions)

    def _subset_rows(self, indices):
        """Keep scene metadata aligned with the base dataset's selected rows."""
        indices = indices.tolist() if hasattr(indices, "tolist") else list(indices)
        super()._subset_rows(indices)
        self.layouts = self.layouts[indices]
        self.group_ids = self.group_ids[indices]
