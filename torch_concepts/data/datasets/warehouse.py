"""Small warehouse images with a robot, door and X destination."""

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
RENDER_VERSION = 4


def warehouse_map(d, h, door_open, box_present, *, left=1, top=1, shape=None):
    """Return the layout and traversability of a warehouse scene.

    The scene includes two candidate routes (direct and detour), a door, and a box.
    The traversability mask indicates which cells are walkable.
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


def render_warehouse(scene, cell_size=8):
    """Render the complete pixel-art scene as an RGB tensor."""
    floor = np.empty((*scene["walkable"].shape, 3), dtype=np.float32)
    floor[:] = COLORS["wall"]
    for x, y in scene["direct"] + scene["detour"]:
        floor[y, x] = COLORS["floor"]
    image = floor.repeat(cell_size, axis=0).repeat(cell_size, axis=1)

    def tile(position):
        x, y = position
        return image[y * cell_size:(y + 1) * cell_size,
                     x * cell_size:(x + 1) * cell_size]

    def paint(tile_image, x, y, color, width=None):
        px = int(round(x * (cell_size - 1)))
        py = int(round(y * (cell_size - 1)))
        width = max(1, cell_size // 8) if width is None else width
        radius = width // 2
        tile_image[max(0, py - radius):min(cell_size, py + radius + 1),
                   max(0, px - radius):min(cell_size, px + radius + 1)] = color

    def line(tile_image, start, end, color, width=None):
        distance = max(abs(start[0] - end[0]), abs(start[1] - end[1]))
        count = max(2, int(distance * cell_size * 2))
        for amount in np.linspace(0, 1, count):
            x = start[0] + amount * (end[0] - start[0])
            y = start[1] + amount * (end[1] - start[1])
            paint(tile_image, x, y, color, width)

    def rect(tile_image, bounds, color):
        x0, y0, x1, y1 = bounds
        left = max(0, min(cell_size - 1, int(round(x0 * cell_size))))
        top = max(0, min(cell_size - 1, int(round(y0 * cell_size))))
        right = max(left + 1, min(cell_size, int(round(x1 * cell_size))))
        bottom = max(top + 1, min(cell_size, int(round(y1 * cell_size))))
        tile_image[top:bottom, left:right] = color

    door = tile(scene["door"])
    dark = (0.10, 0.13, 0.16)
    wood = (0.55, 0.36, 0.22)
    brass = (0.96, 0.80, 0.43)
    arc_color = (0.34, 0.39, 0.39)
    rect(door, (.09, .08, .20, .90), dark)  # jamb at the square's upper edge
    rect(door, (.09, .88, .46, .98), dark)  # short threshold
    hinge = (.19, .14)
    paint(door, *hinge, dark, width=max(2, cell_size // 5))
    if scene["door_open"]:
        # Outlined leaf opened to the right, toward the X; the arc shows its swing.
        line(door, hinge, (.88, hinge[1]), dark, width=max(3, cell_size // 3))
        line(door, hinge, (.88, hinge[1]), wood, width=max(1, cell_size // 8))
        paint(door, .77, hinge[1], brass, width=max(1, cell_size // 8))
        radius = .65
        angles = np.linspace(0, np.pi / 2, max(4, cell_size))
        arc = [(hinge[0] + radius * np.cos(theta),
                hinge[1] + radius * np.sin(theta)) for theta in angles]
        for start, end in zip(arc[:-1], arc[1:]):
            line(door, start, end, arc_color)
    else:
        # The same leaf is closed across the passage, with its handle visible.
        line(door, hinge, (hinge[0], .88), dark, width=max(3, cell_size // 3))
        line(door, hinge, (hinge[0], .88), wood, width=max(1, cell_size // 8))
        paint(door, .34, .70, brass, width=max(1, cell_size // 8))
    if scene["box_present"]:
        box = tile(scene["box"])
        rect(box, (.17, .17, .83, .83), COLORS["box"])
        line(box, (.22, .22), (.78, .78), (0.90, 0.75, 0.58))
        line(box, (.22, .78), (.78, .22), (0.90, 0.75, 0.58))
    robot = tile(scene["direct"][0])
    robot_dark = (0.06, 0.19, 0.33)
    rect(robot, (.19, .28, .81, .79), robot_dark)
    rect(robot, (.28, .38, .72, .70), COLORS["robot"])
    line(robot, (.50, .28), (.50, .09), robot_dark)
    paint(robot, .50, .08, brass)
    paint(robot, .39, .47, (1., 1., 1.))
    paint(robot, .61, .47, (1., 1., 1.))
    rect(robot, (.29, .78, .43, .92), robot_dark)
    rect(robot, (.57, .78, .71, .92), robot_dark)

    destination = tile(scene["direct"][-1])
    line(destination, (.16, .16), (.84, .84), dark, width=max(1, cell_size // 7))
    line(destination, (.84, .16), (.16, .84), dark, width=max(1, cell_size // 7))
    return torch.from_numpy(image).permute(2, 0, 1).contiguous()


def plot_warehouse(scene, *, route=None, ax=None, dimensions=True, image=None, crop=False):
    """Show the rendered scene with an optional route and dimensions.

    An infeasible direct route is still drawn and marked with a cross. ``image``
    can supply a cached or transformed image; otherwise the scene is rendered.
    """
    import matplotlib.pyplot as plt

    if route not in (None, "direct", "detour"):
        raise ValueError("route must be None, 'direct' or 'detour'.")
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    rows, columns = scene["walkable"].shape
    image = render_warehouse(scene) if image is None else image
    pixels = image.detach().cpu().permute(1, 2, 0).numpy()
    ax.imshow(pixels, extent=(0, columns, rows, 0), origin="upper",
              interpolation="nearest", aspect="equal")

    if route is not None:
        points = np.asarray(scene[route], dtype=float) + .5
        points[0] += .5 * (points[1] - points[0])
        ax.plot(points[:, 0], points[:, 1], color=COLORS[route], linewidth=2.5,
                solid_capstyle="round", solid_joinstyle="round", zorder=3)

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
    if crop:
        points = np.asarray(scene["direct"] + scene["detour"])
        left, top = np.maximum(points.min(0) - 1, (0, 0))
        right, bottom = np.minimum(points.max(0) + 2, (columns, rows))
    else:
        left, top, right, bottom = -.25, -.2, columns + .15, rows + .1
    ax.set(xlim=(left, right), ylim=(bottom, top), aspect="equal")
    ax.axis("off")
    return ax


class WarehouseDataset(ConceptDataset):
    """Dataset of synthetic warehouse scenes with two candidate routes.

    Scenes contain a robot, a destination marked with an X, a door, and an optional crate.
    The shortest path depends on the door and crate states, with distance ``d`` when the door is open and the crate is absent, otherwise ``d + 2*h``.
    Concepts include the horizontal distance ``d``, detour height ``h``, door state ``door_open``, and crate presence ``box_present``.
    The task is to predict the number of steps in the shortest path given the scene.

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
        Pixels per grid cell, at least 4. Default: 8.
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

    ``plot`` shows the same raster image as the dataset, with vector overlays
    for the requested route and dimensions. Matplotlib is imported only when
    plotting.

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
        cell_size: int = 8,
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
        tag = (f"render_{RENDER_VERSION}_d_{self.d_range[0]}_{self.d_range[1]}"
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
        """Show a row, optionally overlaying a requested route."""
        return plot_warehouse(self.scene(index), route=route, ax=ax, dimensions=dimensions,
                              image=self.input_data[index])

    def _subset_rows(self, indices):
        """Keep scene metadata aligned with the base dataset's selected rows."""
        indices = indices.tolist() if hasattr(indices, "tolist") else list(indices)
        super()._subset_rows(indices)
        self.layouts = self.layouts[indices]
        self.group_ids = self.group_ids[indices]
