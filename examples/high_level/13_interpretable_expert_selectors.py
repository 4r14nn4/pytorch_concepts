"""
Interpretable expert selectors on warehouse images
=================================================
Experiment described in Section 6.3.2.

Specifically, it evaluates interpretable expert selectors on warehouse images.

Four variants of the Mixture of Concept Bottleneck Experts (M-CBE) (https://arxiv.org/pdf/2602.02886.pdf) are considered: 
Original, CBM, Logic, and CEM. Each variant uses a different selector architecture to route inputs to the appropriate experts:

- **Original** uses a latent gate to select experts based on input embeddings.
- **CBM** uses a CBM-based selector to route inputs based on concept values.
- **Logic** uses a rule-based gate to route inputs based on concept values.
- **CEM** uses a CEM-based selector to route inputs based on concept embeddings.

Training is teacher-forced, meaning that the ground-truth concept values are provided to the selector during training.

To isolate the effect of the selector, the experts themselves are kept fixed, as in Prior-M-CBE. Moreover, the selector's input is restricted to a subset of concepts, as specified by `SELECTOR_CONCEPTS`.

We then assess the selector's performance on blurred inputs when interventions are applied to the specified concepts (`SELECTOR_CONCEPTS`).

An illustrative example of the intervention setup on a single blurred input is also provided.
"""

# %%
# Configuration: change these values before running the example.
EXPERT_CONCEPTS = ["d", "h"]           # Keep routing concepts out of learned experts.
SELECTOR_CONCEPTS = ["door_open", "box_present"]  # Same choices.
INTERVENTION_CONCEPTS = ["door_open", "box_present"]
EXPERT_MODE = "fixed"                    # "fixed": freeze the true equations.
RESIDUAL_L2_WEIGHT = 0.01  # PCBM L2 penalty on residual classifier weights.
SEEDS = [0, 1, 2, 3, 4]
DATA_SEED = 42
SPLIT_SEED = 42
TRAIN_STEPS = 3000
TRAIN_LR = 1e-3
EARLY_STOPPING_PATIENCE = 12
BATCH_SIZE = 128
BLUR_SIGMAS = [0.5, 0.75, 1.0]             # Pixels; one grid cell is 8 pixels.
INTERVENTION_PROBABILITIES = [i / 10 for i in range(11)]
OUTPUT_DIR = "artifacts/warehouse_selectors/adam_1e-3_3000_full"

# %%
import argparse
import json
import logging
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
import sympy
import torch
from torch import nn
from torchvision.transforms.functional import gaussian_blur

from torch_concepts import seed_everything
from torch_concepts.data import WarehouseDataModule
from torch_concepts.data.datasets.warehouse import CONCEPT_NAMES, plot_warehouse
from torch_concepts.data.splitters import FixedIndicesSplitter
from torch_concepts.env import DATA_ROOT
from torch_concepts.nn import (
    MLP, CompositeLoss, WeightedConceptLoss,
    SymbolicMixtureOfConceptBottleneckExperts,
    SymbolicMixtureOfConceptBottleneckExpertsCBM,
    SymbolicMixtureOfConceptBottleneckExpertsCEM,
    SymbolicMixtureOfConceptBottleneckExpertsResidualCBM,
    SymbolicMixtureOfConceptBottleneckExpertsLogic,
)

VARIANTS = {
    "Sym": SymbolicMixtureOfConceptBottleneckExperts,
    "Sym-CBM": SymbolicMixtureOfConceptBottleneckExpertsCBM,
    "Sym-CEM": SymbolicMixtureOfConceptBottleneckExpertsCEM,
    "Sym-CBM-Residual": SymbolicMixtureOfConceptBottleneckExpertsResidualCBM,
    "Sym-CBM-Logic": SymbolicMixtureOfConceptBottleneckExpertsLogic,
}
# Keep the original latent gate unchanged. CBM/CEM use linear concept heads;
# residual adds its own MLP from embeddings, while Logic uses its rule gate.
SELECTOR_HIDDEN_LAYERS = {
    "Sym": 1,
    "Sym-CBM": 0,
    "Sym-CEM": 0,
    "Sym-CBM-Residual": 0,
    "Sym-CBM-Logic": 0,
}
DISPLAY_NAMES = {
    "Sym": "M-CBE (original)",
    "Sym-CBM": "M-CBE (CBM)",
    "Sym-CEM": "M-CBE (CEM)",
    "Sym-CBM-Residual": "M-CBE (CBM residual)",
    "Sym-CBM-Logic": "M-CBE (CBM Logic)",
}
VARIANT_COLORS = dict(zip(VARIANTS, ["#4278df", "#e69539", "#4b9b70", "#9670bd", "#cf6572"]))
TRUE_FORMULAS = [sympy.sympify("d"), sympy.sympify("d + 2*h")]
TRUE_CONDITION = "door_open AND NOT box_present"
BINARY_CONCEPTS = ("door_open", "box_present")


# %%
# Data and training helpers
# -------------------------
def selected_names(selection):
    """Resolve a list or 'all', without silently dropping continuous concepts."""
    if selection is None or isinstance(selection, str) and selection.lower() == "all":
        return list(CONCEPT_NAMES)
    if not isinstance(selection, (list, tuple)) or not selection:
        raise ValueError("Use a nonempty list of concept names, 'all', or None.")
    if len(set(selection)) != len(selection) or set(selection) - set(CONCEPT_NAMES):
        raise ValueError(f"Choose distinct names from {CONCEPT_NAMES}.")
    return list(selection)


def split_geometries(dataset, seed=SPLIT_SEED):
    """All states/offsets of a geometry stay in the same split."""
    rng = torch.Generator().manual_seed(seed)
    groups = torch.unique(dataset.group_ids)
    groups = groups[torch.randperm(len(groups), generator=rng)]
    return [torch.isin(dataset.group_ids, g).nonzero().flatten()
            for g in (groups[8:], groups[5:8], groups[:5])]


def blur_images(images, sigma):
    if sigma == 0:
        return images.clone()
    radius = int(np.ceil(3 * sigma))
    return gaussian_blur(images, 2 * radius + 1, sigma)


class WarehouseEncoder(nn.Sequential):
    source = "torch"
    out_features = 64

    def __init__(self, image_shape):
        _, height, width = image_shape
        super().__init__(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, stride=2, padding=1), nn.ReLU(), nn.Flatten(),
            MLP(16 * (height // 2) * (width // 2), 128, self.out_features),
        )


class ResidualL2Loss(nn.Module):
    """L2 penalty on residual classifier weights (PCBM, Appendix A).

    Yuksekgonul, Wang and Zou, ICLR 2023:
    https://arxiv.org/html/2205.15480
    """

    def forward(self, input, target, model):
        selector = model.pgm.factors["selector"].parametrization["logits"]
        return sum(layer.weight.square().sum() for layer in selector.residual_head.modules()
                   if isinstance(layer, nn.Linear))


def make_model(name, dataset, expert_concepts=EXPERT_CONCEPTS,
               selector_concepts=SELECTOR_CONCEPTS, steps=TRAIN_STEPS,
               expert_mode=EXPERT_MODE, backbone=None,
               selector_hidden_layers=None,
               residual_l2_weight=RESIDUAL_L2_WEIGHT,
               residual_weight=1.0):
    if expert_mode not in ("fixed", "learned"):
        raise ValueError("EXPERT_MODE must be 'fixed' or 'learned'.")
    if not np.isfinite(residual_l2_weight) or residual_l2_weight < 0:
        raise ValueError("residual_l2_weight must be finite and nonnegative.")
    if not np.isfinite(residual_weight) or residual_weight < 0:
        raise ValueError("residual_weight must be finite and nonnegative.")
    if selector_hidden_layers is None:
        selector_hidden_layers = SELECTOR_HIDDEN_LAYERS[name]
    experts, selectors = selected_names(expert_concepts), selected_names(selector_concepts)
    known_experts = None
    if expert_mode == "fixed":
        required = {str(s) for formula in TRUE_FORMULAS for s in formula.free_symbols}
        if required - set(experts):
            raise ValueError(f"Fixed equations require expert concepts {sorted(required)}.")
        known_experts = {"tasks": [[formula] for formula in TRUE_FORMULAS]}
    if issubclass(VARIANTS[name], SymbolicMixtureOfConceptBottleneckExpertsLogic) and any(
            dataset.annotations.concept(n).type != "binary" for n in selectors):
        raise ValueError("The logical selector requires binary selector concepts; 'all' also includes continuous d,h.")
    loss = WeightedConceptLoss(
        concept_weight=2., task_weight=1., task_names=["steps"],
        binary=nn.BCEWithLogitsLoss(), binary_weights=[5.],
        continuous=nn.MSELoss(),
    )
    is_residual = issubclass(VARIANTS[name], SymbolicMixtureOfConceptBottleneckExpertsResidualCBM)
    if is_residual and residual_l2_weight > 0:
        # The former concept-residual correlation penalty is intentionally disabled.
        loss = CompositeLoss([loss, ResidualL2Loss()],
                             weights=[1., residual_l2_weight],
                             names=["supervised", "residual_l2"])
    model_kwargs = {}
    if issubclass(VARIANTS[name], SymbolicMixtureOfConceptBottleneckExpertsResidualCBM):
        model_kwargs["residual_weight"] = residual_weight
    return VARIANTS[name](
        input_size=dataset.input_data.shape[1:] if backbone is not None else WarehouseEncoder.out_features,
        backbone=backbone, annotations=dataset.annotations, task_names=["steps"],
        expert_concept_names=experts, selector_concept_names=selectors,
        n_experts=2, expert_hidden_layers=0, selector_entropy_weight=0.1,
        selector_hidden_layers=selector_hidden_layers,
        known_experts=known_experts, finetune_known_experts=False,
        train_inference_kwargs=dict(
            p_int=1., initial_temperature=2., final_temperature=.1,
            annealing="exponential", annealing_rate=np.log(20) / steps,
        ),
        lightning=True,
        loss=loss,
        optim_class=torch.optim.Adam, optim_kwargs={"lr": TRAIN_LR},
        **model_kwargs,
    )


@torch.no_grad()
def encode(encoder, images):
    return torch.cat([encoder(batch) for batch in images.split(BATCH_SIZE)])


@torch.no_grad()
def symbolic_experts(model):
    """Read fixed formulas, or export the actual learned affine coefficients."""
    if model.is_symbolic:
        return [expert.sympy() for expert in next(iter(model.experts().values())).experts]
    symbols = list(map(sympy.Symbol, model.expert_input_names))
    expressions = {}
    for task, mixture in model.experts().items():
        expressions[task] = [[sum(sympy.Float(float(w)) * s for w, s in zip(row, symbols))
                              + sympy.Float(float(b))]
                             for expert in mixture.experts
                             for row, b in zip(expert.weight, expert.bias)]
    model.set_symbolic_experts(expressions)
    return next(iter(expressions.values()))


@torch.no_grad()
def match_routes(model, dataset):
    """Post-hoc labels for expert indices; never changes a prediction."""
    values = dataset.concepts
    inputs = values[model.expert_input_names].tensor
    outputs = torch.stack([e(inputs).flatten() for e in next(iter(model.experts().values())).experts], 1)
    d, h = values["d"].tensor.flatten(), values["h"].tensor.flatten()
    truth = torch.stack([d, d + 2 * h], 1)
    errors = (outputs[:, :, None] - truth[:, None, :]).square().mean(0)
    direct = 0 if errors[0, 0] + errors[1, 1] <= errors[1, 0] + errors[0, 1] else 1
    return {direct: "direct", 1 - direct: "detour"}


# %%
# Intervention metrics
# --------------------
def intervention_metrics(before, after, truth, true_expert):
    """Task errors and all four before/after expert-correctness counts."""
    y = truth["steps"].tensor.flatten()
    prediction = after.value["steps"].tensor.flatten()
    before_correct = before.logits["selector"].tensor.argmax(-1) == true_expert
    after_correct = after.logits["selector"].tensor.argmax(-1) == true_expert
    return dict(
        mae=float((prediction - y).abs().mean()),
        mse=float((prediction - y).square().mean()),
        expert_accuracy=float(after_correct.float().mean()),
        wrong_to_wrong=int((~before_correct & ~after_correct).sum()),
        wrong_to_correct=int((~before_correct & after_correct).sum()),
        correct_to_wrong=int((before_correct & ~after_correct).sum()),
        correct_to_correct=int((before_correct & after_correct).sum()),
    )


# %%
# Tables and figures
# ------------------
def save_figure(fig, folder, name, *, tight=True):
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight" if tight else None)
    plt.close(fig)


def table(frame, columns, folder, name, title):
    rows = []
    for model in VARIANTS:
        group = frame[frame["model_id"] == model]
        row = {"Model": DISPLAY_NAMES[model]}
        for column, label in columns.items():
            values = pd.to_numeric(group[column], errors="coerce").dropna()
            is_rate = "accuracy" in column
            if is_rate:
                values = 100 * values
            row[label] = (f"{values.mean():.3f} ± {values.std(ddof=1):.3f}"
                          if len(values) > 1 else f"{values.iloc[0]:.3f}" if len(values) else "N/A")
            if is_rate and len(values):
                row[label] += "%"
        row["Seeds"] = len(group)
        rows.append(row)
    result = pd.DataFrame(rows).set_index("Model")
    fig, ax = plt.subplots(figsize=(max(11, 2 * len(result.columns)), 3.1))
    ax.axis("off")
    chart = ax.table(cellText=result.values, rowLabels=result.index, colLabels=result.columns, loc="center")
    chart.auto_set_font_size(False)
    chart.set_fontsize(9)
    chart.scale(1, 1.8)
    ax.set_title(title + "\nMean ± sample SD across seeds; N/A = undefined or incompatible.", pad=20)
    save_figure(fig, folder, name)
    print(f"\n{title}\n{result.to_string()}", flush=True)


def plot_interventions(frame, folder):
    """Plot metric means and expert-correction counts."""
    sigmas = sorted(frame["sigma"].unique())
    curve_variants = [name for name in VARIANTS if name != "Sym-CBM-Residual"]
    metrics = [("mse", "Task MSE", 1), ("expert_accuracy", "Expert accuracy (%)", 100)]
    fig, axes = plt.subplots(2, len(sigmas), figsize=(4 * len(sigmas), 6),
                             squeeze=False, sharex=True, sharey="row")
    for col, sigma in enumerate(sigmas):
        for row, (metric, label, scale) in enumerate(metrics):
            ax = axes[row, col]
            for name in curve_variants:
                data = frame[(frame["model_id"] == name) & (frame["sigma"] == sigma)]
                if data.empty:
                    continue
                stats = data.groupby("p_int")[metric].agg(["mean", "sem"])
                mean, ci = stats["mean"] * scale, stats["sem"].fillna(0) * 1.96 * scale
                ax.plot(stats.index, mean, marker="o", color=VARIANT_COLORS[name],
                        label=DISPLAY_NAMES[name])
                ax.fill_between(stats.index, mean - ci, mean + ci,
                                color=VARIANT_COLORS[name], alpha=.15)
            ax.set(xlabel="Intervention probability", ylabel=label, xlim=(0, 1))
            if row == 0:
                ax.set_title(f"Blur σ = {sigma:g} px")
            ax.grid(alpha=.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               bbox_to_anchor=(.5, .01), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, .09, 1, 1))
    save_figure(fig, folder, "warehouse-interventions")

    counts = ["wrong_to_wrong", "wrong_to_correct", "correct_to_wrong", "correct_to_correct"]
    full = frame[frame["p_int"] == 1]
    fig, axes = plt.subplots(len(sigmas), len(VARIANTS),
                             figsize=(3 * len(VARIANTS), 2.7 * len(sigmas)), squeeze=False)
    for row, sigma in enumerate(sigmas):
        for col, name in enumerate(VARIANTS):
            ax = axes[row, col]
            data = full[(full["model_id"] == name) & (full["sigma"] == sigma)]
            if data.empty:
                ax.axis("off")
                continue
            matrix = data[counts].sum().to_numpy().reshape(2, 2)
            ax.imshow(matrix, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(matrix[i, j]), ha="center", va="center")
            ax.set(xticks=[0, 1], xticklabels=["Wrong", "Correct"],
                   yticks=[0, 1], yticklabels=["Wrong", "Correct"],
                   title=f"{DISPLAY_NAMES[name]} · σ={sigma:g}")
            ax.set_xlabel("After")
            ax.set_ylabel("Before")
    fig.tight_layout()
    save_figure(fig, folder, "05_expert_confusion_matrices")


def example_panel(model, before, after, position, correct_expert, routes, truth, task_truth):
    formulas = symbolic_experts(model)
    formulas = [value[0] if isinstance(value, (list, tuple)) and len(value) == 1 else value
                for value in formulas]
    explanations = model.selector_rules() if isinstance(
        model, SymbolicMixtureOfConceptBottleneckExpertsLogic
    ) else None
    panel = {}
    for state, output in (("before", before), ("after", after)):
        expert = int(output.logits["selector"].tensor[position].argmax())
        steps = float(output.value["steps"].tensor[position].item())
        true_steps = float(task_truth.tensor[position].item())
        panel[state] = dict(
            expert=expert,
            route=routes[expert],
            selected_function=str(formulas[expert]),
            correct_expert=correct_expert,
            correct_route=routes[correct_expert],
            correct_function=str(formulas[correct_expert]),
            steps=steps,
            true_steps=true_steps,
            squared_error=(steps - true_steps) ** 2,
            concepts={name: display_concept_value(
                name, output.samples[name].tensor[position].item()
            ) for name in truth},
            true_concepts={name: display_concept_value(
                name, truth[name].tensor[position].item()
            ) for name in truth},
            explanation=(str(explanations[expert]) if explanations is not None
                         else "latent image features"),
        )
    return panel


def display_concept_value(name, value):
    """Keep binary concepts as integer decisions in the intervention figure."""
    value = float(value)
    return int(value >= .5) if name in BINARY_CONCEPTS else value


def plot_blur_example(dataset, images, example, folder):
    """Show the clean reference and both models before/after one concept repair."""
    if example is None:
        print("No single-concept route repair found; figure 06 was not created.", flush=True)
        return
    fig = plt.figure(figsize=(22, 9))
    grid = fig.add_gridspec(
        3, 5, height_ratios=[.7, 1., 1.],
        width_ratios=[1., 1.25, .1, 1., 1.25], hspace=.07, wspace=.06,
    )
    scene = dataset.scene(example["index"])
    clean = images[example["index"]]
    ax = fig.add_subplot(grid[0, :])
    plot_warehouse(scene, route=example["clean_route"], ax=ax, image=clean,
                   dimensions=False, crop=True)
    intervention_name = "door" if example["concept"] == "door_open" else "box"
    ax.set_title(
        f"Clean reference · correct route: {example['clean_route']} · "
        f"intervention: {intervention_name}="
        f"{int(example['true_concepts'][example['concept']])}",
        fontsize=14, pad=8,
    )
    blurred = example["blurred_image"]
    panels = []
    letters = iter("abcd")
    for row, name in ((1, "Sym"), (2, "Sym-CBM-Logic")):
        for panel_index, state in enumerate(("before", "after")):
            panel = example["panels"][name][state]
            image_col = 0 if panel_index == 0 else 3
            image_ax = fig.add_subplot(grid[row, image_col])
            plot_warehouse(scene, route=example["routes"][name][panel["expert"]],
                           ax=image_ax, image=blurred, dimensions=False, crop=True)
            image_ax.set_title(f"({next(letters)}) {name} · {state.upper()}",
                               fontsize=13, pad=6)
            text_ax = fig.add_subplot(grid[row, image_col + 1])
            text_ax.axis("off")
            panels.append((image_ax, text_ax, panel, name, state))
    fig.subplots_adjust(left=.025, right=.975, top=.97, bottom=.03)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    value_fontsize = 12
    value_font = FontProperties(family=plt.rcParams["font.family"], size=value_fontsize)
    value_x = .28
    for image_ax, text_ax, panel, name, state in panels:
        image_bounds = image_ax.images[-1].get_window_extent(renderer)
        visible_top = min(image_bounds.y1, image_ax.bbox.y1)
        text_bounds = text_ax.get_window_extent(renderer)
        y = (visible_top - text_bounds.y0) / text_bounds.height
        routing = "correct" if panel["expert"] == panel["correct_expert"] else "incorrect"
        function = panel["selected_function"].replace("2.0", "2")
        reference = panel["correct_function"].replace("2.0", "2")
        concept_names = (("d", "d"), ("h", "h"),
                         ("door_open", "door"), ("box_present", "box"))
        rows = (
            ("SELECTION", f"E{panel['expert']} · {panel['route'].upper()} ({routing}) · {function}"),
            ("REFERENCE", f"E{panel['correct_expert']} · {panel['correct_route'].upper()} · {reference}"),
            ("TASK", f"{panel['steps']:.2f} steps · target {panel['true_steps']:.0f} · squared error {panel['squared_error']:.3f}"),
            ("CONT. P/T", " · ".join(
                f"{short}={panel['concepts'][name]:.2f}/{panel['true_concepts'][name]:.2f}"
                for name, short in concept_names if name not in BINARY_CONCEPTS
            )),
            ("BINARY", None),
            ("EXPLANATION", panel["explanation"]),
        )
        text_ax.plot([.02, .98], [y, y], color="#d5d9dd", lw=.65,
                     transform=text_ax.transAxes, clip_on=True)
        row_height = .42
        for label, value in rows:
            center = y - row_height / 2 / text_bounds.height * fig.dpi
            text_ax.text(.02, center, label, va="center", ha="left",
                         fontsize=10.5, fontweight="bold", color="#626e7a",
                         transform=text_ax.transAxes, clip_on=True)
            if label == "BINARY":
                binary_values = (
                    (f"door={panel['concepts']['door_open']}",
                     "#16803c" if state == "after" and example["concept"] == "door_open" else "#202124"),
                    (" · ", "#202124"),
                    (f"box={panel['concepts']['box_present']}", "#202124"),
                )
                x = value_x
                for part, color in binary_values:
                    text_ax.text(
                        x, center, part, va="center", ha="left",
                        fontsize=value_fontsize, color=color,
                        transform=text_ax.transAxes, clip_on=True,
                    )
                    width, _, _ = renderer.get_text_width_height_descent(
                        part, value_font, ismath=False,
                    )
                    x += width / text_bounds.width
            else:
                wrapped = textwrap.fill(value, width=48, break_long_words=True,
                                        break_on_hyphens=False)
                text_ax.text(
                    value_x, center, wrapped, va="center", ha="left",
                    fontsize=value_fontsize, linespacing=1.0, color="#202124",
                    transform=text_ax.transAxes, clip_on=True,
                )
            y -= row_height / text_bounds.height * fig.dpi
            text_ax.plot([.02, .98], [y, y], color="#d5d9dd", lw=.65,
                         transform=text_ax.transAxes, clip_on=True)
    save_figure(fig, folder, "06_blur_intervention")


# %%
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(OUTPUT_DIR))
    parser.add_argument("--expert-mode", choices=("fixed", "learned"), default=EXPERT_MODE)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--steps", type=int, default=TRAIN_STEPS)
    parser.add_argument("--residual-weight", type=float, default=1.0,
                        help="Multiplier on residual selector logits (default: 1.0).")
    parser.add_argument("--residual-l2-weight", type=float, default=RESIDUAL_L2_WEIGHT,
                        help="L2 coefficient for residual classifier weights.")
    parser.add_argument("--train-only", action="store_true",
                        help="Train all models and select validation checkpoints without generating test figures.")
    args = parser.parse_args(argv)
    if args.steps < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Steps must be positive and seeds distinct.")
    if not np.isfinite(args.residual_weight) or args.residual_weight < 0:
        parser.error("--residual-weight must be finite and nonnegative.")
    if not np.isfinite(args.residual_l2_weight) or args.residual_l2_weight < 0:
        parser.error("--residual-l2-weight must be finite and nonnegative.")
    model_names = list(VARIANTS)
    probabilities = sorted(set(INTERVENTION_PROBABILITIES))
    if not {0, 1}.issubset(probabilities) or any(not 0 <= p <= 1 for p in probabilities):
        parser.error("Intervention probabilities must be in [0, 1] and include 0 and 1.")
    args.output_dir = args.output_dir / args.expert_mode
    torch.set_num_threads(1)
    logging.getLogger("pytorch_lightning").setLevel(logging.WARNING)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Data: the same geometry-disjoint split for every architecture and seed.
    seed_everything(DATA_SEED)
    dm = WarehouseDataModule(root=str(DATA_ROOT / "warehouse"), batch_size=BATCH_SIZE,
                             workers=0, generation_seed=DATA_SEED)
    dataset = dm.dataset
    images = dataset.input_data.clone()
    splits = split_geometries(dataset, SPLIT_SEED)
    dm.splitter = FixedIndicesSplitter(*[idx.tolist() for idx in splits])
    dm.setup()
    experts = selected_names(EXPERT_CONCEPTS)
    selectors = selected_names(SELECTOR_CONCEPTS)
    intervention_names = selected_names(INTERVENTION_CONCEPTS)
    logic_model = VARIANTS["Sym-CBM-Logic"]
    if issubclass(logic_model, SymbolicMixtureOfConceptBottleneckExpertsLogic) and any(
            dataset.annotations.concept(n).type != "binary" for n in selectors):
        parser.error("The configured selector concepts must be binary for every model.")
    protocol = dict(
        expert_mode=args.expert_mode,
        expert_concepts=experts,
        selector_concepts=selectors,
        models=model_names,
        seeds=args.seeds,
        steps=args.steps,
        batch_size=BATCH_SIZE,
        learning_rate=TRAIN_LR,
        optimizer="Adam",
        selector_temperature={"initial": 2.0, "final": 0.1, "schedule": "exponential"},
        dataset="warehouse",
        data_seed=DATA_SEED,
        split_seed=SPLIT_SEED,
        validation_every_steps=50,
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
        checkpoint_selection="lowest validation loss",
        residual_weight=args.residual_weight,
        residual_l2_weight=args.residual_l2_weight,
        blur=BLUR_SIGMAS,
        interventions=intervention_names,
        intervention_probabilities=probabilities,
    )
    path = args.output_dir / "protocol.json"
    if path.exists():
        previous = json.loads(path.read_text())
        changed = [key for key, value in protocol.items() if previous.get(key) != value]
        if changed:
            parser.error(f"Different configuration in {path} ({', '.join(changed)}); "
                         "choose another --output-dir.")
    path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"Expert mode: {args.expert_mode}; expert concepts: {experts}; selector concepts: {selectors}; interventions: {intervention_names}", flush=True)
    print(f"Split rows: {[len(i) for i in splits]}; seeds: {args.seeds}", flush=True)
    task_rows, intervention_rows = [], []
    figure_example = None
    test = splits[2]
    target = dataset.concepts[test]
    true_mechanism = (~(target["door_open"].tensor.bool() & ~target["box_present"].tensor.bool())).long().flatten()
    test_images = {sigma: blur_images(images[test], sigma) for sigma in [0, *BLUR_SIGMAS]}

    # Train the models, then evaluate them on the same images and masks.
    for seed in args.seeds:
        folder = args.output_dir / f"seed_{seed}"
        folder.mkdir(exist_ok=True)
        # One Bernoulli draw per sample and probability, shared by every model.
        generator = torch.Generator().manual_seed(seed)
        masks = {sigma: {p: torch.rand(len(test), 1, generator=generator) < p for p in probabilities}
                 for sigma in BLUR_SIGMAS}
        models = {}
        for name in model_names:
            seed_everything(seed)
            # Only Sym trains a CNN. Every other model receives its frozen
            # embeddings, so it cannot change the shared image representation.
            dataset.input_data = images if name == "Sym" else features
            dataset.embs_precomputed = name != "Sym"
            dm.setup()
            backbone = WarehouseEncoder(images.shape[1:]) if name == "Sym" else None
            model = make_model(name, dataset, experts, selectors, steps=args.steps,
                               expert_mode=args.expert_mode, backbone=backbone,
                               selector_hidden_layers=SELECTOR_HIDDEN_LAYERS[name],
                               residual_l2_weight=args.residual_l2_weight,
                               residual_weight=args.residual_weight)
            checkpoint = folder / f"{name}.pt"
            checkpoint_callback = ModelCheckpoint(
                dirpath=str(folder / f"{name}_best_checkpoints"),
                monitor="val_loss", mode="min", save_top_k=1,
            )
            early_stopping = EarlyStopping(
                monitor="val_loss", mode="min", patience=EARLY_STOPPING_PATIENCE,
            )
            trainer = Trainer(
                devices=1, max_epochs=-1, max_steps=args.steps,
                logger=False, callbacks=[checkpoint_callback, early_stopping],
                enable_progress_bar=False,
                enable_model_summary=False, num_sanity_val_steps=0,
                val_check_interval=50, check_val_every_n_epoch=None,
            )
            trainer.fit(model, datamodule=dm)
            if not checkpoint_callback.best_model_path:
                raise RuntimeError(f"No validation checkpoint was saved for {name}, seed {seed}.")
            best_checkpoint = torch.load(
                checkpoint_callback.best_model_path, map_location="cpu", weights_only=False
            )
            model.load_state_dict(best_checkpoint["state_dict"])
            torch.save(model.state_dict(), checkpoint)
            model.eval()
            if name == "Sym":
                model.backbone.requires_grad_(False)
                dm.precompute_embeddings(model.backbone, cache=False)
                features = dataset.input_data
                test_features = {sigma: encode(model.backbone, pixels) for sigma, pixels in test_images.items()}
            models[name] = model

        if args.train_only:
            continue

        for name, model in models.items():
            inputs = test_images if name == "Sym" else test_features
            symbolic_experts(model)
            if args.expert_mode == "fixed":
                routes = {0: "direct", 1: "detour"}
                true_expert = true_mechanism
            else:
                routes = match_routes(model, dataset)
                direct = next(i for i, r in routes.items() if r == "direct")
                true_expert = torch.where(true_mechanism == 0, direct, 1 - direct)
            # Clean-image task error and expert accuracy.
            query = model.concept_names + ["selector"]
            predictions = model(query, input=inputs[0])
            prediction = predictions.value["steps"].tensor.flatten()
            selected_expert = predictions.logits["selector"].tensor.argmax(-1)
            y = target["steps"].tensor.flatten()

            task_rows.append(dict(
                seed=seed, model=DISPLAY_NAMES[name], model_id=name,
                mae=float((prediction - y).abs().mean()),
                mse=float((prediction - y).square().mean()),
                expert_accuracy=float((selected_expert == true_expert).float().mean()),
            ))

            # Probability sweep with the same intervention masks across models.
            for sigma in sorted(BLUR_SIGMAS, reverse=True):
                x = inputs[sigma]
                before = model(query, input=x)
                if name == "Sym-CBM-Logic" and figure_example is None:
                    original = models["Sym"]
                    original_routes = ({0: "direct", 1: "detour"}
                                       if args.expert_mode == "fixed"
                                       else match_routes(original, dataset))
                    if args.expert_mode == "fixed":
                        original_true = true_mechanism
                    else:
                        original_direct = next(
                            i for i, route in original_routes.items() if route == "direct"
                        )
                        original_true = torch.where(
                            true_mechanism == 0, original_direct, 1 - original_direct
                        )
                    original_query = original.concept_names + ["selector"]
                    original_before = original(original_query, input=test_images[sigma])
                    original_selected = original_before.logits["selector"].tensor.argmax(-1)
                    original_wrong = original_selected != original_true
                    wrong = torch.stack([
                        (before.samples[n].tensor.flatten() >= .5)
                        != target[n].tensor.flatten().bool()
                        for n in intervention_names
                    ], dim=1)
                    exactly_one_wrong = wrong.sum(1) == 1
                    before_expert = before.logits["selector"].tensor.argmax(-1)
                    before_error = (before.value["steps"].tensor.flatten() - y).square()
                    for concept_index, concept in enumerate(intervention_names):
                        if not bool((exactly_one_wrong & wrong[:, concept_index]).any()):
                            continue
                        corrected = model(
                            [n for n in query if n != concept], input=x,
                            evidence={concept: target[concept].tensor},
                        )
                        after_expert = corrected.logits["selector"].tensor.argmax(-1)
                        after_error = (corrected.value["steps"].tensor.flatten() - y).square()
                        repair = (exactly_one_wrong & wrong[:, concept_index]
                                  & (before_expert != true_expert)
                                  & original_wrong
                                  & (after_expert == true_expert)
                                  & (after_error < before_error))
                        if bool(repair.any()):
                            position = int(repair.nonzero(as_tuple=True)[0][0])
                            index = int(test[position])
                            logic_true = int(true_expert[position])
                            concept_truth = {n: target[n] for n in CONCEPT_NAMES}
                            logic_panel = example_panel(
                                model, before, corrected, position, logic_true,
                                routes, concept_truth, target["steps"],
                            )
                            original_after = original(
                                [n for n in original_query if n != concept],
                                input=test_images[sigma],
                                evidence={concept: target[concept].tensor},
                            )
                            original_panel = example_panel(
                                original, original_before, original_after, position,
                                int(original_true[position]),
                                original_routes, concept_truth, target["steps"],
                            )
                            figure_example = dict(
                                seed=seed, sigma=sigma, index=index, concept=concept,
                                blurred_image=test_images[sigma][position],
                                routes={"Sym": original_routes, "Sym-CBM-Logic": routes},
                                clean_route=routes[logic_true],
                                panels={"Sym": original_panel, "Sym-CBM-Logic": logic_panel},
                                true_concepts={
                                    n: display_concept_value(
                                        n, target[n].tensor[position].item()
                                    ) for n in CONCEPT_NAMES
                                },
                            )
                            break
                for p in probabilities:
                    after = before
                    if p > 0:
                        evidence = {n: torch.where(masks[sigma][p], target[n].tensor, before.samples[n].tensor)
                                    for n in intervention_names}
                        after = model([n for n in query if n not in evidence], input=x, evidence=evidence)
                    row = intervention_metrics(before, after, target, true_expert)
                    intervention_rows.append(dict(seed=seed, model=DISPLAY_NAMES[name], model_id=name, sigma=sigma, p_int=p,
                                                  n_intervened=int(masks[sigma][p].sum()), **row))
            print(f"seed {seed}, {DISPLAY_NAMES[name]}: MAE {task_rows[-1]['mae']:.3f}, "
                  f"MSE {task_rows[-1]['mse']:.3f}", flush=True)

    if args.train_only:
        print(f"\nTraining complete: {args.output_dir.resolve()}", flush=True)
        return

    # Save numerical results, probability curves and expert transition counts.
    task_frame, intervention_frame = pd.DataFrame(task_rows), pd.DataFrame(intervention_rows)
    task_frame.to_csv(args.output_dir / "task_per_seed.csv", index=False)
    intervention_frame.to_csv(args.output_dir / "interventions_per_seed.csv", index=False)
    table(task_frame, {"mse": "MSE", "expert_accuracy": "Expert accuracy"}, args.output_dir,
          "01_task_error", f"1. Clean-image task error and expert selection ({args.expert_mode} experts)")
    plot_interventions(intervention_frame, args.output_dir)
    plot_blur_example(dataset, images, figure_example, args.output_dir)
    print(f"\nPer-seed CSV results and PDF figures: {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
