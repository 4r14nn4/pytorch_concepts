"""
Interpretable expert selectors on warehouse images
=================================================

Edit EXPERT_CONCEPTS and SELECTOR_CONCEPTS below: a list of names, "all", or
None. Five architectures share the same data, split and image encoder per seed.
Like the other high-level examples, this uses a datamodule, library losses and
Lightning Trainer.fit.
The first architecture (Sym) trains its CNN backbone directly on images, with
concept and task supervision. Its encoder is then frozen in evaluation mode;
the other architectures train on its precomputed embeddings. There is one
trained CNN per seed, without a separate concept model or feature scaling.
This shared representation is learned by Sym, not separately by each variant.

The task is the number of steps, evaluated with MAE and MSE;
expert accuracy measures the selector. EXPERT_MODE="learned" trains
affine experts and exports their actual coefficients with set_symbolic_experts;
it does not reproduce the paper's unrestricted PySR search. EXPERT_MODE="fixed"
uses the true equations d and d+2h from the start, with frozen coefficients
(Prior-M-CBE, Appendix F.2). The selector learns which equation to use, without
expert-index labels; concept recognition is still trained from annotations.
Results and checkpoints are separated into learned/ and fixed/ subfolders.
In fixed mode TED is zero by construction; expert accuracy measures whether
the appropriate equation is selected.
Training follows the disjoint setup: true concepts are propagated to the gate
and experts; evaluation uses predicted concepts. The task is a terminal node:
teacher forcing its propagated sample cannot affect any prediction. The loss
uses its predicted distribution parameter (out.value), never the forced sample.

Experiments: clean task errors; formula Tree Edit Distance (TED); one shared
clean example; mild image blur and concept interventions; the same blurred
example before/after for all five architectures. Blur changes recognition and
routing at TEST time, not the learned formulas. Interventions keep the image
and embeddings fixed. Tables include every test sample, successes and failures.
Route repair is measured among clean-correct/blur-wrong routes with at least
one misrecognized corrected concept. Route harm is the fraction of previously
correct routes made wrong by correction. Zero denominators are undefined, never reported as
zero. The per-seed CSVs retain counts; percentages are displayed in tables.
The illustrations are selected to show observed repairs and do not estimate
population performance. One shared intervention scene maximizes actual
wrong-to-correct route changes in the four concept-selector variants.
If none occur, no intervention illustration is generated. Figures are saved
only as PDF. Per-seed CSVs retain the numerical results.
Figures show expert formulas and selector weights
(CBM/residual), learned rules (logic), or embedding weight norms (CEM).

TED uses the authors' functions in torch_concepts/ted.py.
Source: Mixture of Concept Bottleneck Experts, Section 5.2 and Table 1:
https://arxiv.org/abs/2602.02886
We explicitly pass numeric-node weight 0.3 (the downloaded module defaults
to 1); other costs/tolerances use make_costs defaults. See warehouse_ted_LICENSE.txt.
This uses the authors' code with explicit settings, not a numerical
replication of Table 1. Coefficients are never pruned using the true formulas.
"""

# %%
# Configuration: change these values before running the example.
EXPERT_CONCEPTS = "all"                # Or "all", None, or all four names.
SELECTOR_CONCEPTS = ["door_open", "box_present"]  # Same choices.
INTERVENTION_CONCEPTS = ["door_open", "box_present"]
EXPERT_MODE = "fixed"                    # "fixed": freeze the true equations.
RESIDUAL_ORTHOGONALITY_WEIGHT = 0.01       # Explicit loss term for the residual variant.
SEEDS = [0, 1, 2]
TRAIN_STEPS = 500
BATCH_SIZE = 128
BLUR_SIGMAS = [0.5, 0.75, 1.0]             # Pixels; one grid cell is 4 pixels.
CONCEPT_ERROR_THRESHOLD = 0.5             # For continuous concepts in route-repair eligibility.
OUTPUT_DIR = "artifacts/warehouse_selectors"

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
from pytorch_lightning import Trainer
import sympy
import torch
from torch import nn
from torchvision.transforms.functional import gaussian_blur

from torch_concepts import seed_everything
from torch_concepts.data import WarehouseDataModule, WarehouseDataset
from torch_concepts.data.datasets.warehouse import CONCEPT_NAMES, COLORS
from torch_concepts.data.splitters import FixedIndicesSplitter
from torch_concepts.env import DATA_ROOT
from torch_concepts.ted import make_costs, sympy_to_tree, ted_weighted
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
TRUE_FORMULAS = [sympy.sympify("d"), sympy.sympify("d + 2*h")]
TRUE_CONDITION = "door_open AND NOT box_present"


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


def split_geometries(dataset, seed=42):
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


def trainer(steps):
    return Trainer(
        accelerator="cpu", devices=1, max_epochs=-1, max_steps=steps,
        logger=False, enable_checkpointing=False, enable_progress_bar=False,
        enable_model_summary=False, num_sanity_val_steps=0, limit_val_batches=0,
    )


class ResidualOrthogonalityLoss(nn.Module):
    """Training-only squared Frobenius norm of centered cross-covariance.

    Compare the concepts received by the selector with its raw residual logits.
    Formula: scCBGM, Section 2.3, Eq. 8; applying it to the selector is a local
    adaptation. Zero covariance does not guarantee statistical independence.
    https://arxiv.org/html/2606.07760v1#S2.SS3
    """

    def forward(self, input, target, model):
        selector = model.pgm.factors["selector"].parametrization["logits"]
        if selector._residual_values is None:
            raise RuntimeError("Run a forward pass through the selector before computing its penalty.")
        concepts = selector._concept_values.reshape(-1, selector._concept_values.shape[-1])
        residual = selector._residual_values.reshape(-1, selector._residual_values.shape[-1])
        if not model.training or len(concepts) < 2 or selector.weight == 0:
            return residual.sum() * 0
        concepts = concepts - concepts.mean(0, keepdim=True)
        residual = residual - residual.mean(0, keepdim=True)
        covariance = concepts.T @ residual / (len(concepts) - 1)
        return covariance.square().sum()


def make_model(name, dataset, expert_concepts=EXPERT_CONCEPTS,
               selector_concepts=SELECTOR_CONCEPTS, steps=TRAIN_STEPS,
               expert_mode=EXPERT_MODE, backbone=None,
               residual_orthogonality_weight=RESIDUAL_ORTHOGONALITY_WEIGHT):
    if expert_mode not in ("fixed", "learned"):
        raise ValueError("EXPERT_MODE must be 'fixed' or 'learned'.")
    if not np.isfinite(residual_orthogonality_weight) or residual_orthogonality_weight < 0:
        raise ValueError("residual_orthogonality_weight must be finite and nonnegative.")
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
    if (issubclass(VARIANTS[name], SymbolicMixtureOfConceptBottleneckExpertsResidualCBM)
            and residual_orthogonality_weight > 0):
        # Compose the objective here, just as in a manual loop:
        # loss = base_loss + weight * ResidualOrthogonalityLoss()(out, target, model).
        loss = CompositeLoss(
            [loss, ResidualOrthogonalityLoss()],
            weights=[1., residual_orthogonality_weight],
            names=["supervised", "residual_orthogonality"],
        )
    return VARIANTS[name](
        input_size=dataset.input_data.shape[1:] if backbone is not None else WarehouseEncoder.out_features,
        backbone=backbone, annotations=dataset.annotations, task_names=["steps"],
        expert_concept_names=experts, selector_concept_names=selectors,
        n_experts=2, expert_hidden_layers=0, selector_entropy_weight=0.1,
        known_experts=known_experts, finetune_known_experts=False,
        train_inference_kwargs=dict(
            p_int=1., initial_temperature=2., final_temperature=.1,
            annealing="exponential", annealing_rate=np.log(20) / steps,
        ),
        lightning=True,
        loss=loss,
        optim_class=torch.optim.Adam, optim_kwargs={"lr": .01},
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
# Selector weights/rules and intervention metrics
# --------------------------------------------------------------------
@torch.no_grad()
def gate_explanation(model, chosen):
    if not isinstance(model, SymbolicMixtureOfConceptBottleneckExpertsCBM):
        return "Not available: the selector reads the latent image features."
    if isinstance(model, SymbolicMixtureOfConceptBottleneckExpertsLogic):
        return f"Learned condition for E{chosen}: {model.selector_rules()[chosen]}"
    head = model.pgm.factors["selector"].parametrization["logits"]
    names = model._selector_annotations().labels
    linear = head.concept_head.predictor if hasattr(head, "concept_head") else head.predictor
    weights = linear.weight
    label = "Concept weights"
    if isinstance(model, SymbolicMixtureOfConceptBottleneckExpertsCEM):
        weights = weights.reshape(model.n_experts, len(names), -1).norm(dim=-1)
        label = "Embedding weight L2 norms (unsigned)"
    rows = []
    for expert, row in enumerate(weights):
        values = ", ".join(f"{name}: {float(weight):+.2f}" for name, weight in zip(names, row))
        rows.append(f"E{expert}: {values}; bias {float(linear.bias[expert]):+.2f}")
    explanation = label + ": " + "; ".join(rows)
    if hasattr(head, "residual_head"):
        explanation += ". Concept branch only; an image residual is added to the logits."
    return explanation


def average_where(values, mask):
    return float(values[mask].float().mean()) if bool(mask.any()) else None


def intervention_metrics(clean, before, after, truth, true_expert, repair_names):
    """Rates keep explicit denominators; undefined rates remain NaN."""
    concept_error = torch.zeros_like(true_expert, dtype=torch.bool)
    for n in repair_names:
        error = (before.samples[n].tensor.flatten() - truth[n].tensor.flatten()).abs()
        concept_error |= error > (0.5 if n in ("door_open", "box_present") else CONCEPT_ERROR_THRESHOLD)
    y = truth["steps"].tensor.flatten()
    old_prediction = before.value["steps"].tensor.flatten()
    new_prediction = after.value["steps"].tensor.flatten()
    clean_route = clean.logits["selector"].tensor.argmax(-1) == true_expert
    old_route = before.logits["selector"].tensor.argmax(-1) == true_expert
    new_route = after.logits["selector"].tensor.argmax(-1) == true_expert
    route_eligible = clean_route & ~old_route & concept_error
    row = dict(
        mae=float((old_prediction - y).abs().mean()),
        mae_after=float((new_prediction - y).abs().mean()),
        mse=float((old_prediction - y).square().mean()),
        mse_after=float((new_prediction - y).square().mean()),
        expert_accuracy=float(old_route.float().mean()), expert_accuracy_after=float(new_route.float().mean()),
        route_repair=average_where(new_route, route_eligible),
        route_harm=average_where(~new_route, old_route),
        n_test=len(y), n_concept_errors=int(concept_error.sum()),
        n_route_eligible=int(route_eligible.sum()), n_route_repaired=int((route_eligible & new_route).sum()),
        n_route_harmed=int((old_route & ~new_route).sum()),
    )
    return row, route_eligible, concept_error


# %%
# Tables and figures
# ------------------
def save_figure(fig, folder, name):
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def table(frame, columns, folder, name, title, unavailable):
    rows = []
    for model in VARIANTS:
        group = frame[frame["model"] == model]
        row = {"Model": model}
        for column, label in columns.items():
            values = pd.to_numeric(group[column], errors="coerce").dropna()
            is_rate = "accuracy" in column or column.endswith(("repair", "harm"))
            if is_rate:
                values = 100 * values
            row[label] = (f"{values.mean():.3f} ± {values.std(ddof=1):.3f}"
                          if len(values) > 1 else f"{values.iloc[0]:.3f}" if len(values) else "N/A")
            if is_rate and len(values):
                row[label] += "%"
            if len(values) and len(values) < len(group):
                row[label] += f" (n={len(values)})"
        if "route_repair" in columns:
            row["Route repairs"] = "N/A" if group.empty else (
                f"{int(group['n_route_repaired'].sum())}/{int(group['n_route_eligible'].sum())}"
            )
        row["Seeds"] = len(group)
        row["Status"] = unavailable.get(model, "ok")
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


def draw_input(ax, dataset, index, image, route):
    ax.imshow(image.permute(1, 2, 0), interpolation="nearest")
    scene = dataset.scene(index)
    points = (np.asarray(scene[route]) + .5) * dataset.cell_size
    ax.plot(points[:, 0], points[:, 1], color=COLORS[route], lw=2.5)
    # Focus on both candidate paths, with one wall cell around the scene.
    paths = np.asarray(scene["direct"] + scene["detour"])
    left, top = paths.min(0) - 1
    right, bottom = paths.max(0) + 2
    ax.set_xlim(left * dataset.cell_size, right * dataset.cell_size)
    ax.set_ylim(bottom * dataset.cell_size, top * dataset.cell_size)
    ax.set_title(f"Selected route: {route}", fontsize=10)
    ax.axis("off")


def sample_trace(model, predictions, position, truth, expressions, routes, evidence=None):
    """Format one row of already computed predictions; no new model inference."""
    evidence = {} if evidence is None else evidence
    logits = predictions.logits["selector"].tensor[position]
    chosen = int(logits.argmax())
    actual = 0 if bool(truth["door_open"].tensor[0, 0]) and not bool(truth["box_present"].tensor[0, 0]) else 1
    prediction = float(predictions.value["steps"].tensor[position, 0])
    target = float(truth["steps"].tensor[0, 0])
    return dict(
        expert=chosen, route=routes[chosen], formula=str(expressions[chosen][0]),
        true_route=("direct", "detour")[actual],
        route_correct=routes[chosen] == ("direct", "detour")[actual],
        display_formula=str(sympy.N(expressions[chosen][0], 4)),
        true_formula=str(TRUE_FORMULAS[actual]), prediction=prediction, target=target,
        loss=(prediction - target) ** 2, explanation=gate_explanation(model, chosen),
        concepts={n: float((evidence[n] if n in evidence else predictions.samples[n].tensor)[position, 0])
                  for n in model.intermediate_concept_names},
    )


def draw_text(ax, trace):
    ax.axis("off")
    concepts = ", ".join(f"{n}={trace['concepts'][n]:.2f}" for n in CONCEPT_NAMES)
    lines = [
        f"True route: {trace['true_route']}; formula: {trace['true_formula']}",
        f"Selected E{trace['expert']}: {trace['display_formula']}",
        f"Prediction {trace['prediction']:.2f}; target {trace['target']:.0f}; loss (MSE) {trace['loss']:.3f}",
        concepts, trace["explanation"],
    ]
    ax.text(0, .98, "\n\n".join(textwrap.fill(line, 64) for line in lines),
            va="top", fontsize=9, transform=ax.transAxes)


def choose_intervention_case(cases):
    """Prefer real wrong-to-correct changes in the new selector architectures."""
    candidates = []
    for (seed, sigma, position), rows in cases.items():
        repaired = [name for name, row in rows.items()
                    if name != "Sym" and not row["before_correct"] and row["after_correct"]]
        if repaired:
            blur_repairs = sum(rows[name]["eligible"] for name in repaired)
            candidates.append(((len(repaired), blur_repairs, -sigma, -seed, -position),
                               (seed, sigma, position), repaired))
    if not candidates:
        return None
    _, case, repaired = max(candidates)
    return case, repaired


def qualitative(models, predictions, dataset, images, test, cases, repair_names, folder, expert_mode):
    # Pictures deliberately illustrate observed errors/repairs. Every image
    # remains in the quantitative tables, regardless of this choice.
    selected = choose_intervention_case(cases)
    if selected is None:
        print("No observed wrong-to-correct route change in the new architectures; "
              "no intervention illustration generated.", flush=True)
        return
    (seed, sigma, position), repaired = selected
    models, predictions = models[seed], predictions[seed]
    index = int(test[position])
    target = dataset.concepts[index:index + 1]
    evidence = {n: dataset.concepts[test][n].tensor for n in repair_names}
    blurred = blur_images(images[index:index + 1], sigma)[0]
    clean_fig, clean_axes = plt.subplots(5, 2, figsize=(14, 20), gridspec_kw={"width_ratios": [1, 1.6]})
    blur_fig, blur_axes = plt.subplots(5, 4, figsize=(24, 20), gridspec_kw={"width_ratios": [1, 1.5, 1, 1.5]})
    traces = dict(expert_mode=expert_mode, seed=seed, index=index, sigma=sigma,
                  selection="most new architectures changing wrong to correct, then most blur-induced repairs, then least blur",
                  repaired_models=repaired,
                  true_condition=TRUE_CONDITION, corrected_concepts=repair_names, models={})
    for row, name in enumerate(VARIANTS):
        if name not in models:
            for ax in [*clean_axes[row], *blur_axes[row]]:
                ax.axis("off")
                ax.text(.1, .5, f"{name}: binary selector required", wrap=True)
            continue
        model, expressions, routes = models[name]
        clean = sample_trace(model, predictions[name]["clean"], position, target, expressions, routes)
        before = sample_trace(model, predictions[name]["blur"][sigma]["before"], position, target, expressions, routes)
        after = sample_trace(model, predictions[name]["blur"][sigma]["after"], position, target, expressions, routes, evidence)
        for ax, image, trace in [(clean_axes[row, 0], images[index], clean),
                                 (blur_axes[row, 0], blurred, before), (blur_axes[row, 2], blurred, after)]:
            draw_input(ax, dataset, index, image, trace["route"])
            status = "CORRECT" if trace["route_correct"] else "WRONG"
            ax.set_title(f"Selected route: {trace['route']} ({status})", fontsize=10,
                         color=COLORS["open"] if trace["route_correct"] else COLORS["closed"])
        clean_axes[row, 0].set_ylabel(name, fontsize=12)
        blur_axes[row, 0].set_ylabel(name, fontsize=12)
        for ax, trace in [(clean_axes[row, 1], clean), (blur_axes[row, 1], before), (blur_axes[row, 3], after)]:
            draw_text(ax, trace)
        clean_axes[row, 1].set_title(name, loc="left")
        blur_axes[row, 1].set_title(f"{name}: BEFORE", loc="left")
        blur_axes[row, 3].set_title(f"{name}: AFTER concept correction", loc="left")
        traces["models"][name] = dict(clean=clean, before=before, after=after)
    clean_fig.suptitle(f"{expert_mode.capitalize()} experts · same clean sample · seed {seed}, sample {index}\n"
                      f"True DIRECT-route condition: {TRUE_CONDITION}", fontsize=15)
    blur_fig.suptitle(f"{expert_mode.capitalize()} experts · same blurred pixels · sigma {sigma} px · seed {seed}, sample {index}\n"
                     f"Corrected concepts: {', '.join(repair_names) or 'none'}; true DIRECT condition: {TRUE_CONDITION}",
                     fontsize=15)
    clean_fig.subplots_adjust(left=.03, right=.98, top=.93, bottom=.04, wspace=.2, hspace=.35)
    blur_fig.subplots_adjust(left=.02, right=.98, top=.93, bottom=.04, wspace=.2, hspace=.35)
    blur_fig.text(.5, .01, f"Observed WRONG -> CORRECT: {', '.join(repaired)}. Tables include every test sample.",
                  ha="center", fontsize=10)
    save_figure(clean_fig, folder, "03_clean_sample")
    save_figure(blur_fig, folder, "05_blur_intervention")
    (folder / "figure_traces.json").write_text(json.dumps(traces, indent=2), encoding="utf-8")
    print(f"Intervention scene: seed {seed}, sample {index}, sigma {sigma}; "
          f"wrong-to-correct routes: {', '.join(repaired)}", flush=True)


# %%
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(OUTPUT_DIR))
    parser.add_argument("--expert-mode", choices=("fixed", "learned"), default=EXPERT_MODE)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--steps", type=int, default=TRAIN_STEPS)
    args = parser.parse_args(argv)
    if args.steps < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Steps must be positive and seeds distinct.")
    args.output_dir = args.output_dir / args.expert_mode
    torch.set_num_threads(1)
    logging.getLogger("pytorch_lightning").setLevel(logging.WARNING)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Data: the same geometry-disjoint split for every architecture and seed.
    seed_everything(42)
    dm = WarehouseDataModule(root=str(DATA_ROOT / "warehouse"), batch_size=BATCH_SIZE,
                             workers=0, generation_seed=42)
    dataset = dm.dataset
    images = dataset.input_data.clone()
    splits = split_geometries(dataset)
    dm.splitter = FixedIndicesSplitter(*[idx.tolist() for idx in splits])
    dm.setup()
    experts, selectors = selected_names(EXPERT_CONCEPTS), selected_names(SELECTOR_CONCEPTS)
    repair_names = [n for n in INTERVENTION_CONCEPTS if n in selectors]
    unavailable = {
        name: "requires binary selector concepts" for name, cls in VARIANTS.items()
        if issubclass(cls, SymbolicMixtureOfConceptBottleneckExpertsLogic)
        and any(dataset.annotations.concept(n).type != "binary" for n in selectors)
    }
    protocol = dict(expert_mode=args.expert_mode, expert_concepts=experts, selector_concepts=selectors, interventions=repair_names,
                    residual_orthogonality_weight=RESIDUAL_ORTHOGONALITY_WEIGHT,
                    encoder="trained inside Sym on images; frozen embeddings shared by the other variants",
                    steps=args.steps, batch_size=BATCH_SIZE,
                    blur=BLUR_SIGMAS, split=[idx.tolist() for idx in splits], concept_error_threshold=CONCEPT_ERROR_THRESHOLD,
                    training="disjoint; ground-truth concepts, task loss on predicted value",
                    experts="fixed true equations" if args.expert_mode == "fixed" else "learned affine, default initialization, exact symbolic export",
                    ted_numeric_node_weight=.3)
    path = args.output_dir / "protocol.json"
    if path.exists():
        previous = json.loads(path.read_text())
        # This threshold was renamed when task accuracy was removed; it also
        # served the same continuous-concept error check in earlier runs.
        if "task_tolerance" in previous and "concept_error_threshold" not in previous:
            previous["concept_error_threshold"] = previous.pop("task_tolerance")
        if previous != protocol:
            changed = [key for key in sorted(previous.keys() | protocol.keys())
                       if key not in previous or key not in protocol or previous[key] != protocol[key]]
            parser.error(f"Different configuration in {path} ({', '.join(changed)}); "
                         "choose another --output-dir.")
    path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"Expert mode: {args.expert_mode}; expert concepts: {experts}; selector concepts: {selectors}; interventions: {repair_names}", flush=True)
    print(f"Split rows: {[len(i) for i in splits]}; seeds: {args.seeds}; unavailable: {unavailable}", flush=True)
    task_rows, ted_rows, intervention_rows = [], [], []
    figure_models, figure_predictions, figure_cases = {}, {}, {}
    test = splits[2]
    target = dataset.concepts[test]
    true_mechanism = (~(target["door_open"].tensor.bool() & ~target["box_present"].tensor.bool())).long().flatten()
    raw_inputs = {"clean": images,
                  "blur": {str(s): blur_images(images[test], s) for s in BLUR_SIGMAS}}
    node_weight, rename_cost = make_costs(weight_num_leaf=.3)

    # Model and training: native Lightning/loss/inference APIs for every model.
    for seed in args.seeds:
        folder = args.output_dir / f"seed_{seed}"
        folder.mkdir(exist_ok=True)
        figure_models[seed], figure_predictions[seed] = {}, {}
        for name in VARIANTS:
            if name in unavailable:
                continue
            seed_everything(seed)
            # Only Sym trains a CNN. Every other model receives its frozen
            # embeddings, so it cannot change the shared image representation.
            dataset.input_data = images if name == "Sym" else features["clean"]
            dataset.embs_precomputed = name != "Sym"
            dm.setup()
            backbone = WarehouseEncoder(images.shape[1:]) if name == "Sym" else None
            model = make_model(name, dataset, experts, selectors, steps=args.steps,
                               expert_mode=args.expert_mode, backbone=backbone)
            checkpoint = folder / f"{name}.pt"
            if checkpoint.exists():
                model.load_state_dict(torch.load(checkpoint, weights_only=True))
            else:
                trainer(args.steps).fit(model, datamodule=dm)
                torch.save(model.state_dict(), checkpoint)
            model.eval()
            if name == "Sym":
                model.backbone.requires_grad_(False)
                dm.precompute_embeddings(model.backbone, cache=False)
                features = {"clean": dataset.input_data,
                            "blur": {s: encode(model.backbone, pixels)
                                     for s, pixels in raw_inputs["blur"].items()}}
            inputs = raw_inputs if name == "Sym" else features
            expressions = symbolic_experts(model)
            if args.expert_mode == "fixed":
                routes = {0: "direct", 1: "detour"}
                true_expert = true_mechanism
            else:
                routes = match_routes(model, dataset)
                direct = next(i for i, r in routes.items() if r == "direct")
                true_expert = torch.where(true_mechanism == 0, direct, 1 - direct)
            matrix = torch.tensor([
                [ted_weighted(sympy_to_tree(e[0]), sympy_to_tree(t), node_weight, rename_cost)
                 for t in TRUE_FORMULAS] for e in expressions
            ])
            # Standard model outputs, also reused by the qualitative figures.
            query = model.concept_names + ["selector"]
            predictions = model(query, input=inputs["clean"][test])
            figure_predictions[seed][name] = {"clean": predictions, "blur": {}}
            prediction = predictions.value["steps"].tensor.flatten()
            selected_expert = predictions.logits["selector"].tensor.argmax(-1)
            y = target["steps"].tensor.flatten()

            # 1. Clean task errors over five paired seeds.
            task_rows.append(dict(
                seed=seed, model=name,
                mae=float((prediction - y).abs().mean()),
                mse=float((prediction - y).square().mean()),
                expert_accuracy=float((selected_expert == true_expert).float().mean()),
            ))

            # 2. Mean formula TED, allowing the two expert indices to swap.
            ted_rows.append(dict(
                seed=seed, model=name,
                ted=float(min(matrix[0, 0] + matrix[1, 1], matrix[0, 1] + matrix[1, 0]) / 2),
                formulas=[str(e[0]) for e in expressions],
            ))

            # 4. Mild blur on held-out images; correct the same concepts for
            # every architecture, with pixels/features/formulas unchanged.
            evidence = {n: target[n].tensor for n in repair_names}
            for sigma in BLUR_SIGMAS:
                x = inputs["blur"][str(sigma)]
                before = model(query, input=x)
                after = model([n for n in query if n not in evidence], input=x, evidence=dict(evidence))
                figure_predictions[seed][name]["blur"][sigma] = {
                    "before": before, "after": after,
                }
                row, eligible, _ = intervention_metrics(
                    predictions, before, after, target, true_expert, repair_names,
                )
                intervention_rows.append(dict(seed=seed, model=name, sigma=sigma, **row))
                for position in range(len(test)):
                    figure_cases.setdefault((seed, sigma, position), {})[name] = dict(
                        eligible=bool(eligible[position]),
                        before_correct=int(before.logits["selector"].tensor[position].argmax()) == int(true_expert[position]),
                        after_correct=int(after.logits["selector"].tensor[position].argmax()) == int(true_expert[position]),
                    )
            figure_models[seed][name] = (model, expressions, routes)
            print(f"seed {seed}, {name}: MAE {task_rows[-1]['mae']:.3f}, "
                  f"MSE {task_rows[-1]['mse']:.3f}, TED {ted_rows[-1]['ted']:.3f}", flush=True)

    # Save per-seed values and all denominators as well as aggregate tables.
    task_frame, ted_frame, intervention_frame = map(pd.DataFrame, (task_rows, ted_rows, intervention_rows))
    task_frame.to_csv(args.output_dir / "task_per_seed.csv", index=False)
    ted_frame.to_csv(args.output_dir / "ted_per_seed.csv", index=False)
    intervention_frame.to_csv(args.output_dir / "interventions_per_seed.csv", index=False)
    table(task_frame, {"mae": "MAE", "mse": "MSE", "expert_accuracy": "Expert accuracy"}, args.output_dir,
          "01_task_error", f"1. Clean-image task error and expert selection ({args.expert_mode} experts)", unavailable)
    table(ted_frame, {"ted": "TED"},
          args.output_dir, "02_formula_ted", f"2. Expert-equation TED ({args.expert_mode} experts)", unavailable)
    for sigma in BLUR_SIGMAS:
        group = intervention_frame[intervention_frame["sigma"] == sigma]
        table(group, {"mae": "Before MAE", "mae_after": "After MAE",
                      "mse": "Before MSE", "mse_after": "After MSE"},
              args.output_dir, f"04_task_interventions_sigma_{sigma}",
              f"4. Task response to concept correction, sigma={sigma} px ({args.expert_mode} experts)", unavailable)
        table(group, {"expert_accuracy": "Before expert accuracy", "expert_accuracy_after": "After expert accuracy",
                      "route_repair": "Route repair", "route_harm": "Route harm"},
              args.output_dir, f"04_routing_interventions_sigma_{sigma}",
              f"4. Selector response to concept correction, sigma={sigma} px ({args.expert_mode} experts)", unavailable)
    # 3 and 5. Identical scene in all five rows; same blurred pixels before/after.
    qualitative(figure_models, figure_predictions, dataset, images, test, figure_cases,
                repair_names, args.output_dir, args.expert_mode)
    print(f"\nPer-seed CSV results and PDF figures: {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
