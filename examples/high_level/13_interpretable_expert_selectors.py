"""
Interpretable expert selectors on warehouse images
=================================================
Experiment described in Section 6.3.2.

Four Symbolic M-CBE variants (https://arxiv.org/pdf/2602.02886.pdf) share the
same two *fixed* experts and differ only in the expert selector:

- **Original** (``Sym``): latent gate on the image embedding.
- **CBM** (``Sym-CBM``): linear head on the selector concepts.
- **CEM** (``Sym-CEM``): linear head on the selector concept embeddings.
- **CBM Logic** (``Sym-CBM-Logic``): rule-based gate on the selector concepts.

The experts are the true warehouse equations ``steps = d`` (expert 0, direct
path) and ``steps = d + 2h`` (expert 1, detour), with ``d`` and ``h`` as expert
concepts. The selector only sees ``door_open`` and ``box_present``; the direct
path is correct iff ``door_open AND NOT box_present``.

The test images receive one Gaussian pixel-noise perturbation. Ground-truth
interventions then replace both selector concepts, for a growing fraction of
test samples, and the script reports task MSE and expert-selection accuracy.
Finally it looks for a test sample whose correct route is the direct path, in
which, before the intervention, both M-CBE (original) and M-CBE (CBM Logic)
select the detour, and after the intervention M-CBE (CBM Logic) restores the
direct path.

Output: ``warehouse-interventions.pdf`` (qualitative example, expert accuracy
and task MSE), per-seed CSV results and ``example.json``.
"""

# %%
# Configuration: change these values before running the example.
EXPERT_CONCEPTS = ["d", "h"]
SELECTOR_CONCEPTS = ["door_open", "box_present"]  # Also the intervened concepts.
SEEDS = [0, 1, 2, 3, 4]
DATA_SEED = 42
SPLIT_SEED = 42
TRAIN_STEPS = 3000
TRAIN_LR = 1e-3
EARLY_STOPPING_PATIENCE = 12
BATCH_SIZE = 128
NOISE_STD = 0.1  # Additive Gaussian noise on RGB values in [0, 1], test images only.
INTERVENTION_PROBABILITIES = [i / 10 for i in range(11)]
BAND_SDS = 2  # Shaded band: mean ± 2 sample SD of the per-seed results (spread of runs).
OUTPUT_DIR = "artifacts/warehouse_selectors/four_selectors"
FIGURE_FILE = "warehouse-interventions.pdf"

# %%
import argparse
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
import sympy
import torch
from torch import nn

from torch_concepts import seed_everything
from torch_concepts.data import WarehouseDataModule
from torch_concepts.data.datasets.warehouse import plot_warehouse
from torch_concepts.data.splitters import FixedIndicesSplitter
from torch_concepts.env import DATA_ROOT
from torch_concepts.nn import (
    MLP, WeightedConceptLoss,
    SymbolicMixtureOfConceptBottleneckExperts,
    SymbolicMixtureOfConceptBottleneckExpertsCBM,
    SymbolicMixtureOfConceptBottleneckExpertsCEM,
    SymbolicMixtureOfConceptBottleneckExpertsLogic,
)

# "Sym" must come first: it trains the image encoder shared by the others.
VARIANTS = {
    "Sym": SymbolicMixtureOfConceptBottleneckExperts,
    "Sym-CBM": SymbolicMixtureOfConceptBottleneckExpertsCBM,
    "Sym-CEM": SymbolicMixtureOfConceptBottleneckExpertsCEM,
    "Sym-CBM-Logic": SymbolicMixtureOfConceptBottleneckExpertsLogic,
}
# The original latent gate keeps one hidden layer; concept selectors are linear.
SELECTOR_HIDDEN_LAYERS = {"Sym": 1, "Sym-CBM": 0, "Sym-CEM": 0, "Sym-CBM-Logic": 0}
DISPLAY_NAMES = {
    "Sym": "M-CBE (original)",
    "Sym-CBM": "M-CBE (CBM)",
    "Sym-CEM": "M-CBE (CEM)",
    "Sym-CBM-Logic": "M-CBE (CBM Logic)",
}
TRUE_FORMULAS = [sympy.sympify("d"), sympy.sympify("d + 2*h")]
ROUTES = ("direct", "detour")  # Route of expert 0 and expert 1.
CONCEPT_STATES = {
    "door_open": ("Closed", "Open"),
    "box_present": ("Absent", "Present"),
}
HEADER_STATES = {
    "door_open": ("Door closed", "Door open"),
    "box_present": ("Box absent", "Box present"),
}

# Figure style, after warehouse_compact (2).pdf.
INK, MUTED, RULE = "#1F2937", "#5B6675", "#D5DAE1"
TEAL, ORANGE = "#0B7A80", "#C8691C"
STYLES = {
    "Sym": dict(color="#5B6675", linestyle="--", marker="o", linewidth=1.8),
    "Sym-CBM": dict(color="#D4892A", linestyle="-.", marker="s", linewidth=1.8),
    "Sym-CEM": dict(color="#2F6EA8", linestyle=":", marker="^", linewidth=1.8),
    "Sym-CBM-Logic": dict(color=TEAL, linestyle="-", marker="D", linewidth=2.4),
}


# %%
# Data, models and training
# -------------------------
def split_geometries(dataset, seed=SPLIT_SEED):
    """All door/box states and offsets of one geometry stay in the same split."""
    rng = torch.Generator().manual_seed(seed)
    groups = torch.unique(dataset.group_ids)
    groups = groups[torch.randperm(len(groups), generator=rng)]
    return [torch.isin(dataset.group_ids, g).nonzero().flatten()
            for g in (groups[8:], groups[5:8], groups[:5])]


def add_noise(images, std, seed):
    """Reproducible additive Gaussian pixel noise, clipped to [0, 1]."""
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(images.shape, generator=generator, dtype=images.dtype)
    return (images + std * noise).clamp(0, 1)


def true_expert_index(concepts):
    """Expert 0 (direct, ``d``) iff door open and no box; else expert 1 (``d + 2h``)."""
    door = concepts["door_open"].tensor.flatten().bool()
    box = concepts["box_present"].tensor.flatten().bool()
    return (~(door & ~box)).long()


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


def make_model(name, dataset, backbone=None, steps=TRAIN_STEPS, annealing_rate_multiplier=1.):
    """One M-CBE variant with the two true equations as frozen experts."""
    return VARIANTS[name](
        input_size=dataset.input_data.shape[1:] if backbone is not None else WarehouseEncoder.out_features,
        backbone=backbone, annotations=dataset.annotations, task_names=["steps"],
        expert_concept_names=EXPERT_CONCEPTS, selector_concept_names=SELECTOR_CONCEPTS,
        n_experts=2, expert_hidden_layers=0, selector_entropy_weight=0.1,
        selector_hidden_layers=SELECTOR_HIDDEN_LAYERS[name],
        known_experts={"tasks": [[formula] for formula in TRUE_FORMULAS]},
        finetune_known_experts=False,
        train_inference_kwargs=dict(
            p_int=1., initial_temperature=2., final_temperature=.1,
            # Multiplier 1 reaches 0.1 at the last step; 0.5 anneals twice as slowly.
            annealing="exponential",
            annealing_rate=annealing_rate_multiplier * np.log(20) / steps,
        ),
        lightning=True,
        loss=WeightedConceptLoss(
            concept_weight=2., task_weight=1., task_names=["steps"],
            binary=nn.BCEWithLogitsLoss(), binary_weights=[5.],
            continuous=nn.MSELoss(),
        ),
        optim_class=torch.optim.Adam, optim_kwargs={"lr": TRAIN_LR},
    )


def fit(model, dm, folder, name, steps):
    """Train with validation early stopping and reload the best checkpoint."""
    checkpoint = ModelCheckpoint(dirpath=str(folder / f"{name}_best_checkpoints"),
                                 monitor="val_loss", mode="min", save_top_k=1)
    trainer = Trainer(
        devices=1, max_epochs=-1, max_steps=steps, logger=False,
        callbacks=[checkpoint, EarlyStopping(monitor="val_loss", mode="min",
                                             patience=EARLY_STOPPING_PATIENCE)],
        enable_progress_bar=False, enable_model_summary=False,
        num_sanity_val_steps=0, val_check_interval=50, check_val_every_n_epoch=None,
    )
    trainer.fit(model, datamodule=dm)
    if not checkpoint.best_model_path:
        raise RuntimeError(f"No validation checkpoint was saved for {name}.")
    best = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best["state_dict"])


@torch.no_grad()
def encode(encoder, images):
    return torch.cat([encoder(batch) for batch in images.split(BATCH_SIZE)])


# %%
# Ground-truth interventions
# --------------------------
@torch.no_grad()
def intervene(model, x, target, mask, before):
    """Replace both selector concepts with ground truth where ``mask`` is True."""
    query = model.concept_names + ["selector"]
    if not bool(mask.any()):
        return before
    evidence = {n: torch.where(mask, target[n].tensor, before.samples[n].tensor)
                for n in SELECTOR_CONCEPTS}
    return model([n for n in query if n not in evidence], input=x, evidence=evidence)


def selected_expert(output):
    return output.logits["selector"].tensor.argmax(-1)


def binary_concepts(output):
    return {n: (output.samples[n].tensor.flatten() >= .5).long() for n in SELECTOR_CONCEPTS}


def find_example(candidates):
    """Pick the clearest qualifying case; ``candidates`` are already qualifying.

    Every candidate has the direct path as the correct route, both models on the
    detour before the intervention and CBM Logic on the direct path after it.
    Preference, in order: at least one binary concept is actually corrected,
    the original model keeps its route, both models made the same concept
    mistake, a single concept is corrected. Remaining ties go to the first
    candidate, in seed and test-position order.
    """
    if not candidates:
        return None
    return max(candidates, key=lambda c: (
        bool(c["changed_concepts"]),
        c["original"]["after"]["expert"] == c["original"]["before"]["expert"],
        c["same_concept_predictions"],
        len(c["changed_concepts"]) == 1,
    ))


def example_candidates(seed, test, target, true_expert, outputs):
    """Test samples whose correct route is direct, where both selectors start on
    the detour and Logic restores the direct path after the intervention."""
    original, logic = outputs["Sym"], outputs["Sym-CBM-Logic"]
    qualifies = ((true_expert == ROUTES.index("direct"))
                 & (selected_expert(original["before"]) != true_expert)
                 & (selected_expert(logic["before"]) != true_expert)
                 & (selected_expert(logic["after"]) == true_expert))
    truth = {n: target[n].tensor.flatten().long() for n in SELECTOR_CONCEPTS}
    y = target["steps"].tensor.flatten()
    candidates = []
    for position in qualifies.nonzero().flatten().tolist():
        def state(output, with_concepts):
            expert = int(selected_expert(output)[position])
            steps = float(output.value["steps"].tensor.flatten()[position])
            result = dict(expert=expert, route=ROUTES[expert], steps=steps,
                          squared_error=(steps - float(y[position])) ** 2)
            if with_concepts:  # After the intervention they are evidence, not outputs.
                result["concepts"] = {n: int(v[position]) for n, v in binary_concepts(output).items()}
            return result
        models = {key: {s: state(outputs[name][s], s == "before") for s in ("before", "after")}
                  for key, name in (("original", "Sym"), ("logic", "Sym-CBM-Logic"))}
        logic_before = models["logic"]["before"]["concepts"]
        expert = int(true_expert[position])
        candidates.append(dict(
            seed=seed, position=position, index=int(test[position]),
            true_expert=expert, true_route=ROUTES[expert],
            true_formula=str(TRUE_FORMULAS[expert]), true_steps=float(y[position]),
            true_concepts={n: int(truth[n][position]) for n in SELECTOR_CONCEPTS},
            changed_concepts=[n for n in SELECTOR_CONCEPTS
                              if logic_before[n] != int(truth[n][position])],
            same_concept_predictions=logic_before == models["original"]["before"]["concepts"],
            **models,
        ))
    return candidates


# %%
# Figure
# ------
def plot_figure(frame, example, dataset, noisy_image, path):
    """a: qualitative intervention; b: expert-selection accuracy; c: task MSE."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#8A94A3",
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK})
    fig = plt.figure(figsize=(10.4, 5.8))

    def panel_title(x, y, letter, title):
        fig.text(x, y, letter, fontsize=15, fontweight="bold", color=INK, va="baseline")
        fig.text(x + .022, y, title, fontsize=12.5, fontweight="bold", color=INK, va="baseline")

    # a. Qualitative intervention.
    panel_title(.012, .95, "a", "Qualitative intervention")
    if example is None:
        fig.text(.25, .5, "No qualifying test sample was found.", ha="center",
                 va="center", fontsize=10, color=MUTED)
    else:
        scene = dataset.scene(example["index"])
        ax = fig.add_axes([.105, .725, .145, .19])
        plot_warehouse(scene, route=example["true_route"], ax=ax,
                       image=dataset.input_data[example["index"]], dimensions=False, crop=True)
        ax.text(-.12, .5, "Reference\nscene", transform=ax.transAxes, ha="right",
                va="center", fontsize=9, fontweight="bold", color=INK, linespacing=1.2)
        changed = example["changed_concepts"]
        unchanged = [n for n in SELECTOR_CONCEPTS if n not in changed]
        lines = [([("Intervene on " + ", ".join(changed or SELECTOR_CONCEPTS), INK)],
                  dict(fontsize=10.5, fontweight="bold"))]
        if not changed:  # Binary values were right; only their confidence changes.
            lines.append(([("Predicted probabilities", ORANGE), ("  →  ", INK),
                           ("ground truth", TEAL)], dict(fontsize=10.5)))
        for n in changed:
            true = example["true_concepts"][n]
            lines.append(([(f"{CONCEPT_STATES[n][1 - true]} ({1 - true})", ORANGE), ("  →  ", INK),
                           (f"{CONCEPT_STATES[n][true]} ({true})", TEAL)], dict(fontsize=10.5)))
        lines += [([(f"{n} = {example['true_concepts'][n]} (unchanged)", MUTED)], dict(fontsize=9))
                  for n in unchanged]
        renderer = fig.canvas.get_renderer()
        for i, (parts, style) in enumerate(lines):
            x = .268
            for text, color in parts:  # Place differently colored pieces side by side.
                piece = fig.text(x, .875 - .047 * i, text, va="center", color=color, **style)
                x += piece.get_window_extent(renderer).width / fig.bbox.width
        fig.add_artist(Line2D([.105, .505], [.7, .7], color=RULE, linewidth=.8))

        if changed and example["same_concept_predictions"]:
            headers = [", ".join(HEADER_STATES[n][v] if i == 0 else HEADER_STATES[n][v].lower()
                                 for i, (n, v) in enumerate(states.items()))
                       for states in ({n: 1 - example["true_concepts"][n] for n in changed},
                                      {n: example["true_concepts"][n] for n in changed})]
        else:
            headers = ["Before intervention", "After intervention"]
        rows = (("original", "Original"), ("logic", "CBM Logic"))
        for row, (key, label) in enumerate(rows):
            bottom = .405 - .32 * row
            for col, state in enumerate(("before", "after")):
                result = example[key][state]
                ax = fig.add_axes([.105 + .205 * col, bottom, .195, .245])
                plot_warehouse(scene, route=result["route"], ax=ax, image=noisy_image,
                               dimensions=False, crop=True)
                correct = result["expert"] == example["true_expert"]
                if correct:
                    caption = f"{result['route'].capitalize()} path restored"
                elif state == "after" and result["expert"] == example[key]["before"]["expert"]:
                    caption = "Unchanged"
                else:
                    caption = result["route"].capitalize() + (" path" if result["route"] == "direct" else "")
                ax.text(.5, -.09, caption, transform=ax.transAxes, ha="center", va="top",
                        fontsize=9.5, color=TEAL if correct else ORANGE,
                        fontweight="bold" if correct else "normal")
                if correct:
                    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False,
                                           edgecolor=TEAL, linewidth=3, clip_on=False, zorder=20))
                if row == 0:
                    ax.text(.5, 1.07, headers[col], transform=ax.transAxes, ha="center",
                            va="bottom", fontsize=10, fontweight="bold", color=INK)
            ax = fig.axes[-2]
            ax.text(-.06, .55, "M-CBE", transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=9, fontweight="bold", color=INK)
            ax.text(-.06, .53, label, transform=ax.transAxes, ha="right", va="top",
                    fontsize=9, fontweight="bold", color=INK)

    # b, c. Aggregate ground-truth interventions on both selector concepts.
    metrics = (("b", "Expert selection", "expert_accuracy", "Expert accuracy (%)", 100,
                [.6, .625, .38, .255]),
               ("c", "Task performance", "mse", "Task MSE", 1, [.6, .185, .38, .25]))
    for letter, title, metric, label, scale, box in metrics:
        panel_title(box[0] - .065, box[1] + box[3] + .04, letter, title)
        ax = fig.add_axes(box)
        for name in VARIANTS:
            stats = frame[frame["model_id"] == name].groupby("p_int")[metric].agg(["mean", "std"])
            # One row per seed: std is the sample SD (n - 1) across runs; 0 with one seed.
            mean, half = stats["mean"] * scale, BAND_SDS * stats["std"].fillna(0) * scale
            ax.fill_between(stats.index, mean - half, mean + half, color=STYLES[name]["color"],
                            alpha=.10, linewidth=0)
            ax.plot(stats.index, mean, markersize=5.5, label=DISPLAY_NAMES[name],
                    zorder=4 if name == "Sym-CBM-Logic" else 3, **STYLES[name])
        ax.set_xlabel("Intervention probability", fontsize=10)
        ax.set_ylabel(label, fontsize=10)
        ax.set_xlim(-.02, 1.02)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.tick_params(labelsize=9.5, length=3)
        ax.grid(axis="y", color="#E6E9EE", linewidth=.8)
        ax.spines[["top", "right"]].set_visible(False)
    # Two columns are filled top-down; this order gives rows original|CBM, CEM|Logic.
    handles = dict(zip(*reversed(ax.get_legend_handles_labels())))
    order = [DISPLAY_NAMES[n] for n in ("Sym", "Sym-CEM", "Sym-CBM", "Sym-CBM-Logic")]
    legend = fig.legend([handles[n] for n in order], order, loc="lower center", ncol=2,
                        bbox_to_anchor=(.79, .0), frameon=False, fontsize=9,
                        columnspacing=3.5, handlelength=3.2, labelspacing=.9)
    for text in legend.get_texts():
        text.set_color(INK)
        if text.get_text() == DISPLAY_NAMES["Sym-CBM-Logic"]:
            text.set_fontweight("bold")
    fig.savefig(path, dpi=200)
    plt.close(fig)


# %%
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(OUTPUT_DIR))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--steps", type=int, default=TRAIN_STEPS)
    parser.add_argument("--annealing-rate-multiplier", type=float, default=1.,
                        help="Scale of the selector temperature annealing rate (0.5 = slower).")
    parser.add_argument("--noise-std", type=float, default=NOISE_STD,
                        help="Gaussian pixel-noise std on test images (RGB in [0, 1]).")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="Load the saved model weights instead of training.")
    args = parser.parse_args(argv)
    if args.steps < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Steps must be positive and seeds distinct.")
    if not np.isfinite(args.noise_std) or args.noise_std < 0:
        parser.error("--noise-std must be finite and nonnegative.")
    if not np.isfinite(args.annealing_rate_multiplier) or args.annealing_rate_multiplier <= 0:
        parser.error("--annealing-rate-multiplier must be finite and positive.")
    probabilities = sorted(set(INTERVENTION_PROBABILITIES))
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
    test = splits[2]
    target = dataset.concepts[test]
    true_expert = true_expert_index(target)
    y = target["steps"].tensor.flatten()

    # Training settings must match the saved weights; evaluation settings may change.
    protocol = dict(
        dataset="warehouse", data_seed=DATA_SEED, split_seed=SPLIT_SEED,
        models=list(VARIANTS), expert_formulas=[str(f) for f in TRUE_FORMULAS],
        expert_concepts=EXPERT_CONCEPTS, selector_concepts=SELECTOR_CONCEPTS,
        steps=args.steps, batch_size=BATCH_SIZE,
        optimizer="Adam", learning_rate=TRAIN_LR,
        selector_temperature={"initial": 2.0, "final": 0.1, "schedule": "exponential",
                              "annealing_rate_multiplier": args.annealing_rate_multiplier},
        validation_every_steps=50, early_stopping_patience=EARLY_STOPPING_PATIENCE,
        checkpoint_selection="lowest validation loss",
    )
    path = args.output_dir / "protocol.json"
    if path.exists():
        previous = json.loads(path.read_text())
        changed = [key for key, value in protocol.items() if previous.get(key) != value]
        if changed:
            parser.error(f"Different configuration in {path} ({', '.join(changed)}); "
                         "choose another --output-dir.")
    elif args.evaluate_only:
        parser.error(f"Cannot evaluate without an existing protocol at {path}.")
    if args.evaluate_only:
        missing = [str(args.output_dir / f"seed_{s}" / f"{n}.pt") for s in args.seeds
                   for n in VARIANTS if not (args.output_dir / f"seed_{s}" / f"{n}.pt").is_file()]
        if missing:
            parser.error("Missing model weights: " + ", ".join(missing))
    else:
        path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"Split rows: {[len(i) for i in splits]}; seeds: {args.seeds}; "
          f"test noise std: {args.noise_std}", flush=True)

    rows, candidates, noisy_by_seed, logic_rules = [], [], {}, {}
    for seed in args.seeds:
        folder = args.output_dir / f"seed_{seed}"
        folder.mkdir(exist_ok=True)
        # Same noisy images and the same nested intervention masks for every model:
        # sample i is intervened at probability p iff u_i < p.
        noisy = add_noise(images[test], args.noise_std, 10_000 + seed)
        noisy_by_seed[seed] = noisy
        u = torch.rand(len(test), 1, generator=torch.Generator().manual_seed(seed))
        outputs = {}
        for name in VARIANTS:
            seed_everything(seed)
            # Only Sym trains the CNN; the others reuse its frozen embeddings.
            dataset.input_data = images if name == "Sym" else features
            dataset.embs_precomputed = name != "Sym"
            dm.setup()
            backbone = WarehouseEncoder(images.shape[1:]) if name == "Sym" else None
            model = make_model(name, dataset, backbone=backbone, steps=args.steps,
                               annealing_rate_multiplier=args.annealing_rate_multiplier)
            checkpoint = folder / f"{name}.pt"
            if args.evaluate_only:
                model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False))
            else:
                fit(model, dm, folder, name, args.steps)
                torch.save(model.state_dict(), checkpoint)
            model.eval()
            if name == "Sym":
                model.backbone.requires_grad_(False)
                dm.precompute_embeddings(model.backbone, cache=False)
                features = dataset.input_data
                x_embedded = encode(model.backbone, noisy)

            x = noisy if name == "Sym" else x_embedded
            with torch.no_grad():
                before = model(model.concept_names + ["selector"], input=x)
            for p in probabilities:
                after = intervene(model, x, target, u < p, before)
                prediction = after.value["steps"].tensor.flatten()
                rows.append(dict(
                    seed=seed, model=DISPLAY_NAMES[name], model_id=name, p_int=p,
                    n_intervened=int((u < p).sum()),
                    mse=float((prediction - y).square().mean()),
                    expert_accuracy=float((selected_expert(after) == true_expert).float().mean()),
                ))
            outputs[name] = dict(before=before, after=after)  # after = all samples (p = 1).
            if name == "Sym-CBM-Logic":
                logic_rules[seed] = {f"expert {k} ({ROUTES[k]})": str(v)
                                     for k, v in model.selector_rules().items()}
                print(f"seed {seed}, learned Logic rules: {logic_rules[seed]}", flush=True)
            print(f"seed {seed}, {DISPLAY_NAMES[name]}: MSE {rows[-len(probabilities)]['mse']:.3f} "
                  f"-> {rows[-1]['mse']:.3f}, expert accuracy "
                  f"{rows[-len(probabilities)]['expert_accuracy']:.3f} -> "
                  f"{rows[-1]['expert_accuracy']:.3f}", flush=True)
        candidates += example_candidates(seed, test, target, true_expert, outputs)

    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "interventions_per_seed.csv", index=False)
    summary = (frame[frame["p_int"].isin([0., 1.])]
               .groupby(["model_id", "p_int"])[["mse", "expert_accuracy"]]
               .agg(["mean", "std"]).reindex(list(VARIANTS), level=0))
    print("\nNo intervention (p=0) vs ground truth on both selector concepts (p=1), "
          f"mean and SD over {len(args.seeds)} seeds:\n{summary.round(3).to_string()}", flush=True)

    example = find_example(candidates)
    evaluation = dict(noise_std=args.noise_std, noise_seed="10000 + seed",
                      intervention_concepts=SELECTOR_CONCEPTS,
                      intervention_probabilities=probabilities,
                      true_rule="direct iff door_open AND NOT box_present",
                      logic_rules=logic_rules,
                      qualifying_examples=len(candidates), example=example)
    (args.output_dir / "example.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    if example is None:
        print("\nNo test sample where the direct path is correct, both selectors start on the "
              "detour and Logic restores the direct path.", flush=True)
    else:
        print(f"\nExample: seed {example['seed']}, test position {example['position']} "
              f"(dataset row {example['index']}), corrected {example['changed_concepts']}; "
              f"{len(candidates)} qualifying cases.", flush=True)
    dataset.input_data = images
    noisy_image = noisy_by_seed[example["seed"]][example["position"]] if example else None
    plot_figure(frame, example, dataset, noisy_image, args.output_dir / FIGURE_FILE)
    print(f"Results: {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
