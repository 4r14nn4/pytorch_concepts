"""Warehouse example: selections, formula distance and paired interventions."""

from importlib import import_module
import json
from pathlib import Path

import pytest
import torch

from torch_concepts import Annotations, AnnotatedTensor
from torch_concepts.nn import InferenceOutput


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "examples/high_level"))
    return import_module("13_interpretable_expert_selectors")


@pytest.mark.parametrize("expert_mode", ["fixed", "learned"])
@pytest.mark.parametrize("change", ["unchanged", "legacy", "legacy_threshold", "steps", "expert_concepts"])
def test_protocol_rename_reuses_compatible_runs_only(benchmark, tmp_path, monkeypatch, capsys, expert_mode, change):
    monkeypatch.setattr(benchmark, "DATA_ROOT", tmp_path / "data")

    def stop_before_training(*args, **kwargs):
        raise RuntimeError("protocol accepted")

    monkeypatch.setattr(benchmark, "make_costs", stop_before_training)
    argv = ["--output-dir", str(tmp_path / "results"), "--expert-mode", expert_mode,
            "--seeds", "0", "--steps", "1"]
    with pytest.raises(RuntimeError, match="protocol accepted"):
        benchmark.main(argv)
    path = tmp_path / "results" / expert_mode / "protocol.json"
    current = json.loads(path.read_text())
    previous = dict(current)
    if change.startswith("legacy"):
        previous["task_tolerance"] = previous.pop("concept_error_threshold")
        if change == "legacy_threshold":
            previous["task_tolerance"] += 1
    elif change == "steps":
        previous["steps"] += 1
    elif change == "expert_concepts":
        previous["expert_concepts"] = ["d"]
    path.write_text(json.dumps(previous), encoding="utf-8")
    original = path.read_bytes()
    checkpoint = path.parent / "seed_0" / "Sym.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"existing checkpoint")

    if change in ("unchanged", "legacy"):
        with pytest.raises(RuntimeError, match="protocol accepted"):
            benchmark.main(argv)
        assert json.loads(path.read_text()) == current
    else:
        with pytest.raises(SystemExit) as error:
            benchmark.main(argv)
        assert error.value.code == 2
        assert path.read_bytes() == original
        changed_key = "concept_error_threshold" if change == "legacy_threshold" else change
        assert changed_key in capsys.readouterr().err
    assert checkpoint.read_bytes() == b"existing checkpoint"


def test_intervention_scene_prefers_repairs_in_all_new_architectures(benchmark):
    wrong_to_correct = dict(before_correct=False, after_correct=True, eligible=True)
    already_correct = dict(before_correct=True, after_correct=True, eligible=False)
    baseline_only = {name: dict(already_correct) for name in benchmark.VARIANTS}
    baseline_only["Sym"] = dict(wrong_to_correct)
    partial = {name: dict(already_correct) for name in benchmark.VARIANTS}
    partial["Sym-CBM"] = dict(wrong_to_correct)
    all_new = {name: dict(wrong_to_correct) for name in benchmark.VARIANTS if name != "Sym"}
    cases = {(0, .5, 0): baseline_only, (0, .5, 1): partial,
             (1, .75, 2): all_new, (1, 1., 2): all_new}
    case, repaired = benchmark.choose_intervention_case(cases)
    assert case == (1, .75, 2)
    assert set(repaired) == set(benchmark.VARIANTS) - {"Sym"}


def test_intervention_scene_accepts_existing_errors_that_are_repaired(benchmark):
    cases = {(0, .5, 0): {
        "Sym-CBM": dict(before_correct=False, after_correct=True, eligible=False),
    }}
    assert benchmark.choose_intervention_case(cases) == ((0, .5, 0), ["Sym-CBM"])


@pytest.mark.parametrize("before_correct,after_correct", [(True, True), (False, False), (True, False)])
def test_intervention_scene_requires_an_actual_new_architecture_repair(benchmark, before_correct, after_correct):
    cases = {(0, .5, 0): {
        "Sym": dict(before_correct=False, after_correct=True, eligible=True),
        "Sym-CBM": dict(before_correct=before_correct, after_correct=after_correct, eligible=False),
    }}
    assert benchmark.choose_intervention_case(cases) is None


@pytest.mark.parametrize("selection", ["all", "ALL", None, ["d", "h", "door_open", "box_present"]])
def test_all_concepts_are_explicit(benchmark, selection):
    assert set(benchmark.selected_names(selection)) == set(benchmark.CONCEPT_NAMES)


@pytest.mark.parametrize("selection", [[], "d", ["steps"], ["d", "d"]])
def test_invalid_selections(benchmark, selection):
    with pytest.raises(ValueError):
        benchmark.selected_names(selection)


def test_real_mild_blur_and_geometry_holdout(benchmark, tmp_path):
    dataset = benchmark.WarehouseDataset(root=tmp_path, repeats=1)
    splits = benchmark.split_geometries(dataset)
    groups = [set(dataset.group_ids[idx].tolist()) for idx in splits]
    assert all(not groups[i] & groups[j] for i in range(3) for j in range(i))
    image = dataset.input_data[:1]
    torch.testing.assert_close(benchmark.blur_images(image, 0.), image, rtol=0, atol=0)
    blurred = benchmark.blur_images(image, .75)
    assert blurred.shape == image.shape and not torch.equal(image, blurred)
    assert 0 <= blurred.min() <= blurred.max() <= 1


def test_ted_known_edits_and_numeric_tolerance(benchmark):
    node_weight, rename_cost = benchmark.make_costs(weight_num_leaf=.3)

    def ted(first, second):
        return benchmark.ted_weighted(
            benchmark.sympy_to_tree(benchmark.sympy.sympify(first)),
            benchmark.sympy_to_tree(benchmark.sympy.sympify(second)),
            node_weight, rename_cost,
        )
    assert ted("d + 2*h", "2*h + d") == 0
    assert ted("d + 2*h", "d + 2.0001*h") == 0
    assert ted("d + 2*h", "d + 3*h") == pytest.approx(1 / 3)
    assert ted("d", "h") == 1
    assert ted("d", "d + 2*h") == pytest.approx(5.6)
    assert ted("d", "d + 0.00001*h") > 0
    assert benchmark.average_where(torch.ones(2), torch.zeros(2, dtype=torch.bool)) is None


def test_regression_errors_are_independent_of_expert_accuracy(benchmark):
    truth, clean, before, after = intervention_case()
    true_expert = torch.tensor([0, 1, 0, 1])
    before.params["value"].tensor[:, 0] = torch.tensor([6.25, 12.5, 5.5, 11.75])
    before.params["logits"].tensor.copy_(torch.eye(2)[true_expert])
    row, _, _ = benchmark.intervention_metrics(
        clean, before, after, truth, true_expert, [],
    )
    assert row["mae"] == .375
    assert row["mse"] == .15625
    assert row["expert_accuracy"] == 1.


def intervention_case():
    truth = AnnotatedTensor(
        torch.tensor([[1., 0., 6.], [1., 1., 12.], [1., 0., 6.], [1., 1., 12.]]),
        Annotations(labels=["door_open", "box_present", "steps"],
                    cardinalities=[1] * 3, types=["binary", "binary", "continuous"]),
    )
    concepts = {"door_open": torch.tensor([[0.], [1.], [0.], [1.]]),
                "box_present": truth["box_present"].tensor}
    def result(experts, predictions):
        return InferenceOutput(
            params={
                "value": AnnotatedTensor(torch.tensor(predictions)[:, None],
                                         truth.annotations.subset(["steps"])),
                "logits": AnnotatedTensor(torch.eye(2)[experts], Annotations(
                    labels=["selector"], cardinalities=[2], types=["categorical"])),
            },
            samples=AnnotatedTensor(torch.cat(list(concepts.values()), -1),
                                    truth.annotations.subset(list(concepts))),
        )
    clean = result([0, 1, 1, 1], [6., 12., 12., 12.])
    before = result([1, 1, 1, 1], [12., 12., 12., 12.])
    after = result([0, 0, 1, 1], [6., 6., 12., 12.])
    return truth, clean, before, after


def test_repair_denominators_exclude_existing_errors_and_report_harm(benchmark):
    truth, clean, before, after = intervention_case()
    row, eligible, errors = benchmark.intervention_metrics(
        clean, before, after, truth, torch.tensor([0, 1, 0, 1]), ["door_open"],
    )
    assert eligible.tolist() == [True, False, False, False]
    assert errors.tolist() == [True, False, True, False]
    assert row["n_route_eligible"] == row["n_route_repaired"] == 1
    assert row["route_repair"] == 1.
    assert row["route_harm"] == .5
    assert row["mae"] == row["mae_after"] == 3.
    assert row["mse"] == row["mse_after"] == 18.


def test_empty_repair_denominator_is_undefined(benchmark):
    truth, _, before, after = intervention_case()
    row, _, _ = benchmark.intervention_metrics(
        before, before, after, truth, torch.tensor([0, 1, 0, 1]), [],
    )
    assert row["route_repair"] is None
    assert row["n_route_eligible"] == 0


@pytest.mark.parametrize("expert_concepts,selector_concepts,name", [
    (experts, selectors, name)
    for experts, selectors, names in [
        (["d", "h"], ["door_open", "box_present"],
         ["Sym", "Sym-CBM", "Sym-CEM", "Sym-CBM-Residual", "Sym-CBM-Logic"]),
        ("all", "all", ["Sym", "Sym-CBM", "Sym-CEM", "Sym-CBM-Residual"]),
    ] for name in names
])
def test_symbolic_export_preserves_predictions_and_explanations(
        benchmark, tmp_path, expert_concepts, selector_concepts, name):
    dataset = benchmark.WarehouseDataset(root=tmp_path, d_range=(6, 6), h_range=(3, 3), repeats=1)
    model = benchmark.make_model(name, dataset, expert_concepts, selector_concepts, expert_mode="learned").eval()
    assert set(model.expert_input_names) == set(benchmark.selected_names(expert_concepts))
    features = torch.randn(4, 64)
    query = model.concept_names + ["selector"]
    before = model(query, input=features)
    expressions = benchmark.symbolic_experts(model)
    after = model(query, input=features)
    torch.testing.assert_close(before.value["steps"].tensor, after.value["steps"].tensor)
    routes = benchmark.match_routes(model, dataset)
    assert set(routes.values()) == {"direct", "detour"}
    trace = benchmark.sample_trace(model, after, 0, dataset.concepts[:1], expressions, routes)
    if name == "Sym":
        assert trace["explanation"].startswith("Not available")
    else:
        assert trace["explanation"]
    expert = int(after.logits["selector"].tensor[0].argmax())
    values = {n: float(after.samples[n].tensor[0, 0]) for n in model.expert_input_names}
    assert float(after.value["steps"].tensor[0, 0]) == pytest.approx(float(expressions[expert][0].subs(values)), abs=1e-5)


def test_all_concepts_does_not_silently_filter_the_logic_inputs(benchmark, tmp_path):
    dataset = benchmark.WarehouseDataset(root=tmp_path, repeats=1)
    with pytest.raises(ValueError, match="binary selector concepts"):
        benchmark.make_model("Sym-CBM-Logic", dataset, selector_concepts="all")
    model = benchmark.make_model("Sym-CBM-Logic", dataset, expert_concepts="all")
    assert set(model.expert_input_names) == set(benchmark.CONCEPT_NAMES)


@pytest.mark.parametrize("name", ["Sym-CBM", "Sym-CBM-Residual", "Sym-CEM"])
def test_selector_explanation_reports_learned_weights(benchmark, tmp_path, name):
    dataset = benchmark.WarehouseDataset(root=tmp_path, d_range=(6, 6), h_range=(3, 3), repeats=1)
    model = benchmark.make_model(name, dataset).eval()
    head = model.pgm.factors["selector"].parametrization["logits"]
    linear = head.concept_head.predictor if name == "Sym-CBM-Residual" else head.predictor
    weights = torch.tensor([[1., -2.], [3., 4.]])
    with torch.no_grad():
        if name == "Sym-CEM":
            linear.weight.copy_(weights.unsqueeze(-1).expand(2, 2, model.embedding_size).reshape(2, -1))
        else:
            linear.weight.copy_(weights)
        linear.bias.copy_(torch.tensor([.5, -.25]))
    explanation = benchmark.gate_explanation(model, 0)
    if name == "Sym-CEM":
        assert "Embedding weight L2 norms (unsigned)" in explanation
        assert "E0: door_open: +2.83, box_present: +5.66; bias +0.50" in explanation
        assert "E1: door_open: +8.49, box_present: +11.31; bias -0.25" in explanation
    else:
        assert "E0: door_open: +1.00, box_present: -2.00; bias +0.50" in explanation
        assert "E1: door_open: +3.00, box_present: +4.00; bias -0.25" in explanation
    assert ("image residual" in explanation) == (name == "Sym-CBM-Residual")


def test_latent_gate_stays_fixed_when_expert_inputs_are_corrected(benchmark, tmp_path):
    dataset = benchmark.WarehouseDataset(root=tmp_path, d_range=(6, 6), h_range=(3, 3), repeats=1)
    model = benchmark.make_model("Sym", dataset, expert_concepts="all", expert_mode="learned").eval()
    with torch.no_grad():
        for expert in next(iter(model.experts().values())).experts:
            expert.weight.zero_()
            expert.bias.zero_()
            expert.weight[:, model.expert_input_names.index("door_open")] = 4.
            expert.weight[:, model.expert_input_names.index("box_present")] = 2.
    features = torch.zeros(4, 64)
    query = model.concept_names + ["selector"]
    before = model(query, input=features)
    evidence = {n: dataset.concepts[n].tensor for n in ["door_open", "box_present"]}
    after = model([n for n in query if n not in evidence], input=features, evidence=dict(evidence))
    torch.testing.assert_close(before.logits["selector"].tensor, after.logits["selector"].tensor, rtol=0, atol=0)
    assert not torch.equal(before.value["steps"].tensor, after.value["steps"].tensor)


@pytest.mark.parametrize("name", ["Sym", "Sym-CBM", "Sym-CEM", "Sym-CBM-Residual", "Sym-CBM-Logic"])
@pytest.mark.parametrize("expert_mode", ["learned", "fixed"])
def test_native_teacher_forcing_does_not_leak_the_task_target(benchmark, tmp_path, name, expert_mode):
    dataset = benchmark.WarehouseDataset(root=tmp_path, d_range=(6, 6), h_range=(3, 3), repeats=1)
    model = benchmark.make_model(name, dataset, expert_mode=expert_mode).train()
    assert model.train_inference.p_int == 1.
    features = torch.randn(4, 64)
    query = model.fully_observed_query(dataset.concepts)
    query["selector"] = None
    torch.manual_seed(17)
    first = model(query, input=features)
    changed = dict(query)
    for task in model._tasks:
        changed[task.name] = changed[task.name] + 100
    torch.manual_seed(17)
    second = model(changed, input=features)
    torch.testing.assert_close(first.value["steps"].tensor, second.value["steps"].tensor)
    torch.testing.assert_close(first.logits["selector"].tensor, second.logits["selector"].tensor)
    target = dataset.concepts["steps"].tensor
    assert not torch.equal(first.value["steps"].tensor, target)
    loss = (first.value["steps"].tensor - target).square().mean()
    loss.backward()
    head = model.pgm.factors["selector"].parametrization["logits"]
    assert sum(p.grad.abs().sum() for p in head.parameters() if p.grad is not None) > 0


@pytest.mark.parametrize("name", ["Sym", "Sym-CBM", "Sym-CEM", "Sym-CBM-Residual", "Sym-CBM-Logic"])
@pytest.mark.parametrize("expert_concepts", [["d", "h"], "all"])
def test_fixed_equations_remain_exact_while_selector_trains(benchmark, tmp_path, name, expert_concepts):
    dataset = benchmark.WarehouseDataset(root=tmp_path, d_range=(6, 6), h_range=(3, 3), repeats=1)
    torch.manual_seed(0)
    model = benchmark.make_model(name, dataset, expert_concepts=expert_concepts, expert_mode="fixed").train()
    mixture = next(iter(model.experts().values()))
    assert model.is_symbolic
    assert not any(p.requires_grad for p in mixture.parameters())
    assert benchmark.match_routes(model, dataset) == {0: "direct", 1: "detour"}
    expected = torch.stack([dataset.concepts["d"].tensor,
                            dataset.concepts["d"].tensor + 2 * dataset.concepts["h"].tensor], 1)
    inputs = dataset.concepts[model.expert_input_names].tensor
    original = {key: value.clone() for key, value in mixture.state_dict().items()}
    head = model.pgm.factors["selector"].parametrization["logits"]
    head_before = {key: value.clone() for key, value in head.state_dict().items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    features = torch.randn(4, 64)
    query = model.fully_observed_query(dataset.concepts)
    query["selector"] = None
    for _ in range(3):
        optimizer.zero_grad()
        out = model(query, input=features)
        loss = (out.value["steps"].tensor - dataset.concepts["steps"].tensor).square().mean()
        loss.backward()
        optimizer.step()
    assert any(not torch.equal(value, head_before[key]) for key, value in head.state_dict().items())
    for key, value in mixture.state_dict().items():
        torch.testing.assert_close(value, original[key], rtol=0, atol=0)
    assert all(p.grad is None for p in mixture.parameters())
    torch.testing.assert_close(torch.stack([e(inputs) for e in mixture.experts], 1), expected, rtol=0, atol=0)
    expressions = benchmark.symbolic_experts(model)
    assert not any(p.requires_grad for p in mixture.parameters())  # Export also preserves freezing.
    for expression, truth in zip(expressions, benchmark.TRUE_FORMULAS):
        assert benchmark.ted_weighted(
            benchmark.sympy_to_tree(expression[0]), benchmark.sympy_to_tree(truth),
            *benchmark.make_costs(weight_num_leaf=.3),
        ) == 0
    restored = benchmark.make_model(name, dataset, expert_concepts=expert_concepts, expert_mode="fixed").eval()
    restored.load_state_dict(model.state_dict())
    model.eval()
    query = model.concept_names + ["selector"]
    before = model(query, input=features)
    after = restored(query, input=features)
    torch.testing.assert_close(before.value["steps"].tensor, after.value["steps"].tensor, rtol=0, atol=0)
    trace = benchmark.sample_trace(model, before, 0, dataset.concepts[:1], expressions,
                                   {0: "direct", 1: "detour"})
    assert trace["explanation"]


@pytest.mark.parametrize("expert_concepts", [["d"], ["h"], ["door_open", "box_present"]])
def test_fixed_equations_require_their_named_inputs(benchmark, tmp_path, expert_concepts):
    dataset = benchmark.WarehouseDataset(root=tmp_path, repeats=1)
    with pytest.raises(ValueError, match="Fixed equations require expert concepts"):
        benchmark.make_model("Sym-CBM", dataset, expert_concepts=expert_concepts, expert_mode="fixed")


def test_invalid_expert_mode(benchmark, tmp_path):
    dataset = benchmark.WarehouseDataset(root=tmp_path, repeats=1)
    with pytest.raises(ValueError, match="EXPERT_MODE"):
        benchmark.make_model("Sym-CBM", dataset, expert_mode="finetuned")


@pytest.mark.parametrize("weight", [-1., float("nan"), float("inf")])
def test_experiment_penalty_weight_is_finite_and_nonnegative(benchmark, tmp_path, weight):
    dataset = benchmark.WarehouseDataset(root=tmp_path, repeats=1)
    with pytest.raises(ValueError, match="residual_orthogonality_weight"):
        benchmark.make_model("Sym-CBM-Residual", dataset, residual_orthogonality_weight=weight)


@pytest.mark.parametrize("step", ["train", "val", "test"])
@pytest.mark.parametrize("expert_mode", ["fixed", "learned"])
def test_example_explicitly_adds_residual_penalty_once(benchmark, tmp_path, monkeypatch, step, expert_mode):
    dataset = benchmark.WarehouseDataset(root=tmp_path, d_range=(6, 6), h_range=(3, 3), repeats=1)
    torch.manual_seed(13)
    dataset.input_data = torch.randn(len(dataset), 64)
    dataset.embs_precomputed = True
    model = benchmark.make_model("Sym-CBM-Residual", dataset, expert_mode=expert_mode,
                                 residual_orthogonality_weight=.3)
    assert isinstance(model.loss, benchmark.CompositeLoss)
    assert model.loss.term_names == ["supervised", "residual_orthogonality"]
    assert not hasattr(model, "residual_orthogonality_weight")
    assert not hasattr(model, "residual_orthogonality_loss")
    model.train(step == "train")
    logged = {}
    monkeypatch.setattr(model, "log", lambda name, value, **kwargs: logged.update({name: value}))
    batch = dataset.collate([dataset[i] for i in range(len(dataset))])
    torch.manual_seed(19)
    total = model.shared_step(batch, step)
    penalty = model.loss.terms[1](None, None, model)
    first_logged = dict(logged)
    model.loss.weights[1] = 0.
    torch.manual_seed(19)
    unregularized = model.shared_step(batch, step)
    expected_penalty = .3 * penalty if step == "train" else torch.zeros_like(penalty)
    torch.testing.assert_close(total, unregularized + expected_penalty)
    torch.testing.assert_close(first_logged[f"{step}_residual_orthogonality_loss"], expected_penalty)


def test_example_zero_penalty_weight_uses_only_the_base_loss(benchmark, tmp_path, monkeypatch):
    dataset = benchmark.WarehouseDataset(root=tmp_path, d_range=(6, 6), h_range=(3, 3), repeats=1)
    dataset.input_data = torch.randn(len(dataset), 64)
    dataset.embs_precomputed = True
    model = benchmark.make_model("Sym-CBM-Residual", dataset, residual_orthogonality_weight=0.)
    assert isinstance(model.loss, benchmark.WeightedConceptLoss)
    monkeypatch.setattr(model, "log", lambda *args, **kwargs: None)
    def unexpected_penalty(*args, **kwargs):
        pytest.fail("A disabled penalty must not be evaluated.")
    monkeypatch.setattr(benchmark.ResidualOrthogonalityLoss, "forward", unexpected_penalty)
    batch = dataset.collate([dataset[i] for i in range(len(dataset))])
    assert torch.isfinite(model.shared_step(batch, "train"))


@pytest.mark.parametrize("name", ["Sym", "Sym-CBM", "Sym-CEM", "Sym-CBM-Residual", "Sym-CBM-Logic"])
@pytest.mark.parametrize("expert_mode", ["learned", "fixed"])
def test_sym_variants_accept_an_image_backbone(benchmark, tmp_path, name, expert_mode):
    dataset = benchmark.WarehouseDataset(root=tmp_path, d_range=(6, 6), h_range=(3, 3), repeats=1)
    images = dataset.input_data
    encoder = benchmark.WarehouseEncoder(images.shape[1:])
    model = benchmark.make_model(name, dataset, expert_mode=expert_mode, backbone=encoder).eval()
    assert model.backbone is encoder
    assert tuple(model.input_size) == images.shape[1:]
    with torch.no_grad():
        latent = model(["latent"], input=images).value["latent"].tensor
    torch.testing.assert_close(latent, benchmark.encode(encoder, images), rtol=0, atol=0)
    expressions = benchmark.symbolic_experts(model)
    predictions = model(model.concept_names + ["selector"], input=images)
    trace = benchmark.sample_trace(model, predictions, 0, dataset.concepts[:1], expressions,
                                   benchmark.match_routes(model, dataset))
    assert trace["explanation"]


@pytest.mark.parametrize("expert_mode", ["learned", "fixed"])
def test_first_sym_trains_encoder_then_shares_frozen_embeddings(benchmark, tmp_path, expert_mode):
    dataset = benchmark.WarehouseDataset(root=tmp_path, d_range=(6, 6), h_range=(3, 3), repeats=1)
    images = dataset.input_data
    torch.manual_seed(0)
    first = benchmark.make_model("Sym", dataset, expert_mode=expert_mode,
                                  backbone=benchmark.WarehouseEncoder(images.shape[1:])).train()
    initial = {key: value.clone() for key, value in first.backbone.state_dict().items()}
    query = first.fully_observed_query(dataset.concepts)
    query["selector"] = None
    optimizer = torch.optim.Adam(first.parameters(), lr=.001)
    for _ in range(3):
        optimizer.zero_grad()
        out = first(query, input=images)
        loss = (out.value["steps"].tensor - dataset.concepts["steps"].tensor).square().mean()
        loss.backward()
        optimizer.step()
    assert any(not torch.equal(value, initial[key]) for key, value in first.backbone.state_dict().items())
    first.eval()
    first.backbone.requires_grad_(False)
    features = benchmark.encode(first.backbone, images)
    blurred = benchmark.encode(first.backbone, benchmark.blur_images(images, .75))
    assert not features.requires_grad and not blurred.requires_grad
    assert not torch.equal(features, blurred)
    frozen = {key: value.clone() for key, value in first.backbone.state_dict().items()}
    with torch.no_grad():
        latent = first(["latent"], input=images).value["latent"].tensor
    torch.testing.assert_close(latent, features, rtol=0, atol=0)
    dataset.input_data = features
    dataset.embs_precomputed = True
    for name in list(benchmark.VARIANTS)[1:]:
        model = benchmark.make_model(name, dataset, expert_mode=expert_mode).train()
        assert isinstance(model.backbone, torch.nn.Identity)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        out = model(query, input=features)
        loss = (out.value["steps"].tensor - dataset.concepts["steps"].tensor).square().mean()
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            shared = model(["latent"], input=features).value["latent"].tensor
        torch.testing.assert_close(shared, latent, rtol=0, atol=0)
    assert not first.backbone.training
    assert not any(p.requires_grad for p in first.backbone.parameters())
    for key, value in first.backbone.state_dict().items():
        torch.testing.assert_close(value, frozen[key], rtol=0, atol=0)
    torch.testing.assert_close(benchmark.encode(first.backbone, images), features, rtol=0, atol=0)
