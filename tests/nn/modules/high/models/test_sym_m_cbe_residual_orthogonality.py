"""Contracts of the residual penalty defined in the warehouse experiment."""

from importlib import import_module
from pathlib import Path

import pytest
import torch
from torch import nn

from torch_concepts import Annotations
from torch_concepts.data.base import ConceptDataset
from torch_concepts.nn import (
    CompositeLoss, WeightedConceptLoss,
    SymbolicMixtureOfConceptBottleneckExperts,
    SymbolicMixtureOfConceptBottleneckExpertsResidualCBM,
)


@pytest.fixture
def residual_loss(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[5] / "examples/high_level"))
    return import_module("13_interpretable_expert_selectors").ResidualOrthogonalityLoss()


def _annotations():
    return Annotations(
        labels=["c1", "c2", "y"], cardinalities=[1, 1, 1], types=["continuous"] * 3,
    )


def _linear_residual_model(**kwargs):
    model = SymbolicMixtureOfConceptBottleneckExpertsResidualCBM(
        input_size=4, annotations=_annotations(), task_names="y", n_experts=3,
        residual_hidden_layers=0, **kwargs,
    )
    head = model.pgm.factors["selector"].parametrization["logits"].residual_head
    with torch.no_grad():
        head.weight.copy_(torch.eye(3, 4))
        head.bias.zero_()
    return model


def _concepts_and_residual():
    concepts = torch.tensor([[-1., -1.], [1., -1.], [-1., 1.], [1., 1.]])
    independent = concepts[:, 0] * concepts[:, 1]
    residual = torch.stack([concepts[:, 0], independent, 2 * concepts[:, 1] + 3], dim=-1)
    return concepts, residual


def _penalty(model, concepts, residual, criterion):
    x = torch.cat([residual, torch.zeros_like(residual[:, :1])], dim=-1)
    model(["selector"], input=x, evidence={"concepts": concepts})
    return criterion(None, None, model)


def test_cross_covariance_matches_hand_computation_for_unequal_dimensions(residual_loss):
    model = _linear_residual_model()
    concepts, residual = _concepts_and_residual()
    concepts.requires_grad_()
    residual.requires_grad_()
    loss = _penalty(model, concepts, residual, residual_loss)
    # Centered cross-covariance is [[4, 0, 0], [0, 0, 8]] / 3.
    torch.testing.assert_close(loss, torch.tensor(80 / 9))
    loss.backward()
    assert torch.isfinite(concepts.grad).all() and concepts.grad.abs().sum() > 0
    assert torch.isfinite(residual.grad).all() and residual.grad.abs().sum() > 0


def test_penalty_is_invariant_to_constant_offsets(residual_loss):
    model = _linear_residual_model()
    concepts, residual = _concepts_and_residual()
    first = _penalty(model, concepts, residual, residual_loss)
    shifted = _penalty(model, concepts + 10, residual - 20, residual_loss)
    torch.testing.assert_close(shifted, first)


def test_uncorrelated_nonconstant_residual_has_zero_penalty_and_replaces_previous_batch(residual_loss):
    model = _linear_residual_model()
    concepts, residual = _concepts_and_residual()
    assert _penalty(model, concepts, residual, residual_loss) > 0
    independent = concepts[:, 0] * concepts[:, 1]
    independent = torch.stack([independent, 2 * independent, -3 * independent], dim=-1)
    assert independent.std() > 0
    torch.testing.assert_close(_penalty(model, concepts, independent, residual_loss), torch.tensor(0.))


@pytest.mark.parametrize("constant", ["concepts", "residual"])
def test_constant_features_have_finite_zero_penalty(constant, residual_loss):
    model = _linear_residual_model()
    concepts, residual = _concepts_and_residual()
    if constant == "concepts":
        concepts.fill_(2.)
    else:
        residual.fill_(2.)
    residual.requires_grad_()
    loss = _penalty(model, concepts, residual, residual_loss)
    torch.testing.assert_close(loss, torch.tensor(0.))
    loss.backward()
    assert torch.isfinite(residual.grad).all()


@pytest.mark.parametrize("disabled", [False, True])
def test_single_sample_and_disabled_residual_have_zero_penalty(disabled, residual_loss):
    model = _linear_residual_model(residual_weight=0. if disabled else 1.)
    concepts, residual = _concepts_and_residual()
    if not disabled:
        concepts, residual = concepts[:1], residual[:1]
    residual.requires_grad_()
    loss = _penalty(model, concepts, residual, residual_loss)
    torch.testing.assert_close(loss, torch.tensor(0.))
    loss.backward()
    assert torch.isfinite(residual.grad).all()


def test_penalty_requires_a_forward_through_the_selector(residual_loss):
    model = _linear_residual_model()
    with pytest.raises(RuntimeError, match="forward pass"):
        residual_loss(None, None, model)


def test_optimizing_the_penalty_reduces_linear_concept_leakage(residual_loss):
    model = _linear_residual_model()
    concepts, residual = _concepts_and_residual()
    head = model.pgm.factors["selector"].parametrization["logits"].residual_head
    optimizer = torch.optim.SGD(head.parameters(), lr=0.05)
    initial = _penalty(model, concepts, residual, residual_loss).item()
    for _ in range(25):
        optimizer.zero_grad()
        loss = _penalty(model, concepts, residual, residual_loss)
        loss.backward()
        optimizer.step()
    assert _penalty(model, concepts, residual, residual_loss).item() < 0.01 * initial


@pytest.mark.parametrize("step", ["train", "val", "test"])
def test_lightning_does_not_add_residual_penalty_and_keeps_entropy(step, monkeypatch):
    torch.manual_seed(13)
    model = SymbolicMixtureOfConceptBottleneckExpertsResidualCBM(
        input_size=4, annotations=_annotations(), task_names="y", lightning=True,
        selector_entropy_weight=0.02,
        loss=WeightedConceptLoss(concept_weight=1., task_weight=1.,
                                 task_names=["y"], continuous=nn.MSELoss()),
    )
    assert not hasattr(model, "residual_orthogonality_weight")
    assert not hasattr(model, "residual_orthogonality_loss")
    model.train(step == "train")
    logged = {}
    monkeypatch.setattr(model, "log", lambda name, value, **kwargs: logged.update({name: value}))
    x = torch.randn(8, 4)
    dataset = ConceptDataset(input_data=x, concepts=x[:, :3], annotations=_annotations())
    batch = dataset.collate([dataset[i] for i in range(len(dataset))])
    torch.manual_seed(19)
    total = model.shared_step(batch, step)
    torch.manual_seed(19)
    expected = SymbolicMixtureOfConceptBottleneckExperts.shared_step(model, batch, step)
    torch.testing.assert_close(total, expected)
    assert not any("residual_orthogonality" in name for name in logged)


@pytest.mark.parametrize("lightning", [False, True])
def test_explicit_composition_adds_penalty_and_its_gradient_once(lightning, residual_loss):
    torch.manual_seed(13)
    base = WeightedConceptLoss(concept_weight=1., task_weight=1.,
                               task_names=["y"], continuous=nn.MSELoss())
    criterion = CompositeLoss([base, residual_loss], weights=[1., .3])
    model = SymbolicMixtureOfConceptBottleneckExpertsResidualCBM(
        input_size=4, annotations=_annotations(), task_names="y",
        residual_hidden_layers=0, lightning=lightning,
        **({"loss": criterion} if lightning else {}),
    ).train()
    x = torch.randn(8, 4)
    dataset = ConceptDataset(input_data=x, concepts=x[:, :3], annotations=_annotations())
    out = model(model.concept_names, input=x)
    supervised = base(out, dataset.concepts, model)
    penalty = residual_loss(out, dataset.concepts, model)
    total = criterion(out, dataset.concepts, model)
    torch.testing.assert_close(total, supervised + .3 * penalty)
    head = model.pgm.factors["selector"].parametrization["logits"].residual_head
    base_grad = torch.autograd.grad(supervised, head.weight, retain_graph=True)[0]
    penalty_grad = torch.autograd.grad(penalty, head.weight, retain_graph=True)[0]
    assert penalty_grad.abs().sum() > 0
    total.backward()
    torch.testing.assert_close(head.weight.grad, base_grad + .3 * penalty_grad)
