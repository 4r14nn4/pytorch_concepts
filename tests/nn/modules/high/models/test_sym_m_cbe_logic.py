"""Logical explanations describe the executed gate, including its else branch."""

from itertools import product
import pytest
import torch
from torch_concepts import Annotations
from torch_concepts.nn import SymbolicMixtureOfConceptBottleneckExpertsLogic


def annotations():
    return Annotations(labels=["d", "door", "crate", "y"], cardinalities=[1] * 4,
                       types=["continuous", "binary", "binary", "continuous"])


@pytest.mark.parametrize("plate", [True, False])
@pytest.mark.parametrize("n_rules", [1, 2])
def test_logic_gradients_and_faithful_rules(plate, n_rules):
    model = SymbolicMixtureOfConceptBottleneckExpertsLogic(
        input_size=4, annotations=annotations(), task_names=["y"], plate=plate,
        expert_concept_names=["d"], selector_concept_names=["door", "crate"], n_logic_rules=n_rules,
    )
    out = model(["y"], input=torch.randn(16, 4))
    out.samples["y"].square().mean().backward()
    head = model.pgm.factors["selector"].parametrization["logits"]
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    assert sum(p.grad.abs().sum() for p in head.parameters()) > 0
    model.eval()
    rules = model.selector_rules()
    for door, crate in product((0, 1), repeat=2):
        evidence = {"door": torch.tensor([[float(door)]]), "crate": torch.tensor([[float(crate)]])}
        a = model(["selector"], input=torch.zeros(1, 4), evidence=dict(evidence))
        b = model(["selector"], input=torch.ones(1, 4), evidence=dict(evidence))
        torch.testing.assert_close(a.logits["selector"], b.logits["selector"], rtol=0, atol=0)
        chosen = int(a.logits["selector"].tensor.argmax(-1))
        substitutions = {symbol: bool(door if str(symbol) == "door" else crate)
                         for rule in rules.values() for symbol in rule.free_symbols}
        assert bool(rules[chosen].subs(substitutions))
        assert not bool(rules[1 - chosen].subs(substitutions))


def test_positive_and_negated_roles_are_executable():
    model = SymbolicMixtureOfConceptBottleneckExpertsLogic(
        input_size=4, annotations=annotations(), task_names=["y"], selector_concept_names=["door", "crate"],
    ).eval()
    decoder = model.pgm.factors["selector"].parametrization["logits"].memory.decoder[0]
    with torch.no_grad():
        decoder.weight.zero_()
        decoder.bias.copy_(torch.tensor([10., -10., -10., -10., 10., -10.]))
    assert str(model.selector_rules()[0]) == "door & ~crate"
    out = model(["selector"], input=torch.randn(2, 4),
                evidence={"door": torch.ones(2, 1), "crate": torch.tensor([[0.], [1.]])})
    assert out.logits["selector"].tensor.argmax(-1).tolist() == [0, 1]


@pytest.mark.parametrize("kwargs", [dict(n_experts=3, selector_concept_names=["door"]),
                                    dict(selector_concept_names=["d"]), dict(n_logic_rules=0),
                                    dict(logic_strength=float("nan")), dict(logic_strength=0.)])
def test_invalid_logical_gate(kwargs):
    with pytest.raises(ValueError):
        SymbolicMixtureOfConceptBottleneckExpertsLogic(input_size=4, annotations=annotations(),
                                                    task_names=["y"], **kwargs)


@pytest.mark.parametrize("batch_shape", [(), (4,), (2, 3)])
def test_soft_dnf_truth_and_concept_gradients(batch_shape, monkeypatch):
    model = SymbolicMixtureOfConceptBottleneckExpertsLogic(
        input_size=4, annotations=annotations(), task_names=["y"],
        selector_concept_names=["door", "crate"], n_logic_rules=2,
    )
    head = model.pgm.factors["selector"].parametrization["logits"]
    roles = torch.tensor([[
        [[.6, .3, .1], [.2, .5, .3]],
        [[.1, .7, .2], [.4, .2, .4]],
    ]], requires_grad=True)
    monkeypatch.setattr(head.memory, "forward", lambda: roles)
    concepts = torch.tensor([.2, .7]).expand(*batch_shape, 2).clone().requires_grad_()
    logits = head(concepts)
    # The two clauses have satisfaction .2714 and .5772; their OR is .69194792.
    expected = torch.tensor([.76779168, -.76779168]).expand(*batch_shape, 2)
    torch.testing.assert_close(logits, expected)
    logits[..., 0].sum().backward()
    expected_grad = torch.tensor([-.9946512, .2212608]).expand_as(concepts)
    torch.testing.assert_close(concepts.grad, expected_grad)
    assert torch.isfinite(roles.grad).all() and roles.grad.abs().sum() > 0
