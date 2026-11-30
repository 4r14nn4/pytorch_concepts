"""Disjoint inputs must remain disjoint through plates and symbolic stages."""

import sys
from types import SimpleNamespace

import pytest
import sympy
import torch

from torch_concepts import Annotations
from torch_concepts.nn import (
    SymbolicMixtureOfConceptBottleneckExperts,
    SymbolicMixtureOfConceptBottleneckExpertsCBM,
    SymbolicMixtureOfConceptBottleneckExpertsCEM,
    SymbolicMixtureOfConceptBottleneckExpertsResidualCBM,
)


MODELS = [SymbolicMixtureOfConceptBottleneckExperts,
          SymbolicMixtureOfConceptBottleneckExpertsCBM,
          SymbolicMixtureOfConceptBottleneckExpertsCEM,
          SymbolicMixtureOfConceptBottleneckExpertsResidualCBM]


@pytest.mark.parametrize("model_cls", MODELS)
@pytest.mark.parametrize("plate", [True, False])
def test_selected_members_control_only_their_intended_paths(model_cls, plate):
    # Both selections take partial plates; the categorical gate concept also
    # checks alignment of CEM state-embedding rows after removing other members.
    annotations = Annotations(labels=["d", "h", "door", "crate", "kind", "unused", "y"],
                              cardinalities=[1, 1, 1, 1, 3, 2, 1],
                              types=["continuous", "continuous", "binary", "binary", "categorical", "categorical", "continuous"])
    model = model_cls(input_size=4, annotations=annotations, task_names=["y"], plate=plate,
                      expert_hidden_layers=0, expert_concept_names=["d"],
                      selector_concept_names=["crate", "kind"]).eval()
    assert model.expert_input_names == ["d"]
    assert all(expert.in_features == 1 for mixture in model.experts().values() for expert in mixture.experts)
    if model_cls is not SymbolicMixtureOfConceptBottleneckExperts:
        assert model._selector_annotations().labels == ["crate", "kind"]
    x = torch.randn(2, 4)
    evidence = {"d": torch.ones(2, 1), "h": torch.zeros(2, 1),
                "door": torch.zeros(2, 1), "crate": torch.ones(2, 1),
                "kind": torch.tensor([[0., 1., 0.]]).expand(2, -1),
                "unused": torch.tensor([[1., 0.]]).expand(2, -1)}
    gate = model(["selector"], input=x, evidence=dict(evidence)).logits["selector"].tensor
    unrelated = {**evidence, "d": torch.full((2, 1), 8.), "door": torch.ones(2, 1),
                 "unused": torch.tensor([[0., 1.]]).expand(2, -1)}
    again = model(["selector"], input=x, evidence=unrelated).logits["selector"].tensor
    torch.testing.assert_close(gate, again, rtol=0, atol=0)
    # With the expert fixed, all nonexpert concepts are irrelevant to its output.
    evidence["selector"] = torch.tensor([[1., 0.]]).expand(2, -1)
    first = model(["y"], input=x, evidence=dict(evidence)).value["y"].tensor
    evidence.update(crate=torch.zeros(2, 1), h=torch.full((2, 1), 9.))
    second = model(["y"], input=x, evidence=dict(evidence)).value["y"].tensor
    torch.testing.assert_close(first, second, rtol=0, atol=0)


@pytest.mark.parametrize("model_cls", MODELS)
def test_symbolic_distillation_resolves_only_selected_plate_members(model_cls, monkeypatch):
    observed = []

    class SymbolicModel:
        def __init__(self, block, **kwargs):
            self.block = block

        def distill(self, concepts, **kwargs):
            observed.append(concepts.clone())
            return [SimpleNamespace(sympy=lambda: sympy.sympify("1.0*d"))]

    monkeypatch.setitem(sys.modules, "symtorch", SimpleNamespace(SymbolicModel=SymbolicModel))
    annotations = Annotations(labels=["d", "h", "y"], cardinalities=[1] * 3, types=["continuous"] * 3)
    model = model_cls(input_size=4, annotations=annotations, task_names=["y"],
                      expert_concept_names=["d"], selector_concept_names=["h"])
    c = torch.tensor([[2., 9., 3.], [5., 8., 7.]])
    x = torch.randn(2, 4)
    rules = model.distill_experts(x, c)
    assert observed
    for values in observed:
        assert values.shape[1] == 1
        assert set(values.flatten().tolist()) <= {2., 5.}
    assert sorted(torch.cat(observed).flatten().tolist()) == [2., 5.]
    model.set_symbolic_experts(rules)
    task = next(iter(rules))
    learned = next(i for i, expr in enumerate(rules[task]) if expr[0].free_symbols)
    selection = torch.nn.functional.one_hot(torch.full((2,), learned), 2).float()
    out = model(["y"], input=x, evidence={"d": c[:, :1], "selector": selection})
    torch.testing.assert_close(out.value["y"].tensor, c[:, :1])


@pytest.mark.parametrize("selection", [[], ["d", "d"], ["y"], ["missing"]])
@pytest.mark.parametrize("option", ["expert_concept_names", "selector_concept_names"])
def test_invalid_concept_selection(option, selection):
    annotations = Annotations(labels=["d", "y"], cardinalities=[1, 1], types=["continuous"] * 2)
    with pytest.raises(ValueError):
        SymbolicMixtureOfConceptBottleneckExpertsCBM(input_size=4, annotations=annotations,
                                                    task_names=["y"], **{option: selection})
