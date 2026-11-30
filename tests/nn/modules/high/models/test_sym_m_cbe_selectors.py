"""Routing, training and symbolic-stage contracts of the Sym-M-CBE selectors."""

import sys
from types import SimpleNamespace

import pytest
import sympy
import torch
from pytorch_lightning import Trainer
from torch import nn
from torch.utils.data import DataLoader

from torch_concepts import Annotations
from torch_concepts.data.base import ConceptDataset
from torch_concepts.nn import (
    ConceptLoss,
    SymbolicConceptToConcept,
    SymbolicMixtureOfConceptBottleneckExperts,
    SymbolicMixtureOfConceptBottleneckExpertsCBM,
    SymbolicMixtureOfConceptBottleneckExpertsCEM,
    SymbolicMixtureOfConceptBottleneckExpertsResidualCBM,
)


VARIANTS = [
    SymbolicMixtureOfConceptBottleneckExpertsCEM,
    SymbolicMixtureOfConceptBottleneckExpertsCBM,
    SymbolicMixtureOfConceptBottleneckExpertsResidualCBM,
]


@pytest.fixture
def annotations():
    # Interleaved families exercise the order of plate members and state embeddings.
    return Annotations(
        labels=["c1", "kind", "c2", "amount", "y", "class"],
        cardinalities=[1, 3, 1, 1, 1, 2],
        types=["binary", "categorical", "binary", "continuous", "continuous", "categorical"],
    )


def _simple_annotations():
    return Annotations(
        labels=["c1", "c2", "y"], cardinalities=[1, 1, 1],
        types=["continuous"] * 3,
    )


@pytest.mark.parametrize("model_cls,hidden_layers", [
    (cls, layers)
    for cls in [SymbolicMixtureOfConceptBottleneckExperts, *VARIANTS]
    for layers in ([0, 1] if cls in [SymbolicMixtureOfConceptBottleneckExperts,
                                   SymbolicMixtureOfConceptBottleneckExpertsCEM] else [0])
])
@pytest.mark.parametrize("plate", [True, False])
def test_forward_backward_and_map_routing(model_cls, plate, hidden_layers, annotations):
    torch.manual_seed(13)
    model = model_cls(
        input_size=5, annotations=annotations, task_names=["y", "class"],
        n_experts=3, plate=plate, selector_hidden_layers=hidden_layers,
        backbone=nn.Linear(5, 7), latent_size=7,
    )
    x = torch.randn(8, 5)
    out = model(query=[*model.concept_names, "selector"], input=x)
    selection = out.samples["selector"]
    assert selection.shape == (8, 3)
    assert ((selection == 0) | (selection == 1)).all()
    torch.testing.assert_close(selection.sum(-1), torch.ones(8))
    assert out.samples["y"].shape == (8, 1)
    assert out.logits["class"].shape == (8, 2)

    loss = out.samples["y"].square().mean() + out.logits["class"].square().mean()
    loss.backward()
    selector = model.pgm.factors["selector"].parametrization["logits"]
    gradients = [p.grad for p in selector.parameters() if p.requires_grad]
    assert gradients and all(g is not None and torch.isfinite(g).all() for g in gradients)
    assert sum(g.abs().sum() for g in gradients) > 0
    assert model.backbone.weight.grad is not None
    assert torch.isfinite(model.selector_marginal_entropy())

    model.eval()
    result = model(query=["selector", "y"], input=x)
    expected = nn.functional.one_hot(result.logits["selector"].argmax(-1), 3).float()
    torch.testing.assert_close(result.samples["selector"].tensor, expected)


@pytest.mark.parametrize("model_cls", [SymbolicMixtureOfConceptBottleneckExpertsCBM,
                                       SymbolicMixtureOfConceptBottleneckExpertsResidualCBM])
@pytest.mark.parametrize("hidden_layers", [1, 2])
def test_cbm_selectors_require_a_linear_concept_head(model_cls, hidden_layers):
    with pytest.raises(ValueError, match="selector_hidden_layers=0"):
        model_cls(input_size=4, annotations=_simple_annotations(), task_names="y",
                  selector_hidden_layers=hidden_layers)


@pytest.mark.parametrize("plate", [True, False])
def test_cbm_routing_is_fixed_by_concepts_and_changes_under_concept_interventions(plate):
    model = SymbolicMixtureOfConceptBottleneckExpertsCBM(
        input_size=4, annotations=_simple_annotations(), task_names="y", plate=plate,
    ).eval()
    head = model.pgm.factors["selector"].parametrization["logits"]
    assert list(head.named_weight.annotations.labels) == ["c1", "c2"]
    with torch.no_grad():
        head.predictor.weight.copy_(torch.tensor([[1., 0.], [-1., 0.]]))
        head.predictor.bias.zero_()
    values = model.fully_observed_query(torch.zeros(6, 3))
    evidence = {v.name: values[v.name] for v in model._concepts}
    first = model(["selector"], input=torch.zeros(6, 4), evidence=dict(evidence))
    second = model(["selector"], input=torch.ones(6, 4), evidence=dict(evidence))
    torch.testing.assert_close(first.logits["selector"], second.logits["selector"], rtol=0, atol=0)
    changed = model.fully_observed_query(torch.tensor([[1., 0., 0.]]).expand(6, -1))
    changed = {v.name: changed[v.name] for v in model._concepts}
    edited = model(["selector"], input=torch.zeros(6, 4), evidence=changed)
    assert not torch.equal(first.logits["selector"], edited.logits["selector"])
    assert (edited.samples["selector"][:, 0] == 1).all()


@pytest.mark.parametrize("residual_weight", [0., 1.])
def test_residual_can_use_the_latent_with_fixed_concepts_or_be_disabled(residual_weight):
    model = SymbolicMixtureOfConceptBottleneckExpertsResidualCBM(
        input_size=4, annotations=_simple_annotations(), task_names="y",
        residual_hidden_layers=0, residual_weight=residual_weight,
    ).eval()
    head = model.pgm.factors["selector"].parametrization["logits"]
    with torch.no_grad():
        head.residual_head.weight.copy_(torch.tensor([[1., 0., 0., 0.], [-1., 0., 0., 0.]]))
        head.residual_head.bias.zero_()
    evidence = {"concepts": torch.zeros(6, 2)}
    first = model(["selector"], input=torch.zeros(6, 4), evidence=dict(evidence))
    second = model(["selector"], input=torch.ones(6, 4), evidence=dict(evidence))
    if residual_weight == 0:
        torch.testing.assert_close(first.logits["selector"], second.logits["selector"], rtol=0, atol=0)
    else:
        assert not torch.equal(first.logits["selector"], second.logits["selector"])


def test_cem_retains_an_embedding_path_beyond_scalar_concepts():
    torch.manual_seed(13)
    model = SymbolicMixtureOfConceptBottleneckExpertsCEM(
        input_size=4, annotations=_simple_annotations(), task_names="y", embedding_size=3,
    ).eval()
    evidence = {"concepts": torch.ones(6, 2)}
    first = model(["selector"], input=torch.zeros(6, 4), evidence=dict(evidence))
    second = model(["selector"], input=torch.ones(6, 4), evidence=dict(evidence))
    assert not torch.allclose(first.logits["selector"], second.logits["selector"])
    evidence[model._selector_embeddings[0].name] = torch.ones(6, 2, 3)
    fixed = model(["selector"], input=torch.zeros(6, 4), evidence=dict(evidence))
    fixed_again = model(["selector"], input=torch.ones(6, 4), evidence=dict(evidence))
    torch.testing.assert_close(fixed.logits["selector"], fixed_again.logits["selector"], rtol=0, atol=0)


@pytest.mark.parametrize("model_cls", VARIANTS)
@pytest.mark.parametrize("plate", [True, False])
def test_known_experts_and_symbolic_replacement_keep_the_selector_trainable(model_cls, plate):
    task = "tasks" if plate else "y"
    model = model_cls(
        input_size=4, annotations=_simple_annotations(), task_names="y", plate=plate,
        known_experts={task: [["1.0*c1 + 2.0*c2"]]}, finetune_known_experts=False,
    )
    known = model.experts()[task].experts[0]
    model.set_symbolic_experts({task: [known.sympy(), ["1.0*c1 - 1.0*c2"]]})
    assert model.is_symbolic
    assert model.experts()[task].experts[0] is known
    assert not any(p.requires_grad for p in known.parameters())
    assert all(isinstance(expert, SymbolicConceptToConcept) for expert in model.experts()[task].experts)
    out = model(["y"], input=torch.randn(12, 4))
    out.samples["y"].square().mean().backward()
    selector = model.pgm.factors["selector"].parametrization["logits"]
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in selector.parameters())


@pytest.fixture
def symbolic_backend(monkeypatch):
    # Exercise the inherited stage switch without launching Julia/PySR.
    class SymbolicModel:
        def __init__(self, block, **kwargs):
            self.block = block

        def distill(self, concepts, **kwargs):
            width = self.block(concepts[:1]).shape[-1]
            return [SimpleNamespace(sympy=lambda: sympy.sympify("1.0*c1")) for _ in range(width)]

    monkeypatch.setitem(sys.modules, "symtorch", SimpleNamespace(SymbolicModel=SymbolicModel))


@pytest.mark.parametrize("model_cls", VARIANTS)
def test_lightning_runs_both_stages_with_the_existing_training_pipeline(model_cls, symbolic_backend):
    torch.manual_seed(13)
    ann = _simple_annotations()
    x = torch.randn(16, 4)
    concepts = torch.cat([x[:, :2], x[:, :1] + x[:, 1:2]], dim=-1)
    dataset = ConceptDataset(input_data=x, concepts=concepts, annotations=ann)
    loader = DataLoader(dataset, batch_size=8, collate_fn=dataset.collate)
    model = model_cls(
        input_size=4, annotations=ann, task_names="y", lightning=True, mlp_epochs=1,
        selector_entropy_weight=1e-2,
        loss=ConceptLoss(continuous=nn.MSELoss()),
        optim_class=torch.optim.Adam, optim_kwargs={"lr": 1e-3},
    )
    trainer = Trainer(
        max_epochs=2, limit_train_batches=1, num_sanity_val_steps=0,
        logger=False, enable_checkpointing=False, enable_progress_bar=False,
        enable_model_summary=False, accelerator="cpu",
    )
    trainer.fit(model, train_dataloaders=loader)
    assert model.is_symbolic
    if isinstance(model, SymbolicMixtureOfConceptBottleneckExpertsResidualCBM):
        assert not any("residual_orthogonality" in name for name in trainer.callback_metrics)
    model.eval()
    assert torch.isfinite(model(["y"], input=x).samples["y"]).all()


@pytest.mark.parametrize("name, model_cls", [
    ("sym_m_cbe_cem", SymbolicMixtureOfConceptBottleneckExpertsCEM),
    ("sym_m_cbe_cbm", SymbolicMixtureOfConceptBottleneckExpertsCBM),
    ("sym_m_cbe_cbm_residual", SymbolicMixtureOfConceptBottleneckExpertsResidualCBM),
])
def test_conceptarium_variants_compose_and_instantiate(name, model_cls):
    from pathlib import Path
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    config_dir = Path(__file__).resolve().parents[5] / "conceptarium/conf"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(
            config_name=f"model/{name}", overrides=["+dataset.default_task_names=[y]"]
        )
    # Match run_experiment.py: pass runtime annotations after Hydra conversion.
    model = instantiate(config.model.model_cls, _convert_="all", _partial_=True)(
        input_size=4, annotations=_simple_annotations(), mlp_epochs=None,
    )
    assert isinstance(model, model_cls)
    assert model._lightning_enabled
    assert model.selector_hidden_layers == 0
    if isinstance(model, SymbolicMixtureOfConceptBottleneckExpertsResidualCBM):
        assert not hasattr(model, "residual_orthogonality_weight")
    model.eval()
    assert model(["selector"], input=torch.randn(3, 4)).logits["selector"].shape == (3, 2)
