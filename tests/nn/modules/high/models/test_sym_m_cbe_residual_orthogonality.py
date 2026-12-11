"""The residual CBM selector adds no residual penalty to the training objective."""

import pytest
import torch
from torch import nn

from torch_concepts import Annotations
from torch_concepts.data.base import ConceptDataset
from torch_concepts.nn import (
    WeightedConceptLoss,
    SymbolicMixtureOfConceptBottleneckExperts,
    SymbolicMixtureOfConceptBottleneckExpertsResidualCBM,
)


def _annotations():
    return Annotations(
        labels=["c1", "c2", "y"], cardinalities=[1, 1, 1], types=["continuous"] * 3,
    )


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
