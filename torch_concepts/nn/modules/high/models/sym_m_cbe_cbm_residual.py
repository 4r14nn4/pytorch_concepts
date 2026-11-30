"""Sym-M-CBE with an additive residual on its concept bottleneck selector."""

import math

from torch import nn

from ...low.dense_layers import MLP
from ...mid.factors.cpd import ParametricCPD
from .sym_m_cbe_cbm import SymbolicMixtureOfConceptBottleneckExpertsCBM


class _ResidualSelector(nn.Module):
    def __init__(self, concept_head, residual_head, weight):
        super().__init__()
        self.concept_head = concept_head
        self.residual_head = residual_head
        self.weight = weight
        self._concept_values = None
        self._residual_values = None

    def forward(self, concepts, embeddings):
        self._concept_values = concepts
        self._residual_values = self.residual_head(embeddings)
        return self.concept_head(concepts) + self.weight * self._residual_values


class SymbolicMixtureOfConceptBottleneckExpertsResidualCBM(SymbolicMixtureOfConceptBottleneckExpertsCBM):
    """Sym-M-CBE with selector logits ``CBM(concepts) + weight * residual(latent)``.

    The concept head is always linear and its weights are inspectable. The
    residual can use information outside the concepts, so fixing concepts
    alone does not fix routing unless ``residual_weight=0``. The residual
    affects only the selector; experts still receive only the concepts.

    The selector retains ``_concept_values`` and raw ``_residual_values`` from
    its latest forward for caller-defined objectives. Losses and their weights
    are defined by the experiment.

    Args:
        residual_hidden_layers: Hidden layers of the latent-to-logits residual.
            Defaults to 1; 0 gives a linear residual.
        residual_weight: Nonnegative multiplier of the residual logits.
            Defaults to 1. Set 0 to recover routing through concepts alone.
        **kwargs: Arguments of :class:`SymbolicMixtureOfConceptBottleneckExpertsCBM`.

    """

    def __init__(self, *args, residual_hidden_layers=1, residual_weight=1.0, **kwargs):
        if residual_hidden_layers < 0:
            raise ValueError("residual_hidden_layers must be nonnegative.")
        if not math.isfinite(residual_weight) or residual_weight < 0:
            raise ValueError("residual_weight must be finite and nonnegative.")
        self.residual_hidden_layers = residual_hidden_layers
        self.residual_weight = residual_weight
        super().__init__(*args, **kwargs)

    def _build_selector_cpd(self, selector, latent_var):
        concept_head = super()._build_selector_cpd(selector, latent_var).parametrization["logits"]
        residual_head = (
            nn.Linear(self.latent_size, self.n_experts)
            if self.residual_hidden_layers == 0
            else MLP(self.latent_size, self.latent_size, self.n_experts,
                     n_layers=self.residual_hidden_layers)
        )
        return ParametricCPD(
            selector, parents=[
                *self._select_concept_parents(self.selector_concept_names), latent_var
            ],
            parametrization={"logits": _ResidualSelector(
                concept_head, residual_head, self.residual_weight
            )},
        )
