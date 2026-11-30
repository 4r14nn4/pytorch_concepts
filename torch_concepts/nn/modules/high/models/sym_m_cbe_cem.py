"""Sym-M-CBE with a concept embedding selector."""

import torch
from torch import nn

from ...low.dense_layers import LinearEmbeddingEncoder, MLP
from ...low.encoders.linear import LinearEmbeddingToConcept
from ...low.predictors.mix import MixConceptEmbeddingToConcept
from ...low.sequential import Sequential
from ...mid.factors.cpd import ParametricCPD
from .sym_m_cbe_cbm import SymbolicMixtureOfConceptBottleneckExpertsCBM


class SymbolicMixtureOfConceptBottleneckExpertsCEM(SymbolicMixtureOfConceptBottleneckExpertsCBM):
    """Sym-M-CBE with the library's CEM encoding and mixing layers as selector.

    ``latent -> embeddings -> concepts`` produces the shared concepts. The
    selector mixes each concept activation with its per-state embeddings;
    experts continue to receive only the concept values. Embeddings depend on
    the input, so fixed scalar concepts alone do not fix the routing distribution.

    Args:
        embedding_size: Width of each concept-state embedding. Defaults to 8.
        selector_hidden_layers: Hidden layers after mixing. Defaults to 0,
            the linear readout of :class:`MixConceptEmbeddingToConcept`.
        **kwargs: Arguments of :class:`SymbolicMixtureOfConceptBottleneckExpertsCBM`.
    """

    def __init__(self, *args, embedding_size=8, **kwargs):
        if embedding_size <= 0:
            raise ValueError("embedding_size must be positive.")
        self.embedding_size = embedding_size
        super().__init__(*args, **kwargs)

    def _build_concept_block(self, latent_var):
        self._selector_embeddings = self.build_concept_embedding_variables(
            self.intermediate_concept_names, self.embedding_size, plate_name="embeddings"
        )
        embedding_encoders = ParametricCPD(
            self._selector_embeddings,
            parents=[latent_var],
            parametrization=[
                {"value": LinearEmbeddingEncoder(
                    self.latent_size, self.embedding_size, n_embeddings=e.shape[0]
                )}
                for e in self._selector_embeddings
            ],
        )
        concept_encoders = [
            ParametricCPD(
                c, parents=[e],
                parametrization=self._flexible_parametrization(
                    c,
                    first=Sequential(
                        LinearEmbeddingToConcept(self.embedding_size, 1),
                        nn.Flatten(start_dim=-2),
                    ),
                    second="copy",
                ),
            )
            for c, e in zip(self._concepts, self._selector_embeddings)
        ]
        return self._selector_embeddings, [*embedding_encoders, *concept_encoders]

    def _build_selector_cpd(self, selector, latent_var):
        annotations = self._selector_annotations()
        selected = set(annotations.labels)
        parents = self._select_concept_parents(self.selector_concept_names)
        embedding_rows = {}
        for cvar, evar in zip(self._concepts, self._selector_embeddings):
            rows = cvar.flat_columns([m for m in cvar.members if m in selected])
            if rows:
                parents.append(evar)
                embedding_rows[evar.name] = rows

        # Same aggregation as CEM, keeping only the selected concepts' state rows.
        def mix_parents(concepts, embeddings):
            return {
                "concepts": torch.cat(list(concepts.values()), dim=-1),
                "embeddings": torch.cat([
                    value[..., embedding_rows[variable.name], :]
                    for variable, value in embeddings.items()
                ], dim=-2),
            }

        head = MixConceptEmbeddingToConcept(
            in_concepts=annotations, in_embeddings=self.embedding_size,
            out_concepts=self.n_experts,
        )
        if self.selector_hidden_layers > 0:
            head.predictor = MLP(
                len(annotations.labels) * self.embedding_size, self.latent_size,
                self.n_experts, n_layers=self.selector_hidden_layers,
            )
        return ParametricCPD(
            selector, parents=parents,
            parametrization={"logits": head}, aggregate=mix_parents,
        )
