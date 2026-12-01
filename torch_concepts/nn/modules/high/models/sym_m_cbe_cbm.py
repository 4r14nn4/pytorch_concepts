from ...low.predictors.linear import LinearConceptToConcept
from ...mid.factors.cpd import ParametricCPD
from .sym_m_cbe import SymbolicMixtureOfConceptBottleneckExperts


class SymbolicMixtureOfConceptBottleneckExpertsCBM(SymbolicMixtureOfConceptBottleneckExperts):
    """A variant of Sym-M-CBE whose selector is a CBM.

    Args:
        selector_hidden_layers: Must be 0, matching the standard CBM's linear
            :class:`LinearConceptToConcept` head. Its weights are inspectable
            by concept name through ``named_weight``.
        **kwargs: Arguments of :class:`SymbolicMixtureOfConceptBottleneckExperts`.
    """

    def __init__(self, *args, selector_hidden_layers=0, **kwargs):
        super().__init__(*args, selector_hidden_layers=selector_hidden_layers, **kwargs)

    def _selector_annotations(self):
        parents = self._select_concept_parents(self.selector_concept_names)
        if not parents:
            raise ValueError("A concept-based selector needs at least one intermediate concept.")
        return self.concept_annotations.subset([m for c in parents for m in c.members])

    def _build_selector_cpd(self, selector, latent_var):
        if self.selector_hidden_layers != 0:
            raise ValueError("CBM selectors require selector_hidden_layers=0 (linear head).")
        annotations = self._selector_annotations()
        head = LinearConceptToConcept(annotations, self.n_experts)
        return ParametricCPD(
            selector, parents=self._select_concept_parents(self.selector_concept_names),
            parametrization={"logits": head},
        )
