"""Sym-M-CBE with a learned Boolean rule as its binary expert selector."""

import math

import sympy
import torch
from torch import nn

from ...low.predictors.rule import RuleMemory
from ...low.semantic import ProductTNorm
from ...mid.factors.cpd import ParametricCPD
from .sym_m_cbe_cbm import SymbolicMixtureOfConceptBottleneckExpertsCBM


class _LogicalSelector(nn.Module):
    """Learn a DNF: OR of conjunctions of positive/negative/unused literals."""

    def __init__(self, names, n_rules, strength):
        super().__init__()
        self.names = list(names)
        self.strength = strength
        self.memory = RuleMemory(1, n_rules, len(names), latent_size=16,
                                 hidden_layers=0, hard_at_eval=True)
        self.semantic = ProductTNorm()

    def forward(self, concepts):
        roles = self.memory()[0]  # (rules, concepts, 3 roles)
        positive, negative, unused = roles.unbind(-1)
        c = concepts.unsqueeze(-2)
        literals = positive * c + negative * (1 - c) + unused
        clauses = literals.prod(-1)  # AND within each clause.
        satisfaction = self.semantic.disj(*clauses.unbind(-1))
        score = self.strength * (satisfaction - .5)
        return torch.stack([score, -score], dim=-1)

    def rules(self):
        """Exact Boolean rule executed at evaluation on binary concept values."""
        roles = self.memory()[0].argmax(-1).tolist()
        clauses = []
        for clause_roles in roles:
            literals = []
            for name, role in zip(self.names, clause_roles):
                symbol = sympy.Symbol(name)
                if role == 0:  # Positive concept.
                    literals.append(symbol)
                elif role == 1:  # Negated concept; role 2 is ignored.
                    literals.append(~symbol)
            clauses.append(sympy.And(*literals))
        rule = sympy.Or(*clauses)
        return {0: rule, 1: ~rule}


class SymbolicMixtureOfConceptBottleneckExpertsLogic(SymbolicMixtureOfConceptBottleneckExpertsCBM):
    """Two symbolic experts selected by a learned logical condition over concepts.

    Reuses CMR's :class:`RuleMemory`: each concept in a clause is positive,
    negated or irrelevant. Clauses are combined in
    disjunctive normal form (DNF). If the condition is true, choose expert 0;
    otherwise choose expert 1. Neither the condition nor expert IDs are
    training labels.

    Training uses soft role probabilities and product fuzzy logic, permitting
    gradients from the distance loss through the inherited straight-through
    selector. Evaluation uses the argmax roles and MAP expert selection, so
    :meth:`selector_rules` describes the actual gate, not a surrogate. This
    hardening can reduce accuracy: validation must use evaluation mode.

    This small variant deliberately requires two experts and binary selector
    concepts. Experts may still use continuous or categorical concepts.

    Args:
        n_logic_rules: Number of conjunctions in the learned DNF; default 1.
        logic_strength: Positive finite logit scale, default 4. This changes
            confidence/sampling, not the Boolean decision at evaluation.
        **kwargs: Arguments of SymbolicMixtureOfConceptBottleneckExpertsCBM.

    Reference:
        Rule memory: Debot et al., Interpretable Concept-Based Memory Reasoning,
        NeurIPS 2024, https://arxiv.org/abs/2407.15527.
    """

    def __init__(self, *args, n_logic_rules=1, logic_strength=4., **kwargs):
        if not isinstance(n_logic_rules, int) or n_logic_rules < 1:
            raise ValueError("n_logic_rules must be a positive integer.")
        if not math.isfinite(logic_strength) or logic_strength <= 0:
            raise ValueError("logic_strength must be finite and positive.")
        self.n_logic_rules = n_logic_rules
        self.logic_strength = logic_strength
        super().__init__(*args, **kwargs)

    def _build_selector_cpd(self, selector, latent_var):
        annotations = self._selector_annotations()
        if self.n_experts != 2 or any(annotations.concept(n).type != "binary" for n in annotations.labels):
            raise ValueError("The logical selector requires two experts and binary selector concepts.")
        return ParametricCPD(
            selector, parents=self._select_concept_parents(self.selector_concept_names),
            parametrization={"logits": _LogicalSelector(
                annotations.labels, self.n_logic_rules, self.logic_strength,
            )},
        )

    def selector_rules(self):
        """Return expert-index -> Boolean SymPy expression; expert 1 is 'else'."""
        return self.pgm.factors["selector"].parametrization["logits"].rules()
