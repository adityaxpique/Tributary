"""End-to-end mapping proposal: heuristics + optional LLM suggestions."""

from __future__ import annotations

from tributary.config import Config
from tributary.llm import LLMClient
from tributary.mapping.candidates import MappingProposer
from tributary.mapping.suggest import suggest_mappings
from tributary.models import CanonicalModel, MappingFile, Profiles, Table


def propose_mapping(
    tables: list[Table],
    profiles: Profiles,
    model: CanonicalModel,
    config: Config | None = None,
    llm: LLMClient | None = None,
) -> MappingFile:
    proposer = MappingProposer(tables, profiles, model, config)
    suggestions = None
    if llm is not None:
        heuristic = proposer.ordered_candidates(proposer.score_all())
        suggestions = suggest_mappings(profiles, model, heuristic, llm)
    return proposer.propose(suggestions)
