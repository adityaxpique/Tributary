"""Tributary: unify messy multi-source business data into one trusted model.

Stable public API (see README "Library API"):

    from tributary import match_to_reference, MatchConfig, FieldRule, MatchResult, normalise
    from tributary import resolve_dataframe, explain_match
"""

from tributary import normalise
from tributary.api import (
    FieldRule,
    MatchCandidate,
    MatchConfig,
    MatchResult,
    explain_match,
    match_to_reference,
    resolve_dataframe,
)

__version__ = "0.1.0"

__all__ = [
    "FieldRule",
    "MatchCandidate",
    "MatchConfig",
    "MatchResult",
    "explain_match",
    "match_to_reference",
    "normalise",
    "resolve_dataframe",
    "__version__",
]
