"""Blocking: generate candidate pairs cheaply instead of comparing all n^2 pairs.

Keys (any shared key makes a candidate pair):
- name_phonetic:  Soundex of one name token + first letter of another (order-insensitive,
                  so swapped first/last names still block together; nicknames are already
                  folded by the normaliser)
- name_tokens:    pairs of rare-ish name tokens
- org_name_tokens / org_name_phonetic: first tokens of registered/trading names
- email, email_prefix (domain + first 3 chars of the local part)
- phone (last 7 digits), postcode, address (house number + street token)
- sorted_neighbourhood: records sorted by their sorted name tokens; each record is paired
                  with its next `window - 1` neighbours (catches typos in every token)
Blocks larger than `max_block` are skipped (and reported) to keep things tractable.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

from tributary.resolve.compare import Prepared
from tributary.resolve.normalisers import soundex

DEFAULT_RULES = [
    "name_phonetic",
    "name_tokens",
    "org_name_tokens",
    "org_name_phonetic",
    "email",
    "email_prefix",
    "phone",
    "postcode",
    "address",
    "sorted_neighbourhood",
]


@dataclass
class BlockingStats:
    rules: list[str]
    keys_per_rule: dict[str, int] = field(default_factory=dict)
    skipped_blocks: dict[str, int] = field(default_factory=dict)
    candidate_pairs: int = 0
    total_pairs: int = 0

    @property
    def reduction_ratio(self) -> float:
        return 1 - self.candidate_pairs / self.total_pairs if self.total_pairs else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rules": self.rules,
            "keys_per_rule": self.keys_per_rule,
            "skipped_blocks": self.skipped_blocks,
            "candidate_pairs": self.candidate_pairs,
            "total_pairs": self.total_pairs,
            "reduction_ratio": round(self.reduction_ratio, 6),
        }


def _fields_of(p: Prepared, comparators: dict[str, str], kind: str) -> list[Any]:
    return [
        p.values.get(f) for f, c in comparators.items() if c == kind and p.values.get(f) is not None
    ]


def record_keys(p: Prepared, comparators: dict[str, str], rules: list[str]) -> dict[str, set[str]]:
    """rule -> set of blocking keys for one record."""
    out: dict[str, set[str]] = defaultdict(set)
    names = _fields_of(p, comparators, "name")
    for name in names:
        toks = [t for t in name.split() if len(t) >= 2][:4]
        if "name_phonetic" in rules:
            for a in toks:
                for b in toks:
                    if a != b:
                        out["name_phonetic"].add(f"{soundex(a)}{b[0]}")
        if "name_tokens" in rules and len(toks) >= 2:
            for a, b in combinations(sorted(toks), 2):
                out["name_tokens"].add(f"{a}|{b}")
    for org in _fields_of(p, comparators, "org_name"):
        for nm in org.names():
            toks = [t for t in nm.split() if len(t) >= 3]
            if not toks:
                continue
            if "org_name_tokens" in rules:
                out["org_name_tokens"].add(" ".join(toks[:2]))
            if "org_name_phonetic" in rules:
                out["org_name_phonetic"].add("".join(soundex(t) for t in toks[:2]))
    for em in _fields_of(p, comparators, "email"):
        if "email" in rules:
            out["email"].add(em)
        if "email_prefix" in rules and "@" in em:
            local, domain = em.split("@", 1)
            out["email_prefix"].add(f"{domain}|{local[:3]}")
    if "phone" in rules:
        for ph in _fields_of(p, comparators, "phone"):
            out["phone"].add(ph[-7:])
    if "postcode" in rules:
        for pc in _fields_of(p, comparators, "postcode"):
            if len(pc) >= 5:
                out["postcode"].add(pc)
    if "address" in rules:
        for ad in _fields_of(p, comparators, "address"):
            toks = ad.split()
            nums = [t for t in toks if t.isdigit()]
            words = [t for t in toks if not t.isdigit() and len(t) > 2]
            if nums and words:
                out["address"].add(f"{nums[0]}|{words[0]}")
    for f, c in comparators.items():  # generic exact keys for other comparator types
        if (
            c in ("exact", "jaro_winkler", "token_set")
            and f"exact:{f}" in rules
            and p.values.get(f)
        ):
            out[f"exact:{f}"].add(str(p.values[f]))
    return out


def _sn_key(p: Prepared, comparators: dict[str, str]) -> str:
    parts = []
    for v in _fields_of(p, comparators, "name"):
        parts.append(" ".join(sorted(v.split())))
    for org in _fields_of(p, comparators, "org_name"):
        parts.append(org.registered)
    return " ".join(parts)


def candidate_pairs(
    left: list[Prepared],
    comparators: dict[str, str],
    rules: list[str] | None = None,
    right: list[Prepared] | None = None,
    max_block: int = 300,
    window: int = 4,
) -> tuple[set[tuple[int, int]], BlockingStats]:
    """Dedupe mode (right=None): pairs (i, j), i < j, within `left`.
    Link mode: pairs (i, j) with i indexing `left` and j indexing `right`."""
    rules = rules or DEFAULT_RULES
    link = right is not None
    stats = BlockingStats(rules=list(rules))
    blocks: dict[tuple[str, str], tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
    for side, recs in ((0, left), (1, right or [])):
        for idx, p in enumerate(recs):
            for rule, keys in record_keys(p, comparators, rules).items():
                for k in keys:
                    blocks[(rule, k)][side].append(idx)
    pairs: set[tuple[int, int]] = set()
    for (rule, _), (ls, rs) in blocks.items():
        stats.keys_per_rule[rule] = stats.keys_per_rule.get(rule, 0) + 1
        size = len(ls) + len(rs) if link else len(ls)
        if size > max_block:
            stats.skipped_blocks[rule] = stats.skipped_blocks.get(rule, 0) + 1
            continue
        if link:
            pairs.update((i, j) for i in ls for j in rs)
        else:
            pairs.update((a, b) if a < b else (b, a) for a, b in combinations(ls, 2) if a != b)
    if "sorted_neighbourhood" in rules:
        tagged = [(_sn_key(p, comparators), 0, i) for i, p in enumerate(left)]
        if link:
            tagged += [(_sn_key(p, comparators), 1, j) for j, p in enumerate(right or [])]
        tagged = [t for t in tagged if t[0]]
        tagged.sort()
        for pos, (_, side_a, a) in enumerate(tagged):
            for _, side_b, b in tagged[pos + 1 : pos + window]:
                if link:
                    if side_a != side_b:
                        pairs.add((a, b) if side_a == 0 else (b, a))
                elif a != b:
                    pairs.add((a, b) if a < b else (b, a))
    stats.candidate_pairs = len(pairs)
    n = len(left)
    stats.total_pairs = n * len(right or []) if link else n * (n - 1) // 2
    return pairs, stats
