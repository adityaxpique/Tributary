"""Column/field name tokenisation with a synonyms dictionary.

`canonical_tokens("e_mail") == {"email"}`, `canonical_tokens("Phone Number") == {"phone"}`,
`canonical_tokens("cust_no") == {"customer", "id"}`.
"""

from __future__ import annotations

import re
import unicodedata

from tributary.reference import NAME_SYNONYMS

# Adjacent token pairs that form one concept (checked before single-token synonyms).
BIGRAMS: dict[tuple[str, str], str] = {
    ("post", "code"): "postcode",
    ("zip", "code"): "postcode",
    ("e", "mail"): "email",
    ("phone", "number"): "phone",
    ("phone", "no"): "phone",
    ("tel", "no"): "phone",
    ("mobile", "number"): "phone",
    ("full", "name"): "full_name",
    ("last", "updated"): "updated_at",
    ("last", "modified"): "updated_at",
    ("date", "modified"): "updated_at",
    ("first", "name"): "first_name",
    ("last", "name"): "last_name",
    ("line", "no"): "line_no",
    ("line", "number"): "line_no",
}

# Tokens that indicate which entity a column belongs to, per entity name.
ENTITY_HINTS: dict[str, set[str]] = {
    "customer": {"customer", "cust", "client", "account", "acct", "acc"},
    "contact": {"contact"},
    "order": {"order", "so", "sales"},
    "order_item": {"item"},
    "payment": {"payment", "pay"},
    "product": {"product", "prod"},
    "supplier": {"supplier", "vendor"},
}


def fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def raw_tokens(name: str) -> list[str]:
    """Split snake_case, camelCase, spaces and punctuation; lowercase."""
    name = fold(name)
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    return [t for t in re.split(r"[^A-Za-z0-9]+", name.lower()) if t]


def canonical_tokens(name: str) -> set[str]:
    toks = raw_tokens(name)
    out: list[str] = []
    i = 0
    while i < len(toks):
        if i + 1 < len(toks) and (toks[i], toks[i + 1]) in BIGRAMS:
            out.extend(BIGRAMS[(toks[i], toks[i + 1])].split("_"))
            i += 2
            continue
        joined = "".join(toks[i : i + 2])
        if i + 1 < len(toks) and joined in NAME_SYNONYMS and NAME_SYNONYMS[joined] != joined:
            out.extend(NAME_SYNONYMS[joined].split("_"))
            i += 2
            continue
        tok = toks[i]
        out.extend(NAME_SYNONYMS.get(tok, tok).split("_"))
        i += 1
    return set(out)


def entity_hint_tokens(entity: str) -> set[str]:
    return ENTITY_HINTS.get(entity, set()) | set(entity.split("_"))


def entity_of_tokens(tokens: set[str], entities: list[str]) -> str | None:
    """Which entity (if any) a set of tokens points at, e.g. {'account','id'} -> 'customer'."""
    for ent in entities:
        if tokens & entity_hint_tokens(ent):
            return ent
    return None


def singular(word: str) -> str:
    word = word.lower()
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word
