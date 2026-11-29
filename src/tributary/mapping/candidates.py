"""Score candidate target fields for every source column and propose a mapping.

Signals (each in [0, 1], combined with a transparent weighted sum, weights in config):
- name:    token similarity of the column name to the field name (synonyms dictionary)
- type:    compatibility of the profiled type/patterns with the field type
- overlap: share of normalised values that also occur in columns of *other* sources
           already (provisionally) mapped to that field
- llm:     1 if the LLM (or Fake) suggestion picked this field

Then a table-level *coherence* pass: a table has a home entity (from its name), and a
column may only land in another entity if at least two non-id columns of the table
support that entity (this is what tells `Account No` in a payments sheet to become
`payment.customer_id` rather than `customer.customer_id`).
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field

from rapidfuzz import fuzz

from tributary.config import Config
from tributary.mapping.names import ENTITY_HINTS, canonical_tokens, raw_tokens, singular
from tributary.models import (
    CanonicalModel,
    ColumnMapping,
    ColumnProfile,
    EntityDef,
    FieldDef,
    MappingFile,
    Profiles,
    Table,
    TransformStep,
)

TYPE_COMPAT: dict[str, dict[str, float]] = {
    "email": {"email": 1.0, "string": 0.2},
    "phone": {"phone": 1.0, "string": 0.3, "int": 0.3},
    "postcode": {"postcode": 1.0, "string": 0.4},
    "date": {"date": 1.0, "datetime": 0.8, "string": 0.2},
    "datetime": {"datetime": 1.0, "date": 0.8, "string": 0.2},
    "money": {"currency": 1.0, "float": 0.9, "int": 0.7, "string": 0.1},
    "float": {"float": 1.0, "currency": 0.8, "int": 0.7, "string": 0.1},
    "int": {"int": 1.0, "float": 0.5, "id": 0.5, "string": 0.1},
    "id": {"id": 1.0, "int": 0.8, "string": 0.6},
    "bool": {"bool": 1.0, "string": 0.2},
}
TEXT_TYPES = {"string", "name", "org_name", "address"}
TEXT_COMPAT = {"string": 1.0, "id": 0.3, "int": 0.1, "float": 0.1, "bool": 0.2}
OVERLAP_TYPES = {"name", "org_name", "address", "string", "email", "phone", "postcode"}
HOME_BONUS = 0.05
SAMPLE = 3000


# ---------------------------------------------------------------- name similarity


def _entity_tokens(tokens: set[str], entity_names: list[str]) -> set[str]:
    """Replace entity-hint tokens with the entity name: {'account','id'} -> {'customer','id'}."""
    out = set()
    for t in tokens:
        ent = next((e for e in entity_names if t in ENTITY_HINTS.get(e, set()) or t == e), None)
        out.add(ent or t)
    return out


def _match(core: set[str], target: set[str]) -> float:
    if not core or not target:
        return 0.0
    jaccard = len(core & target) / len(core | target)
    subset = 0.75 if (core <= target or target <= core) and core & target else 0.0
    fuzzy = fuzz.ratio(" ".join(sorted(core)), " ".join(sorted(target))) / 100 * 0.9
    return max(jaccard, subset, fuzzy if fuzzy >= 0.6 else 0.0)


def name_score(column: str, entity: EntityDef, fdef: FieldDef, entity_names: list[str]) -> float:
    names = entity_names + [e for e in ENTITY_HINTS if e not in entity_names]
    ct = _entity_tokens(canonical_tokens(column), names)
    hint = entity.name in ct
    core = ct - {entity.name}
    best = 0.0
    for candidate in [fdef.name, *fdef.aliases]:
        ft = _entity_tokens(canonical_tokens(candidate), names) - {entity.name}
        best = max(best, _match(core, ft))
    return min(1.0, best + 0.2 * hint) if best > 0 else 0.0


# ---------------------------------------------------------------- type compatibility


def type_score(profile: ColumnProfile, fdef: FieldDef) -> float:
    inferred = profile.inferred_type
    if fdef.type in TEXT_TYPES:
        if inferred in ("email", "phone", "postcode", "date", "datetime", "currency"):
            return 0.0
        score = TEXT_COMPAT.get(inferred, 0.0)
        if fdef.type == "name" and profile.patterns.get("name_last_first", 0) > 0.5:
            score = 1.0
        return score
    return TYPE_COMPAT.get(fdef.type, {}).get(inferred, 0.0)


# ---------------------------------------------------------------- value overlap


def normalise_for_overlap(value: str, field_type: str) -> str:
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode().lower()
    if field_type == "phone":
        return re.sub(r"\D", "", text)[-9:]
    if field_type == "email":
        return text.strip()
    if field_type == "postcode":
        return re.sub(r"[^a-z0-9]", "", text)
    return " ".join(sorted(re.findall(r"[a-z0-9]+", text)))


def value_set(table: Table, column: str, field_type: str) -> set[str]:
    values = [v for v in table.rows[column].tolist() if v is not None][:SAMPLE]
    return {n for v in values if (n := normalise_for_overlap(v, field_type))}


def overlap_score(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


# ---------------------------------------------------------------- transform inference


def _date_formats(patterns: dict[str, float], prefix: str) -> list[str]:
    fmts = [
        (k.split(":", 1)[1], v) for k, v in patterns.items() if k.startswith(prefix) and v >= 0.005
    ]
    return [f for f, _ in sorted(fmts, key=lambda kv: -kv[1])]


def infer_transforms(
    profile: ColumnProfile, fdef: FieldDef, region: str = "IE"
) -> list[TransformStep]:
    """Pick the transform chain a column needs to reach the canonical form of its field.

    VAT removal is deliberately never inferred here: it changes amounts, so it must be
    flagged by the LLM suggestion or a human (see DECISIONS D-002 / D-016).
    """
    pats = profile.patterns
    t = fdef.type
    if t == "email":
        return [TransformStep(fn="normalise_email")]
    if t == "phone":
        return [TransformStep(fn="normalise_phone", args={"region": region})]
    if t == "postcode":
        return [TransformStep(fn="normalise_postcode")]
    if t in ("date", "datetime"):
        dt_fmts = _date_formats(pats, "datetime:")
        d_fmts = _date_formats(pats, "date:")
        if dt_fmts and (t == "datetime" or not d_fmts):
            return [TransformStep(fn="parse_datetime", args={"formats": dt_fmts})]
        if d_fmts:
            return [TransformStep(fn="parse_date", args={"formats": d_fmts})]
        return [TransformStep(fn="strip_whitespace")]
    if t in ("money", "float"):
        symbols = [k.split(":", 1)[1] for k in pats if k.startswith("currency:")]
        if symbols:
            return [TransformStep(fn="strip_currency", args={"symbol": symbols[0]})]
        if pats.get("amount_cents"):
            return [TransformStep(fn="cents_to_units")]
        return [TransformStep(fn="to_float")]
    if t == "int":
        return [TransformStep(fn="to_int")]
    if t == "name" and pats.get("name_last_first", 0) >= 0.5:
        return [TransformStep(fn="reorder_name", args={"order": "last_first"})]
    return [TransformStep(fn="strip_whitespace")]


# ---------------------------------------------------------------- scoring


@dataclass
class Candidate:
    target: str
    confidence: float
    evidence: dict[str, float] = field(default_factory=dict)


def combine(evidence: dict[str, float], weights: dict[str, float]) -> float:
    used = {k: v for k, v in evidence.items() if k in weights}
    total = sum(weights[k] for k in used)
    return round(sum(weights[k] * v for k, v in used.items()) / total, 4) if total else 0.0


def home_entity(table: str, model: CanonicalModel) -> str | None:
    names = [e.name for e in model.entities]
    for tok in (singular(t) for t in raw_tokens(table)):
        for ent in names:
            if tok == ent or tok in ENTITY_HINTS.get(ent, set()):
                return ent
    return None


class MappingProposer:
    def __init__(
        self,
        tables: list[Table],
        profiles: Profiles,
        model: CanonicalModel,
        config: Config | None = None,
    ) -> None:
        self.tables = {t.qualified_name: t for t in tables}
        self.profiles = profiles
        self.model = model
        self.config = config or Config()
        self.entity_names = [e.name for e in model.entities]
        self._fields = [(e, f) for e in model.entities for f in e.fields]

    def base_scores(self, prof: ColumnProfile) -> dict[str, dict[str, float]]:
        out = {}
        for ent, f in self._fields:
            n = name_score(prof.column, ent, f, self.entity_names)
            out[f"{ent.name}.{f.name}"] = {
                "name": round(n, 4),
                "type": round(type_score(prof, f), 4),
            }
        return out

    def score_all(self, llm_picks: dict[str, str] | None = None) -> dict[str, list[Candidate]]:
        weights = self.config.mapping.weights
        cols = self.profiles.all_columns()
        base = {c.key: self.base_scores(c) for c in cols}
        # provisional assignment (name + type) to build overlap references
        refs: dict[str, list[tuple[str, set[str]]]] = defaultdict(list)
        for c in cols:
            scored = {t: combine(ev, weights) for t, ev in base[c.key].items()}
            target, s = max(scored.items(), key=lambda kv: kv[1])
            ftype = self.model.field_def(target).type
            if s >= 0.6 and base[c.key][target]["name"] > 0 and ftype in OVERLAP_TYPES:
                table = self.tables[f"{c.source_id}:{c.table}"]
                refs[target].append((c.source_id, value_set(table, c.column, ftype)))
        results: dict[str, list[Candidate]] = {}
        for c in cols:
            table = self.tables[f"{c.source_id}:{c.table}"]
            cands = []
            cache: dict[str, set[str]] = {}
            for target, ev in base[c.key].items():
                ev = dict(ev)
                ftype = self.model.field_def(target).type
                others = [vals for src, vals in refs.get(target, []) if src != c.source_id]
                if ftype in OVERLAP_TYPES and others and ev["name"] + ev["type"] > 0.5:
                    mine = cache.setdefault(ftype, value_set(table, c.column, ftype))
                    ev["overlap"] = round(max(overlap_score(mine, o) for o in others), 4)
                if llm_picks is not None and c.key in llm_picks:
                    ev["llm"] = 1.0 if llm_picks[c.key] == target else 0.0
                cands.append(Candidate(target, combine(ev, weights), ev))
            cands.sort(key=lambda k: -k.confidence)
            results[c.key] = cands
        return results

    def apply_coherence(self, results: dict[str, list[Candidate]]) -> dict[str, Candidate | None]:
        """Pick one candidate per column, respecting each table's home entity."""
        floor = self.config.mapping.ignore_below
        chosen: dict[str, Candidate | None] = {}
        for tp in self.profiles.tables:
            home = home_entity(tp.table, self.model)
            keys = [c.key for c in tp.columns]
            ranked = {}
            for k in keys:
                cands = [
                    Candidate(
                        c.target,
                        round(
                            c.confidence + (HOME_BONUS if c.target.startswith(f"{home}.") else 0), 4
                        ),
                        c.evidence,
                    )
                    for c in results[k]
                ]
                ranked[k] = sorted(cands, key=lambda c: -c.confidence)
            support: dict[str, int] = defaultdict(int)
            for k in keys:
                best = ranked[k][0]
                if best.confidence >= floor and self.model.field_def(best.target).type != "id":
                    support[best.target.split(".")[0]] += 1
            if home is None and support:
                home = max(support, key=support.get)
            used: set[str] = set()
            for k in sorted(keys, key=lambda k: -ranked[k][0].confidence if ranked[k] else 0):
                pick = None
                for cand in ranked[k]:
                    ent = cand.target.split(".")[0]
                    if cand.confidence < floor:
                        break
                    if cand.target in used:
                        continue  # one column per field per table
                    if ent != home and support[ent] < 2:
                        continue
                    pick = cand
                    break
                pick = self._prefer_key_over_fk(pick, ranked[k], support, used)
                if pick is not None:
                    used.add(pick.target)
                chosen[k] = pick
        return chosen

    def _prefer_key_over_fk(
        self,
        pick: Candidate | None,
        ranked: list[Candidate],
        support: dict[str, int],
        used: set[str],
    ) -> Candidate | None:
        """A FK column in a denormalised table that also carries the referenced entity's
        attributes (>= 2 supporting columns) identifies that entity: map it to the key and
        let standardisation fill the FK through the relationship (DECISIONS D-014)."""
        if pick is None:
            return None
        rel = next((r for r in self.model.relationships if r.from_field == pick.target), None)
        if rel is None or rel.to_field in used:
            return pick
        if support[rel.to_field.split(".")[0]] < 2:
            return pick
        alt = next((c for c in ranked if c.target == rel.to_field), None)
        if alt is not None and alt.confidence >= pick.confidence - 0.15:
            return Candidate(alt.target, pick.confidence, {**alt.evidence, "coherence": 1.0})
        return pick

    def ordered_candidates(self, results: dict[str, list[Candidate]]) -> dict[str, list[Candidate]]:
        """Candidates per column with the coherence pick first (what a reviewer/LLM sees)."""
        chosen = self.apply_coherence(results)
        out = {}
        for k, cands in results.items():
            pick = chosen.get(k)
            if pick is None:
                out[k] = cands
            else:
                out[k] = [pick] + [c for c in cands if c.target != pick.target]
        return out

    def propose(self, llm_suggestions: dict[str, dict] | None = None) -> MappingFile:
        picks = (
            {k: v["target"] for k, v in (llm_suggestions or {}).items()}
            if llm_suggestions
            else None
        )
        results = self.score_all(picks)
        chosen = self.apply_coherence(results)
        mappings = []
        for c in self.profiles.all_columns():
            pick = chosen[c.key]
            alts = [(x.target, x.confidence) for x in results[c.key][:3]]
            sugg = (llm_suggestions or {}).get(c.key, {})
            if pick is None:
                best = results[c.key][0].confidence if results[c.key] else 0.0
                mappings.append(
                    ColumnMapping(
                        source_id=c.source_id,
                        table=c.table,
                        column=c.column,
                        target="ignore",
                        confidence=round(1 - best, 4),
                        evidence={"best_candidate": best},
                        alternatives=alts,
                        justification=sugg.get("justification", "no candidate above threshold"),
                    )
                )
                continue
            fdef = self.model.field_def(pick.target)
            transforms = infer_transforms(c, fdef, self.config.default_region)
            if sugg.get("target") == pick.target:
                extra = [TransformStep(**s) for s in sugg.get("extra_transforms", [])]
                transforms += [s for s in extra if s.fn not in {t.fn for t in transforms}]
            mappings.append(
                ColumnMapping(
                    source_id=c.source_id,
                    table=c.table,
                    column=c.column,
                    target=pick.target,
                    transforms=transforms,
                    confidence=min(pick.confidence, 1.0),
                    evidence=pick.evidence,
                    alternatives=alts,
                    justification=sugg.get("justification", ""),
                )
            )
        return MappingFile(mappings=mappings)
