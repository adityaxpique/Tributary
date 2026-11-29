"""LLM (or Fake) adjudication for the uncertain band only.

The LLM sees both records side by side plus the field similarities and returns
`{same_entity: bool, confidence: 0-1, reason: str}`. Calls are capped by the engine
(`max_llm_calls`) and cached by the client. The Fake adjudicator is a stricter
rule-based decision so the code path runs offline.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from tributary.llm import LLMClient, LLMError, register
from tributary.llm.anthropic_client import ADJUDICATION_MODEL
from tributary.resolve.compare import Prepared

SYSTEM = (
    "You are a meticulous data steward deciding whether two customer records from "
    "different business systems describe the same real-world person or business. Records "
    "can contain typos, nicknames (Bill = William), swapped first/last names, missing "
    "fields, accents stripped (Seán = Sean), legal-suffix variants (Ltd = Limited) and "
    "outdated contact details after a move. Two different people can share a common name. "
    'Reply with JSON only: {"same_entity": true|false, "confidence": 0-1, "reason": "..."}'
)


def fake_adjudicate(payload: dict[str, Any]) -> dict[str, Any]:
    """Stricter rules than the scorer: needs a strong identifier to say 'same'."""
    f = payload["features"]
    name = f.get("full_name")
    org = f.get("company_name")
    strong = [k for k in ("email", "phone") if f.get(k) == 1.0]
    place = f.get("postcode") == 1.0 and (f.get("address_line1") or 0) >= 0.8
    conflicts = [k for k in ("email", "phone", "postcode") if f.get(k) is not None and f[k] < 0.6]
    name_ok = name is not None and name >= 0.85
    if org is not None and org < 0.6:
        return {"same_entity": False, "confidence": 0.75, "reason": "business names clearly differ"}
    if name is not None and name < 0.7 and not (org and org >= 0.95):
        return {
            "same_entity": False,
            "confidence": 0.8,
            "reason": f"names differ (similarity {name:.2f})",
        }
    if name_ok and (strong or place):
        why = ", ".join(strong + (["address+postcode"] if place else []))
        return {"same_entity": True, "confidence": 0.85, "reason": f"name matches and {why} agree"}
    if strong and name is not None and name >= 0.75:
        return {
            "same_entity": True,
            "confidence": 0.7,
            "reason": f"{strong[0]} identical, name close",
        }
    rarity = payload.get("context", {}).get("name_count")
    if name is not None and name >= 0.97 and not conflicts and rarity is not None and rarity <= 3:
        return {
            "same_entity": True,
            "confidence": 0.65,
            "reason": f"identical, rare name (shared by only {rarity} records) and nothing conflicts",
        }
    if len(conflicts) >= 2:
        return {
            "same_entity": False,
            "confidence": 0.7,
            "reason": f"{', '.join(conflicts)} all disagree",
        }
    return {"same_entity": False, "confidence": 0.55, "reason": "not enough independent evidence"}


register("adjudicate")(fake_adjudicate)


class LLMAdjudicator:
    def __init__(self, llm: LLMClient, model: str | None = ADJUDICATION_MODEL) -> None:
        self.llm = llm
        self.model = model
        self.calls = 0
        self.failures = 0
        self._name_counts: Counter[str] = Counter()
        self._name_fields: list[str] = []

    def fit_context(self, prepared: list[Prepared], comparators: dict[str, str]) -> None:
        """Dataset-level context: how many records share each normalised name. A unique
        name agreeing exactly is strong evidence; 'John Murphy' agreeing is not."""
        self._name_fields = [f for f, c in comparators.items() if c == "name"]
        self._name_counts = Counter(
            p.values[f] for p in prepared for f in self._name_fields if p.values.get(f)
        )

    def _name_count(self, a: Prepared, b: Prepared) -> int | None:
        counts = [
            self._name_counts[p.values[f]]
            for p in (a, b)
            for f in self._name_fields
            if p.values.get(f)
        ]
        return max(counts) if counts else None

    def decide(
        self, a: Prepared, b: Prepared, feats: dict[str, float | None]
    ) -> tuple[bool, float, str] | None:
        payload = {
            "a": {k: v for k, v in a.raw.items() if v is not None},
            "b": {k: v for k, v in b.raw.items() if v is not None},
            "features": feats,
            "context": {"name_count": self._name_count(a, b)},
        }
        prompt = (
            f"Record A ({a.uid}):\n{json.dumps(payload['a'], ensure_ascii=False, indent=1)}\n\n"
            f"Record B ({b.uid}):\n{json.dumps(payload['b'], ensure_ascii=False, indent=1)}\n\n"
            f"Field similarities (0-1): {json.dumps(feats)}\n"
            f"Records in the dataset sharing this exact normalised name: {payload['context']['name_count']}\n"
            "Are these the same entity?"
        )
        self.calls += 1
        try:
            data = self.llm.complete_json("adjudicate", SYSTEM, prompt, payload, model=self.model)
            same = bool(data["same_entity"])
            conf = float(min(max(float(data.get("confidence", 0.5)), 0.0), 1.0))
            return same, conf, str(data.get("reason", ""))[:300]
        except (LLMError, KeyError, TypeError, ValueError):
            self.failures += 1
            return None
