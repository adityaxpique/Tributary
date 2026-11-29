"""Ablations: Fellegi–Sunter only vs + supervised LR vs + LLM adjudication.

Labels for the LR variant are *simulated reviewer answers* taken from the ground truth:
the most uncertain FS pairs (what active learning would show a human first) plus a random
sample of candidate pairs (so the model also sees easy cases). As in the real review flow,
labelled pairs also act as must-link / cannot-link constraints.
"""

from __future__ import annotations

import random
from typing import Any

from tributary.config import Config
from tributary.evaluate.er_eval import bcubed, pairwise_metrics
from tributary.llm import LLMClient, get_client
from tributary.models import EntityDef, StagedRecord
from tributary.resolve.adjudicate import LLMAdjudicator
from tributary.resolve.constraints import Constraints
from tributary.resolve.engine import ResolveOutput
from tributary.resolve.pipeline import resolve_entity


def simulated_labels(
    base: ResolveOutput,
    truth: dict[str, str],
    n_uncertain: int = 150,
    n_random: int = 150,
    seed: int = 7,
) -> Constraints:
    rng = random.Random(seed)
    scored = [d for d in base.pairs if d.method == "fs"]
    by_uncertainty = sorted(scored, key=lambda d: abs(d.score - 0.5))[:n_uncertain]
    chosen = {(d.uid_a, d.uid_b) for d in by_uncertainty}
    rest = [d for d in scored if (d.uid_a, d.uid_b) not in chosen]
    sample = rng.sample(rest, min(n_random, len(rest)))
    c = Constraints()
    for d in by_uncertainty + sample:
        if d.uid_a in truth and d.uid_b in truth:
            (c.must_link if truth[d.uid_a] == truth[d.uid_b] else c.cannot_link).add(
                frozenset((d.uid_a, d.uid_b))
            )
    return c


def _row(
    name: str, out: ResolveOutput, truth: dict[str, str], labels: int, llm_calls: int
) -> dict[str, Any]:
    pw = pairwise_metrics(out.cluster_of(), truth)
    b3 = bcubed(out.cluster_of(), truth)
    return {
        "variant": name,
        "precision": pw["precision"],
        "recall": pw["recall"],
        "f1": pw["f1"],
        "bcubed_f1": b3["f1"],
        "labels": labels,
        "llm_calls": llm_calls,
        "uncertain_pairs": out.stats["bands"]["uncertain"],
    }


def run_ablations(
    records: list[StagedRecord],
    entity: EntityDef,
    config: Config,
    truth: dict[str, str],
    llm: LLMClient | None = None,
    max_llm_calls: int = 200,
) -> list[dict[str, Any]]:
    rows = []
    base = resolve_entity(records, entity, config, method="fellegi_sunter")
    rows.append(_row("Fellegi–Sunter (unsupervised)", base, truth, 0, 0))

    labels = simulated_labels(base, truth)
    lr_out = resolve_entity(records, entity, config, constraints=labels, method="lr")
    rows.append(
        _row(f"+ supervised LR ({len(labels)} simulated labels)", lr_out, truth, len(labels), 0)
    )

    client = llm or get_client("fake")
    cfg = config.model_copy(deep=True)
    cfg.resolve.max_llm_calls = max_llm_calls
    adj = LLMAdjudicator(client)
    llm_out = resolve_entity(records, entity, cfg, adjudicator=adj, method="fellegi_sunter")
    rows.append(
        _row(
            f"+ {client.name} LLM adjudication (uncertain band)",
            llm_out,
            truth,
            0,
            llm_out.stats["llm_calls"],
        )
    )

    adj2 = LLMAdjudicator(client)
    both = resolve_entity(records, entity, cfg, constraints=labels, adjudicator=adj2, method="lr")
    rows.append(_row("+ LR + LLM adjudication", both, truth, len(labels), both.stats["llm_calls"]))
    return rows
