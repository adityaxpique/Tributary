from pathlib import Path

import numpy as np
import pytest

from tributary.config import Config
from tributary.connectors import load_sources
from tributary.evaluate.ablation import run_ablations
from tributary.llm import FakeLLM
from tributary.mapping.io import auto_approve
from tributary.mapping.pipeline import propose_mapping
from tributary.model.io import load_model
from tributary.models import PairDecision, StagedRecord
from tributary.profile.profiler import profile_sources
from tributary.resolve.adjudicate import LLMAdjudicator, fake_adjudicate
from tributary.resolve.compare import prepare
from tributary.resolve.constraints import Constraints, load_constraints, record_decision
from tributary.resolve.engine import Record, Resolver, ResolveSettings
from tributary.resolve.review import review_pairs, review_queue
from tributary.resolve.supervised import LogisticRegression, design_matrix
from tributary.standardise import standardise
from tributary.synth.company import generate_company
from tributary.synth.dirtifier import dirtify

DEMO = Path(__file__).resolve().parents[1] / "demo"
COMPARATORS = {"full_name": "name", "email": "email", "phone": "phone"}


def test_logistic_regression_tiny_separable():
    X = np.array([[0.0, 0.1], [0.2, 0.0], [0.1, 0.2], [0.9, 1.0], [1.0, 0.8], [0.8, 0.9]])
    y = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    lr = LogisticRegression(l2=0.01).fit(X, y)
    p = lr.predict_proba(X)
    assert (p[:3] < 0.2).all() and (p[3:] > 0.8).all()
    assert lr.iterations < 50


def test_design_matrix_levels_and_missing():
    X = design_matrix([{"full_name": 1.0, "email": None, "phone": 0.0}], COMPARATORS)
    # name level3 hot, email missing hot, phone level0 = all zeros
    assert X.sum() == 2.0


def _records():
    people = [
        ("a1", "s1", "Seán Murphy", "sean@x.ie", "087 123 4567"),
        ("a2", "s2", "Sean Murphy", "sean@x.ie", None),
        ("b1", "s1", "Ann Kelly", "ann@y.ie", "086 000 1111"),
        ("b2", "s2", "Anne Kelly", None, "086 000 1111"),
        ("c1", "s1", "Joe Byrne", "joe@z.ie", "085 222 3333"),
        ("c2", "s2", "Mary Byrne", "mary@z.ie", "085 999 8888"),
    ]
    return [
        Record(uid=u, source_id=s, fields={"full_name": n, "email": e, "phone": p})
        for u, s, n, e, p in people
    ]


def test_constraints_override_the_scorer(tmp_path):
    settings = ResolveSettings(comparators=COMPARATORS, random_pairs=200)
    base = Resolver(settings).run(_records())
    clusters = base.cluster_of()
    assert clusters["a1"] == clusters["a2"]
    path = tmp_path / "decisions.jsonl"
    record_decision(path, "a1", "a2", "different")
    record_decision(path, "c1", "c2", "same")
    cons = load_constraints(path)
    out = Resolver(settings).run(_records(), constraints=cons)
    clusters = out.cluster_of()
    assert clusters["a1"] != clusters["a2"]
    assert clusters["c1"] == clusters["c2"]
    human = [d for d in out.pairs if d.method == "human"]
    assert len(human) == 2
    # later decisions win
    record_decision(path, "a1", "a2", "same")
    assert load_constraints(path).label("a2", "a1") is True
    with pytest.raises(ValueError):
        record_decision(path, "a1", "a2", "maybe")


def test_fake_adjudicator_rules():
    same = fake_adjudicate({"features": {"full_name": 0.95, "email": 1.0}})
    assert same["same_entity"] and same["confidence"] > 0.8
    diff = fake_adjudicate({"features": {"full_name": 0.5, "email": 0.6}})
    assert not diff["same_entity"]
    rare = fake_adjudicate({"features": {"full_name": 1.0}, "context": {"name_count": 2}})
    common = fake_adjudicate({"features": {"full_name": 1.0}, "context": {"name_count": 9}})
    assert rare["same_entity"] and not common["same_entity"]


def test_llm_adjudicator_uses_fake_llm_and_counts_calls():
    llm = FakeLLM()
    adj = LLMAdjudicator(llm)
    a = prepare(
        "x", "s1", {"full_name": "Seán Murphy", "email": "s@x.ie", "phone": None}, COMPARATORS
    )
    b = prepare(
        "y", "s2", {"full_name": "Sean Murphy", "email": "s@x.ie", "phone": None}, COMPARATORS
    )
    adj.fit_context([a, b], COMPARATORS)
    same, conf, reason = adj.decide(a, b, {"full_name": 1.0, "email": 1.0})
    assert same and 0 < conf <= 1 and reason
    assert adj.calls == 1 and llm.calls == 1


def test_adjudication_capped_by_max_llm_calls():
    settings = ResolveSettings(
        comparators=COMPARATORS, random_pairs=200, upper=0.999, lower=0.0, max_llm_calls=2
    )
    out = Resolver(settings).run(_records(), adjudicator=LLMAdjudicator(FakeLLM()))
    assert out.stats["llm_calls"] <= 2
    assert sum(d.method == "llm" for d in out.pairs) <= 2


def test_review_tui_records_decisions(tmp_path):
    pairs = [
        PairDecision(
            uid_a="a", uid_b="b", score=0.55, band="uncertain", features={"full_name": 0.9}
        ),
        PairDecision(
            uid_a="a", uid_b="c", score=0.8, band="uncertain", features={"full_name": 0.7}
        ),
        PairDecision(uid_a="b", uid_b="c", score=0.99, band="match"),
    ]
    recs = {
        u: StagedRecord(entity="customer", record_uid=u, source_id="s", fields={"full_name": n})
        for u, n in (("a", "Ann Kelly"), ("b", "Anne Kelly"), ("c", "Joe Byrne"))
    }
    queue = review_queue(pairs, Constraints())
    assert [d.uid_b for d in queue] == ["b", "c"]  # most uncertain first, match band excluded
    keys = iter(["y", "n"])
    path = tmp_path / "decisions.jsonl"
    stats = review_pairs(pairs, recs, path, Constraints(), ask=lambda _: next(keys))
    assert stats == {"same": 1, "different": 1, "skipped": 0}
    cons = load_constraints(path)
    assert cons.label("a", "b") is True and cons.label("a", "c") is False
    assert review_queue(pairs, cons) == []


def test_ablation_numbers_produced(tmp_path):
    truth = dirtify(generate_company(seed=5, n_customers=300), tmp_path, seed=5)
    tables = load_sources(tmp_path)
    model = load_model(DEMO / "model.yaml")
    mf = propose_mapping(tables, profile_sources(tables), model)
    auto_approve(mf, 0.5)
    staged = standardise(tables, mf, model)
    rows = run_ablations(
        staged.records["customer"],
        model.entity("customer"),
        Config(),
        truth.entity_truth["customer"],
    )
    assert len(rows) == 4
    assert all(0 <= r["f1"] <= 1 for r in rows)
    assert rows[0]["llm_calls"] == 0 and rows[2]["llm_calls"] > 0
    assert rows[1]["labels"] > 0
