import sqlite3
from pathlib import Path

import pytest

from tributary.config import Config
from tributary.golden import Candidate, build_golden, pick
from tributary.lineage import explain
from tributary.mapping.io import auto_approve, save_mapping
from tributary.mapping.pipeline import propose_mapping
from tributary.model.io import load_model
from tributary.models import (
    CanonicalModel,
    Cluster,
    EntityDef,
    FieldDef,
    FieldProvenance,
    StagedRecord,
)
from tributary.pipeline import RunOptions, run_resolve
from tributary.profile.profiler import profile_sources
from tributary.synth.company import generate_company
from tributary.synth.dirtifier import dirtify

DEMO = Path(__file__).resolve().parents[1] / "demo"
PRIORITY = ["finance", "crm", "erp"]


def _cand(uid, source, value, ts=None, completeness=1):
    rec = StagedRecord(entity="customer", record_uid=uid, source_id=source, fields={})
    return Candidate(
        uid=uid, source_id=source, value=value, timestamp=ts, completeness=completeness, record=rec
    )


def test_most_recent():
    win, rule = pick(
        [_cand("a", "crm", "old@x.ie", "2023-01-01"), _cand("b", "erp", "new@x.ie", "2024-06-01")],
        "most_recent",
        "email",
        PRIORITY,
    )
    assert win.uid == "b" and rule == "most_recent"


def test_most_recent_falls_back_without_timestamps():
    win, rule = pick(
        [_cand("a", "crm", "x"), _cand("b", "erp", "x"), _cand("c", "finance", "y")],
        "most_recent",
        "string",
        PRIORITY,
    )
    assert win.value == "x" and "no timestamps" in rule


def test_source_priority():
    win, _ = pick(
        [_cand("a", "crm", "1 Main St"), _cand("b", "finance", "2 Main St")],
        "source_priority",
        "address",
        PRIORITY,
    )
    assert win.uid == "b"


def test_most_complete():
    win, _ = pick(
        [_cand("a", "crm", "x", completeness=3), _cand("b", "finance", "y", completeness=7)],
        "most_complete",
        "string",
        PRIORITY,
    )
    assert win.uid == "b"


def test_most_frequent_groups_normalised_values_and_prefers_accents():
    cands = [
        _cand("a", "crm", "Seán Murphy"),
        _cand("b", "erp", "Sean Murphy"),
        _cand("c", "finance", "SEAN MURPHY"),
        _cand("d", "crm", "Joe Bloggs"),
    ]
    win, rule = pick(cands, "most_frequent", "name", PRIORITY)
    assert win.value == "Seán Murphy" and rule == "most_frequent"
    orgs = [
        _cand("a", "crm", "Acme Ltd"),
        _cand("b", "erp", "Acme Limited"),
        _cand("c", "finance", "Other Co"),
    ]
    assert pick(orgs, "most_frequent", "org_name", PRIORITY)[0].value == "Acme Limited"


def test_longest_and_unknown_rule():
    win, _ = pick(
        [_cand("a", "crm", "12 Main St"), _cand("b", "erp", "12 Main Street")],
        "longest",
        "address",
        PRIORITY,
    )
    assert win.uid == "b"
    with pytest.raises(ValueError):
        pick([_cand("a", "crm", "x")], "coin_flip", "string", PRIORITY)


def test_build_golden_lineage_and_overrides():
    ent = EntityDef(
        name="customer",
        key="customer_id",
        timestamp_field="updated_at",
        fields=[
            FieldDef(name="customer_id", type="id"),
            FieldDef(name="email", type="email"),
            FieldDef(name="updated_at", type="datetime"),
        ],
    )
    model = CanonicalModel(entities=[ent], source_priority=PRIORITY)

    def rec(uid, src, email, ts):
        return StagedRecord(
            entity="customer",
            record_uid=uid,
            source_id=src,
            fields={"customer_id": uid, "email": email, "updated_at": ts},
            provenance={
                "email": FieldProvenance(
                    source_column=f"{src}:t:mail",
                    raw_value=email.upper(),
                    transforms=["normalise_email"],
                )
            },
        )

    records = {
        r.record_uid: r
        for r in (
            rec("u1", "crm", "old@x.ie", "2023-01-01"),
            rec("u2", "finance", "new@x.ie", "2024-01-01"),
        )
    }
    g = build_golden(
        [Cluster(cluster_id="c1", entity="customer", member_uids=["u1", "u2"])], records, ent, model
    )[0]
    assert g.fields["email"] == "new@x.ie"
    lin = g.field_lineage["email"]
    assert lin.winning_uid == "u2" and lin.rule == "most_recent"
    assert lin.raw_value == "NEW@X.IE" and lin.transforms == ["normalise_email"]
    assert lin.alternatives[0]["value"] == "old@x.ie"
    cfg = Config()
    cfg.resolve.survivorship = {"customer.email": "source_priority"}
    g2 = build_golden(
        [Cluster(cluster_id="c1", entity="customer", member_uids=["u1", "u2"])],
        records,
        ent,
        model,
        cfg,
    )[0]
    assert g2.field_lineage["email"].rule == "source_priority" and g2.fields["email"] == "new@x.ie"


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    base = tmp_path_factory.mktemp("e2e")
    src = base / "sources"
    dirtify(generate_company(seed=9, n_customers=200), src, seed=9)
    from tributary.connectors import load_sources

    tables = load_sources(src)
    model = load_model(DEMO / "model.yaml")
    mf = propose_mapping(tables, profile_sources(tables), model)
    auto_approve(mf, 0.5)
    save_mapping(mf, base / "mapping.yaml")
    out = base / "out"
    summary = run_resolve(
        RunOptions(
            sources=src,
            model_path=DEMO / "model.yaml",
            mapping_path=base / "mapping.yaml",
            out_dir=out,
            adjudicator="fake",
        )
    )
    return out, summary


def test_unified_sqlite_tables(run_dir):
    out, summary = run_dir
    con = sqlite3.connect(out / "unified.sqlite")
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"customer", "contact", "order", "order_item", "payment", "xref", "lineage"} <= tables
    n_xref = con.execute("SELECT COUNT(*) FROM xref WHERE entity='customer'").fetchone()[0]
    assert n_xref == summary["resolve"]["customer"]["records"]
    # every payment's customer_id was translated to a golden customer id
    bad = con.execute(
        "SELECT COUNT(*) FROM payment p LEFT JOIN customer c ON p.customer_id = c.golden_id WHERE c.golden_id IS NULL"
    ).fetchone()[0]
    assert bad == 0
    con.close()
    assert (out / "csv" / "customer.csv").exists() and (out / "lineage.jsonl").exists()


def test_explain_returns_full_chain(run_dir):
    out, _ = run_dir
    con = sqlite3.connect(out / "unified.sqlite")
    gid = con.execute(
        "SELECT golden_id FROM customer WHERE source_records >= 2 AND email IS NOT NULL LIMIT 1"
    ).fetchone()[0]
    con.close()
    res = explain(out, "customer", gid, "email")
    f = res["fields"]["email"]
    assert set(f) == {
        "value",
        "rule",
        "winning_uid",
        "source_column",
        "raw_value",
        "transforms",
        "alternatives",
    }
    assert f["winning_uid"] in res["member_uids"]
    assert f["source_column"] and f["transforms"] and f["rule"]
    assert len(res["member_uids"]) >= 2
    with pytest.raises(KeyError):
        explain(out, "customer", "G-999999")
