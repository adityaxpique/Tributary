from pathlib import Path

import pandas as pd
import pytest

from tributary.connectors import load_sources
from tributary.evaluate.mapping_eval import evaluate_mapping
from tributary.llm import FakeLLM
from tributary.mapping.candidates import MappingProposer, name_score, overlap_score, type_score
from tributary.mapping.io import auto_approve, load_mapping, merge_decisions, save_mapping
from tributary.mapping.pipeline import propose_mapping
from tributary.mapping.review import review_mappings
from tributary.model.io import load_model
from tributary.models import (
    CanonicalModel,
    ColumnProfile,
    EntityDef,
    FieldDef,
    Relationship,
    Table,
)
from tributary.profile.profiler import profile_sources
from tributary.synth.dirtifier import load_truth

DEMO = Path(__file__).resolve().parents[1] / "demo"


def _mini_model() -> CanonicalModel:
    return CanonicalModel(
        entities=[
            EntityDef(
                name="customer",
                key="customer_id",
                fields=[
                    FieldDef(name="customer_id", type="id"),
                    FieldDef(name="full_name", type="name"),
                    FieldDef(name="email", type="email"),
                    FieldDef(name="phone", type="phone"),
                ],
            ),
            EntityDef(
                name="payment",
                key="payment_id",
                fields=[
                    FieldDef(name="payment_id", type="id"),
                    FieldDef(name="customer_id", type="id"),
                    FieldDef(name="amount", type="money"),
                ],
            ),
        ],
        relationships=[
            Relationship(from_field="payment.customer_id", to_field="customer.customer_id")
        ],
    )


def _t(source, name, **cols) -> Table:
    return Table(
        source_id=source, name=name, columns=list(cols), rows=pd.DataFrame(cols, dtype=object)
    )


@pytest.fixture
def mini():
    crm = _t(
        "crm",
        "customers",
        cust_no=["C1", "C2", "C3"],
        full_name=["Murphy, Seán", "Kelly, Ann", "Byrne, Joe"],
        e_mail=["sean@x.ie", "ann@y.ie", "joe@z.ie"],
        tel=["087 123 4567", "086 765 4321", "085 111 2222"],
    )
    fin = _t(
        "fin",
        "Payments",
        **{
            "Payment ID": ["P1", "P2", "P3"],
            "Account No": ["A1", "A1", "A2"],
            "Amount Cents": ["1000", "2550", "999"],
        },
    )
    accts = _t(
        "fin",
        "Customer Accounts",
        **{
            "Account No": ["A1", "A2"],
            "Contact Name": ["Seán Murphy", "Ann Kelly"],
            "Email Address": ["sean@x.ie", "ann@y.ie"],
        },
    )
    tables = [crm, fin, accts]
    return tables, profile_sources(tables), _mini_model()


def test_name_score_synonyms():
    m = _mini_model()
    cust, pay = m.entity("customer"), m.entity("payment")
    names = ["customer", "payment"]
    assert name_score("e_mail", cust, cust.field("email"), names) == 1.0
    assert name_score("tel", cust, cust.field("phone"), names) == 1.0
    assert name_score("cust_no", cust, cust.field("customer_id"), names) == 1.0
    assert name_score("Account No", pay, pay.field("customer_id"), names) == 1.0
    assert name_score("Amount Cents", pay, pay.field("amount"), names) >= 0.75
    assert name_score("warehouse", cust, cust.field("email"), names) == 0.0


def test_type_score_and_overlap():
    prof = ColumnProfile(source_id="s", table="t", column="c", inferred_type="email")
    assert type_score(prof, FieldDef(name="email", type="email")) == 1.0
    assert type_score(prof, FieldDef(name="full_name", type="name")) == 0.0
    assert overlap_score({"a", "b"}, {"b", "c", "d"}) == 0.5
    assert overlap_score(set(), {"a"}) == 0.0


def test_mini_mapping_with_coherence(mini):
    tables, profiles, model = mini
    mf = MappingProposer(tables, profiles, model).propose()
    got = {m.key: m.target for m in mf.mappings}
    assert got["crm:customers:cust_no"] == "customer.customer_id"
    assert got["crm:customers:full_name"] == "customer.full_name"
    assert got["crm:customers:tel"] == "customer.phone"
    # the same header means different things in different tables
    assert got["fin:Customer Accounts:Account No"] == "customer.customer_id"
    assert got["fin:Payments:Account No"] == "payment.customer_id"
    assert got["fin:Customer Accounts:Contact Name"] == "customer.full_name"
    amt = mf.get("fin:Payments:Amount Cents")
    assert amt.target == "payment.amount" and [t.fn for t in amt.transforms] == ["cents_to_units"]
    name = mf.get("crm:customers:full_name")
    assert name.transforms[0].fn == "reorder_name"
    contact = mf.get("fin:Customer Accounts:Contact Name")
    assert contact.evidence["overlap"] == 1.0  # values overlap with the CRM names
    assert set(contact.evidence) >= {"name", "type", "overlap"}


def test_review_tui_scripted(mini, tmp_path):
    tables, profiles, model = mini
    mf = MappingProposer(tables, profiles, model).propose()
    keys = iter(["a", "i", "e", "to_float", "a"] + ["s"] * 20)
    stats = review_mappings(mf, tables, profiles, model, ask=lambda _: next(keys))
    assert stats["approved"] == 1 and stats["rejected"] == 1 and stats["edited"] == 1
    decided = [m for m in mf.mappings if m.decided_by == "human"]
    assert len(decided) == 3
    edited = next(m for m in decided if m.status == "edited")
    assert [t.fn for t in edited.transforms] == ["to_float"]
    # decisions persist through save/load and re-proposal
    path = tmp_path / "mapping.yaml"
    save_mapping(mf, path)
    reloaded = load_mapping(path)
    fresh = MappingProposer(tables, profiles, model).propose()
    merged = merge_decisions(fresh, reloaded)
    for m in decided:
        again = merged.get(m.key)
        assert again.status == m.status and again.target == m.target and again.decided_by == "human"


def test_auto_approve_only_above_threshold(mini):
    tables, profiles, model = mini
    mf = MappingProposer(tables, profiles, model).propose()
    n = auto_approve(mf, 0.9)
    assert n == sum(m.confidence >= 0.9 for m in mf.mappings)
    assert all(m.status == "proposed" for m in mf.mappings if m.confidence < 0.9)


def test_demo_mapping_recall():
    tables = load_sources(DEMO / "sources")
    profiles = profile_sources(tables)
    model = load_model(DEMO / "model.yaml")
    truth = load_truth(DEMO / "sources" / "ground_truth.json")
    heuristic = evaluate_mapping(propose_mapping(tables, profiles, model), truth, tables)
    assert heuristic["recall"] >= 0.9 and heuristic["precision"] >= 0.9
    with_llm = evaluate_mapping(
        propose_mapping(tables, profiles, model, llm=FakeLLM()), truth, tables
    )
    assert with_llm["recall"] >= 0.9
    assert with_llm["transform_accuracy"] >= 0.95
