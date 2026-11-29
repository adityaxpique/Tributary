"""Tests for the stable public API (Bidwise depends on these names and behaviours)."""

import pandas as pd
import pytest

import tributary
from tributary import (
    FieldRule,
    MatchConfig,
    MatchResult,
    explain_match,
    match_to_reference,
    normalise,
    resolve_dataframe,
)

REFERENCE = pd.DataFrame(
    {
        "company_num": ["IE100", "IE200", "IE300", "IE400", "IE500", "IE600"],
        "company_name": [
            "ACME IT SOLUTIONS LIMITED",
            "Ó Briain Engineering Teoranta",
            "Murphy & Sons DAC",
            "Liffey Print Unlimited Company",
            "Kelly Holdings Limited",
            "Atlantic Design PLC",
        ],
        "address_town": ["Dublin", "Galway", "Cork", "Dublin", "Limerick", "Sligo"],
    }
)

QUERY = pd.DataFrame(
    {
        "row_id": [1, 2, 3, 4, 5, 6],
        "supplier_name": [
            "Acme IT Solutions Ltd t/a Acme",  # Ltd vs LIMITED + trading name
            "O Briain Engineering Teo.",  # fada stripped + Teo.
            "Murphy and Sons D.A.C.",  # & vs and, dotted suffix
            "Kelly's Bakery",  # trading name only: should not match Kelly Holdings strongly
            "Totally Unknown Widgets Ltd",
            "Liffey Print UC",
        ],
        "town": ["Dublin", None, "Cork", "Limerick", "Athlone", "Dublin"],
    }
)

CONFIG = MatchConfig(
    fields=[
        FieldRule(
            query="supplier_name", reference="company_name", comparator="org_name", weight=1.0
        ),
        FieldRule(
            query="town",
            reference="address_town",
            comparator="token_set",
            weight=0.3,
            optional=True,
        ),
    ],
    blocking=["org_name_tokens", "org_name_phonetic"],
    method="fellegi_sunter",
    upper=0.85,
    lower=0.55,
)


def test_public_exports():
    for name in (
        "match_to_reference",
        "MatchConfig",
        "FieldRule",
        "MatchResult",
        "normalise",
        "resolve_dataframe",
        "explain_match",
    ):
        assert hasattr(tributary, name), name


def test_normalise_org_name_doc_example():
    assert normalise.org_name("ACME IT SOLUTIONS LIMITED t/a Acme") == normalise.OrgName(
        registered="acme it solutions", trading="acme"
    )


def test_match_to_reference_org_names():
    results = match_to_reference(
        QUERY, REFERENCE, CONFIG, query_id="row_id", reference_id="company_num"
    )
    assert [r.query_id for r in results] == [1, 2, 3, 4, 5, 6]
    by_q = {r.query_id: r for r in results}
    assert all(isinstance(r, MatchResult) for r in results)
    assert by_q[1].reference_id == "IE100" and by_q[1].decision == "match"
    assert by_q[2].reference_id == "IE200" and by_q[2].decision == "match"  # fadas + Teo.
    assert by_q[3].reference_id == "IE300" and by_q[3].decision == "match"  # & / D.A.C.
    assert by_q[6].reference_id == "IE400" and by_q[6].decision == "match"  # UC = Unlimited Company
    assert by_q[5].decision == "no_match" and by_q[5].reference_id is None
    assert by_q[4].decision != "match"
    r1 = by_q[1]
    assert 0 <= r1.score <= 1 and len(r1.candidates) <= 3
    assert r1.candidates[0].reference_id == "IE100"
    assert set(r1.features) == {"supplier_name", "town"}
    assert "weighted" in r1.explanation  # tiny input: EM falls back to weighted, and says so
    assert by_q[2].features["town"] is None  # optional field missing -> ignored, not 0


def test_weighted_method_and_missing_required_field():
    cfg = CONFIG.model_copy(update={"method": "weighted"})
    cfg.fields = [
        FieldRule(query="supplier_name", reference="company_name", comparator="org_name"),
        FieldRule(
            query="town",
            reference="address_town",
            comparator="token_set",
            weight=0.3,
            optional=False,
        ),
    ]
    res = {
        r.query_id: r
        for r in match_to_reference(
            QUERY, REFERENCE, cfg, query_id="row_id", reference_id="company_num"
        )
    }
    assert res[2].features["town"] == 0.0  # required + missing counts as disagreement
    assert res[1].reference_id == "IE100"


def test_lr_with_labels_and_fallback():
    labels = [
        (1, "IE100", True),
        (2, "IE200", True),
        (3, "IE300", True),
        (6, "IE400", True),
        (1, "IE200", False),
        (2, "IE300", False),
        (3, "IE100", False),
        (4, "IE500", False),
        (5, "IE600", False),
        (6, "IE500", False),
    ]
    cfg = CONFIG.model_copy(update={"method": "lr"})
    res = {
        r.query_id: r
        for r in match_to_reference(
            QUERY, REFERENCE, cfg, query_id="row_id", reference_id="company_num", labels=labels
        )
    }
    assert res[1].reference_id == "IE100"
    fallback = match_to_reference(
        QUERY, REFERENCE, cfg, query_id="row_id", reference_id="company_num", labels=labels[:2]
    )
    assert "used weighted" in fallback[0].explanation


def test_fellegi_sunter_used_on_larger_input():
    names = [
        f"{w} {t} Limited"
        for w in (
            "Atlantic",
            "Celtic",
            "Liffey",
            "Shannon",
            "Summit",
            "Western",
            "Harbour",
            "Emerald",
        )
        for t in ("Engineering", "Foods", "Print", "Design", "Motors", "Media")
    ]
    ref = pd.DataFrame({"id": range(len(names)), "name": names})
    qry = pd.DataFrame(
        {"qid": range(len(names)), "name": [n.replace("Limited", "Ltd").upper() for n in names]}
    )
    cfg = MatchConfig(
        fields=[FieldRule(query="name", comparator="org_name")], upper=0.85, lower=0.55
    )
    res = match_to_reference(qry, ref, cfg, query_id="qid", reference_id="id")
    assert sum(r.reference_id == r.query_id for r in res) >= 0.95 * len(res)
    assert res[0].explanation.startswith("fellegi_sunter")


def test_unknown_comparator_rejected():
    with pytest.raises(ValueError):
        match_to_reference(
            QUERY,
            REFERENCE,
            MatchConfig(
                fields=[
                    FieldRule(query="supplier_name", reference="company_name", comparator="magic")
                ]
            ),
        )


def test_resolve_dataframe_dedupes():
    df = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d", "e"],
            "name": ["Seán Murphy", "Sean Murphy", "MURPHY, SEAN", "Aoife Kelly", "Joe Byrne"],
            "email": ["sean@x.ie", "sean@x.ie", None, "aoife@y.ie", "joe@z.ie"],
        }
    )
    cfg = MatchConfig(
        fields=[
            FieldRule(query="name", comparator="name", weight=1.0),
            FieldRule(query="email", comparator="email", weight=1.0, optional=True),
        ],
        method="weighted",
        upper=0.85,
    )
    out = resolve_dataframe(df, cfg, id_column="id")
    clusters = dict(zip(out["id"], out["cluster_id"], strict=True))
    assert clusters["a"] == clusters["b"] == clusters["c"]
    assert len({clusters["a"], clusters["d"], clusters["e"]}) == 3
    assert out.loc[out["id"] == "a", "cluster_size"].item() == 3
    out2 = resolve_dataframe(df, cfg, id_column="id", labels=[("a", "c", False)])
    c2 = dict(zip(out2["id"], out2["cluster_id"], strict=True))
    assert c2["a"] != c2["c"]


def test_explain_match_text():
    res = match_to_reference(
        QUERY, REFERENCE, CONFIG, query_id="row_id", reference_id="company_num"
    )
    text = explain_match(res[0])
    assert "IE100" in text and "supplier_name" in text and "match" in text
