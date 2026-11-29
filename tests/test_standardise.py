from pathlib import Path

import pandas as pd

from tributary.connectors import load_sources
from tributary.mapping.io import auto_approve
from tributary.mapping.pipeline import propose_mapping
from tributary.model.io import load_model
from tributary.models import ColumnMapping, MappingFile, Table, TransformStep
from tributary.profile.profiler import profile_sources
from tributary.standardise import read_staged, standardise, write_staged

DEMO = Path(__file__).resolve().parents[1] / "demo"


def _cm(col, target, *fns, status="approved"):
    return ColumnMapping(
        source_id="erp",
        table="orders",
        column=col,
        target=target,
        transforms=[TransformStep(fn=f, args=a) for f, a in fns],
        status=status,
    )


def test_standardise_small_table():
    model = load_model(DEMO / "model.yaml")
    rows = pd.DataFrame(
        {
            "order_no": ["SO-1", "SO-1", "SO-2", None],
            "line": ["1", "2", "1", "1"],
            "cust": ["E1", "E1", "E2", "E3"],
            "name": ["Ann Kelly", "Ann Kelly", "Joe Byrne", "X"],
            "price": ["€5.00", "€7.50", "free", "€1"],
            "junk": ["a", "b", "c", "d"],
            "later": ["x", "y", "z", "w"],
        },
        dtype=object,
    )
    table = Table(source_id="erp", name="orders", columns=list(rows.columns), rows=rows)
    mf = MappingFile(
        mappings=[
            _cm("order_no", "order.order_id", ("strip_whitespace", {})),
            _cm("line", "order_item.line_no", ("to_int", {})),
            _cm("cust", "customer.customer_id", ("strip_whitespace", {})),
            _cm("name", "customer.full_name", ("strip_whitespace", {})),
            _cm("price", "order_item.unit_price", ("strip_currency", {"symbol": "€"})),
            _cm("junk", "ignore", status="rejected"),
            _cm("later", "order.status", status="proposed"),
        ]
    )
    res = standardise([table], mf, model)
    rep = res.report
    assert rep.unmapped_columns == ["erp:orders:later"]
    assert rep.ignored_columns == ["erp:orders:junk"]
    assert rep.transform_errors == {"erp:orders:price": 1}
    orders = res.by_uid("order")
    assert set(orders) == {"erp:orders:SO-1", "erp:orders:SO-2"}
    # relationship propagation: order.customer_id <- customer.customer_id in the same row
    assert orders["erp:orders:SO-1"].fields["customer_id"] == "E1"
    assert "via relationship" in orders["erp:orders:SO-1"].provenance["customer_id"].transforms[-1]
    items = res.by_uid("order_item")
    assert set(items) == {"erp:orders:SO-1|1", "erp:orders:SO-1|2", "erp:orders:SO-2|1"}
    assert items["erp:orders:SO-1|2"].fields["unit_price"] == 7.5
    bad = items["erp:orders:SO-2|1"]
    assert bad.fields["unit_price"] is None and bad.provenance["unit_price"].error
    assert rep.tables["erp:orders"]["missing_key"] >= 1  # the row with no order_no
    customers = res.by_uid("customer")
    assert len(customers) == 3  # E1 collapsed from two rows


def test_every_staged_field_has_provenance_on_demo(tmp_path):
    tables = load_sources(DEMO / "sources")
    model = load_model(DEMO / "model.yaml")
    mf = propose_mapping(tables, profile_sources(tables), model)
    auto_approve(mf, 0.5)
    res = standardise(tables, mf, model)
    assert res.report.records["customer"] == 4770
    for recs in res.records.values():
        for r in recs:
            assert set(r.fields) <= set(r.provenance)
            for prov in r.provenance.values():
                assert prov.source_column.startswith(r.record_uid.rsplit(":", 1)[0])
    write_staged(res, tmp_path / "staged.jsonl")
    again = read_staged(tmp_path / "staged.jsonl")
    assert sum(len(v) for v in again.values()) == sum(len(v) for v in res.records.values())
