from pathlib import Path

import yaml

from tributary.connectors import load_sources
from tributary.llm import FakeLLM
from tributary.mapping.names import canonical_tokens
from tributary.model.io import MODEL_TEMPLATE, load_model, save_model
from tributary.model.propose import proposal_quality, propose_model
from tributary.models import CanonicalModel
from tributary.profile.profiler import profile_sources
from tributary.synth.dirtifier import load_truth

DEMO = Path(__file__).resolve().parents[1] / "demo"


def test_canonical_tokens():
    assert canonical_tokens("e_mail") == {"email"}
    assert canonical_tokens("Phone Number") == {"phone"}
    assert canonical_tokens("cust_no") == {"customer", "id"}
    assert canonical_tokens("post_code") == {"postcode"}
    assert canonical_tokens("surname") == {"last", "name"}
    assert canonical_tokens("Last Updated") == {"updated", "at"}


def test_template_and_demo_model_load(tmp_path):
    m = CanonicalModel.model_validate(yaml.safe_load(MODEL_TEMPLATE))
    assert m.entity("customer").timestamp_field == "updated_at"
    demo = load_model(DEMO / "model.yaml")
    assert {e.name for e in demo.entities} == {
        "customer",
        "contact",
        "order",
        "order_item",
        "payment",
    }
    assert demo.entity("order_item").key_fields == ["order_id", "line_no"]
    save_model(demo, tmp_path / "m.yaml")
    assert load_model(tmp_path / "m.yaml") == demo


def test_propose_offline_on_demo():
    profiles = profile_sources(load_sources(DEMO / "sources"))
    model = propose_model(profiles, FakeLLM())
    names = {e.name for e in model.entities}
    assert {"customer", "order", "payment"} <= names
    cust = model.entity("customer")
    assert cust.key == "customer_id" and "email" in cust.match_fields
    q = proposal_quality(model, load_truth(DEMO / "sources" / "ground_truth.json").column_truth)
    assert q["pair_precision"] >= 0.9 and q["f1"] >= 0.7
