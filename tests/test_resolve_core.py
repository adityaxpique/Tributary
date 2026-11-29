import numpy as np
import pytest

from tributary.config import Config
from tributary.evaluate.er_eval import bcubed, blocking_recall, pairwise_metrics
from tributary.mapping.io import auto_approve
from tributary.mapping.pipeline import propose_mapping
from tributary.model.io import load_model
from tributary.profile.profiler import profile_sources
from tributary.resolve import normalisers as N
from tributary.resolve.cluster import average_linkage, cluster_records, connected_components
from tributary.resolve.compare import compare, to_level
from tributary.resolve.fellegi_sunter import FellegiSunter
from tributary.resolve.pipeline import resolve_entity
from tributary.standardise import standardise
from tributary.synth.company import generate_company
from tributary.synth.dirtifier import dirtify

# ---------------------------------------------------------------- normalisers


@pytest.mark.parametrize(
    "raw,registered,trading",
    [
        ("ACME IT SOLUTIONS LIMITED t/a Acme", "acme it solutions", "acme"),
        ("Acme IT Solutions Ltd.", "acme it solutions", None),
        ("Murphy & Sons DAC", "murphy and sons", None),
        ("Rees & Gay Veterinary D.A.C.", "rees and gay veterinary", None),
        ("Shannon Engineering Teoranta", "shannon engineering", None),
        ("Shannon Engineering Teo.", "shannon engineering", None),
        ("Celtic Foods Unlimited Company", "celtic foods", None),
        ("Liffey Print UC", "liffey print", None),
        ("Bord na Móna plc", "bord na mona", None),
        ("Óg Sport CLG", "og sport", None),
        ("Kelly Holdings Limited trading as Kelly's Bakery", "kelly holdings", "kellys bakery"),
        ("Atlantic Design LLP", "atlantic design", None),
    ],
)
def test_org_name(raw, registered, trading):
    assert N.org_name(raw) == N.OrgName(registered=registered, trading=trading)


def test_org_name_empty():
    assert N.org_name("") is None and N.org_name(None) is None


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Seán Murphy", "sean murphy"),
        ("Murphy, Seán", "sean murphy"),
        ("Dr. Bill O'Brien", "william obrien"),
        ("Liz Ó Briain", "elizabeth obriain"),
        ("Mrs Siobhán Ní Dhomhnaill", "siobhan nidhomhnaill"),
        ("PAT  KELLY", "patrick kelly"),
        ("Aoife Mac Mathúna", "aoife macmathuna"),
    ],
)
def test_person_name(raw, expected):
    assert N.person_name(raw) == expected


def test_contact_normalisers():
    assert N.email("  Sean.Murphy+news@Gmail.com ") == "sean.murphy+news@gmail.com"
    assert N.email("sean+news@x.ie", strip_plus=True) == "sean@x.ie"
    assert N.email("not-an-email") is None
    assert N.phone("087 123 4567") == "+353871234567"
    assert N.phone("rubbish") is None
    assert N.address("12 Main Street, Apartment 4") == "12 main st apt 4"
    assert N.extract_postcode("1 Main St, Dublin 2, D02 X285") == "D02X285"
    assert N.postcode("d02 x285") == "D02X285"
    assert N.date("25/12/2023") == "2023-12-25"
    assert N.soundex("Robert") == N.soundex("Rupert") == "R163"
    assert N.soundex("Tymczak") == "T522"


# ---------------------------------------------------------------- comparators


def test_comparators():
    assert compare("name", "sean murphy", "murphy sean") == 1.0  # swapped names
    assert compare("name", "sean murphy", "sean murphey") > 0.9
    assert compare("email", "a@x.ie", "a@x.ie") == 1.0
    assert compare("phone", "+353871234567", "+353861234567") == 0.8
    assert compare("postcode", "D02X285", "D02X286") == 0.6
    assert compare("address", "12 main st", "14 main st") < 0.7
    org = compare("org_name", N.org_name("Acme Ltd t/a Fizz"), N.org_name("Fizz"))
    assert org == 1.0
    assert compare("name", None, "x") is None
    assert (
        to_level("name", None) == -1 and to_level("name", 1.0) == 3 and to_level("name", 0.1) == 0
    )


# ---------------------------------------------------------------- Fellegi-Sunter


def test_fellegi_sunter_em_converges_and_separates():
    rng = np.random.default_rng(0)
    n_match, n_non = 300, 3000
    # 3 fields, levels 0..2; matches mostly agree, non-matches mostly disagree
    matches = np.stack([rng.choice(3, n_match, p=[0.05, 0.15, 0.8]) for _ in range(3)], axis=1)
    non = np.stack([rng.choice(3, n_non, p=[0.85, 0.1, 0.05]) for _ in range(3)], axis=1)
    levels = np.vstack([matches, non])
    random_pairs = np.stack([rng.choice(3, 5000, p=[0.9, 0.08, 0.02]) for _ in range(3)], axis=1)
    fs = FellegiSunter(fields=["a", "b", "c"], n_levels={"a": 3, "b": 3, "c": 3})
    fs.fit(levels, random_pairs)
    assert fs.converged
    assert abs(fs.lam - n_match / (n_match + n_non)) < 0.05
    p = fs.predict_proba(levels)
    assert p[:n_match].mean() > 0.8 and p[n_match:].mean() < 0.1
    assert fs.m["a"][2] > fs.u["a"][2]
    bits = fs.explain(np.array([2, 2, -1]))
    assert set(bits) == {"a", "b"} and bits["a"] > 0
    assert all(
        b >= a - 1e-6 for a, b in zip(fs.history, fs.history[1:], strict=False)
    )  # EM never decreases LL


# ---------------------------------------------------------------- clustering


def test_chain_splitting():
    # A~B and B~C are strong links, but A and C are clearly different people
    sims = {(0, 1): 0.95, (1, 2): 0.95, (0, 2): 0.02}

    def sim(i, j):
        return sims[(min(i, j), max(i, j))]

    assert connected_components(3, [(0, 1), (1, 2)]) == [[0, 1, 2]]
    out = cluster_records(3, [(0, 1), (1, 2)], sim, cohesion_threshold=0.5)
    groups = sorted(m for m, _, _ in out)
    assert len(groups) == 2 and [0, 1, 2] not in groups
    assert any(was_split for _, _, was_split in out)


def test_cohesive_cluster_is_kept_and_cannot_link_respected():
    def sim(i, j):
        return 0.9

    out = cluster_records(3, [(0, 1), (1, 2)], sim, cohesion_threshold=0.5)
    assert [m for m, _, _ in out] == [[0, 1, 2]]
    out = cluster_records(3, [(0, 1), (1, 2)], sim, cannot_link={frozenset((0, 2))})
    assert all(not {0, 2} <= set(m) for m, _, _ in out)
    assert average_linkage([0, 1], sim, 0.5, must_link={frozenset((0, 1))}) == [[0, 1]]


# ---------------------------------------------------------------- metrics


def test_er_metrics():
    truth = {"a": "1", "b": "1", "c": "1", "d": "2"}
    clusters = {"a": "x", "b": "x", "c": "y", "d": "y"}
    pw = pairwise_metrics(clusters, truth)
    assert pw["true_pairs"] == 3 and pw["predicted_pairs"] == 2 and pw["true_positive_pairs"] == 1
    assert pw["precision"] == 0.5 and pw["recall"] == round(1 / 3, 4)
    b3 = bcubed(clusters, truth)
    assert 0 < b3["precision"] < 1 and 0 < b3["recall"] < 1
    br = blocking_recall([("a", "b"), ("c", "d")], truth, truth)
    assert br["pairs_completeness"] == round(1 / 3, 4)


# ---------------------------------------------------------------- end to end on a small company


@pytest.fixture(scope="module")
def small_resolution(tmp_path_factory):
    out = tmp_path_factory.mktemp("small")
    truth = dirtify(generate_company(seed=21, n_customers=400), out, seed=21)
    from pathlib import Path

    from tributary.connectors import load_sources

    tables = load_sources(out)
    model = load_model(Path(__file__).resolve().parents[1] / "demo" / "model.yaml")
    mf = propose_mapping(tables, profile_sources(tables), model)
    auto_approve(mf, 0.5)
    staged = standardise(tables, mf, model)
    res = resolve_entity(staged.records["customer"], model.entity("customer"), Config())
    return res, truth.entity_truth["customer"]


def test_blocking_recall_on_small_generated_dataset(small_resolution):
    res, truth = small_resolution
    br = blocking_recall(res.candidate_pairs, truth, res.uids)
    assert br["pairs_completeness"] >= 0.98
    assert res.blocking.reduction_ratio > 0.9


def test_matching_quality_on_small_generated_dataset(small_resolution):
    res, truth = small_resolution
    assert pairwise_metrics(res.cluster_of(), truth)["f1"] >= 0.85
