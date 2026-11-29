"""End-to-end offline run on the committed demo (brief §8 targets)."""

from pathlib import Path

import pytest

from tributary.config import Config
from tributary.connectors import load_sources
from tributary.evaluate.run import evaluate_run
from tributary.llm import FakeLLM
from tributary.mapping.io import auto_approve, save_mapping
from tributary.mapping.pipeline import propose_mapping
from tributary.model.io import load_model
from tributary.pipeline import RunOptions, run_resolve
from tributary.profile.profiler import profile_sources
from tributary.report.html import render_from_dir

DEMO = Path(__file__).resolve().parents[1] / "demo"


@pytest.fixture(scope="module")
def demo_metrics(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo_out")
    sources, model_path = DEMO / "sources", DEMO / "model.yaml"
    tables = load_sources(sources)
    mf = propose_mapping(
        tables, profile_sources(tables), load_model(model_path), Config(), FakeLLM()
    )
    mf.meta = {"sources": sources.as_posix(), "model": model_path.as_posix()}
    auto_approve(mf, 0.5)
    save_mapping(mf, out / "mapping.yaml")
    run_resolve(
        RunOptions(
            sources=sources,
            model_path=model_path,
            mapping_path=out / "mapping.yaml",
            out_dir=out,
            adjudicator="fake",
        )
    )
    return out, evaluate_run(out, sources / "ground_truth.json", ablations=False)


def test_demo_meets_targets(demo_metrics):
    _, m = demo_metrics
    assert m["mapping"]["proposed"]["recall"] >= 0.9
    assert m["matching"]["pairwise"]["f1"] >= 0.85
    assert m["matching"]["blocking"]["pairs_completeness"] >= 0.98
    assert m["golden"]["overall_lenient"] >= 0.85


def test_report_renders(demo_metrics):
    out, _ = demo_metrics
    path = render_from_dir(out)
    html = path.read_text(encoding="utf-8")
    for needle in (
        "<svg",
        "Column mapping",
        "Error analysis",
        "Example golden records",
        "Methodology",
    ):
        assert needle in html
    assert "<script" not in html and "http://" not in html.replace("http://www.w3.org", "")
