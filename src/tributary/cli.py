"""Tributary command-line interface (`trib`)."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

app = typer.Typer(
    help="Tributary: unify messy multi-source data into one explainable model.",
    no_args_is_help=True,
)
synth_app = typer.Typer(
    help="Generate a synthetic company and messy sources.", no_args_is_help=True
)
app.add_typer(synth_app, name="synth")
console = Console()


@app.command()
def version() -> None:
    """Print the version."""
    from tributary import __version__

    console.print(__version__)


# ---------------------------------------------------------------- synth


@synth_app.command("company")
def synth_company(
    seed: int = typer.Option(7, help="Random seed."),
    customers: int = typer.Option(2000, help="Number of customers."),
    out: Path = typer.Option(Path("demo/clean"), "-o", "--out", help="Output directory."),
) -> None:
    """Generate a clean fictional company (CSV tables)."""
    from tributary.synth.company import generate_company, write_company

    tables = generate_company(seed=seed, n_customers=customers)
    write_company(tables, out)
    for name, df in tables.items():
        console.print(f"  {name:<12} {len(df):>6} rows")
    console.print(f"[green]clean company written to {out}[/green]")


@synth_app.command("dirty")
def synth_dirty(
    clean: Path = typer.Option(Path("demo/clean"), help="Clean company directory."),
    profile: str = typer.Option("medium", help="light | medium | heavy"),
    seed: int = typer.Option(7, help="Random seed."),
    out: Path = typer.Option(Path("demo/sources"), "-o", "--out", help="Output directory."),
) -> None:
    """Split the clean company into messy CRM / ERP / finance sources + ground truth."""
    from tributary.synth.company import read_company
    from tributary.synth.dirtifier import dirtify

    truth = dirtify(read_company(clean), out, profile=profile, seed=seed)
    console.print(f"[green]sources written to {out}[/green]")
    console.print("mess injected: " + ", ".join(f"{k}={v}" for k, v in truth.mess_log.items()))


@synth_app.command("from-olist")
def synth_from_olist(
    olist_dir: Path = typer.Option(Path("data/olist"), help="Directory with Olist CSVs."),
    profile: str = typer.Option("medium"),
    seed: int = typer.Option(7),
    out: Path = typer.Option(Path("data/olist_sources"), "-o", "--out"),
) -> None:
    """Build the three-source split from Olist CSVs (if you have downloaded them)."""
    from tributary.synth.dirtifier import dirtify
    from tributary.synth.olist import olist_available, olist_to_company

    if not olist_available(olist_dir):
        console.print(f"[yellow]Olist CSVs not found in {olist_dir}; see README.[/yellow]")
        raise typer.Exit(1)
    dirtify(olist_to_company(olist_dir, seed=seed), out, profile=profile, seed=seed)
    console.print(f"[green]sources written to {out}[/green]")


# ---------------------------------------------------------------- init / model

model_app = typer.Typer(help="Canonical model commands.", no_args_is_help=True)
app.add_typer(model_app, name="model")


@app.command()
def init(
    directory: Path = typer.Argument(Path("."), help="Where to write the templates."),
    force: bool = typer.Option(False, help="Overwrite existing files."),
) -> None:
    """Scaffold a model.yaml template and a tributary.yaml config."""
    from tributary.model.io import CONFIG_TEMPLATE, MODEL_TEMPLATE

    directory.mkdir(parents=True, exist_ok=True)
    for name, text in (("model.yaml", MODEL_TEMPLATE), ("tributary.yaml", CONFIG_TEMPLATE)):
        path = directory / name
        if path.exists() and not force:
            console.print(f"[yellow]{path} exists; skipping (use --force)[/yellow]")
            continue
        path.write_text(text, encoding="utf-8")
        console.print(f"[green]wrote {path}[/green]")


@model_app.command("propose")
def model_propose(
    profiles_path: Path = typer.Argument(Path("profiles.json")),
    out: Path = typer.Option(Path("model.proposed.yaml"), "-o", "--out"),
    llm: str = typer.Option("fake", help="fake | anthropic"),
    truth: Path | None = typer.Option(None, help="ground_truth.json to score the proposal."),
) -> None:
    """Propose a canonical model from profiles (LLM or rule-based Fake). Edit before use!"""
    from tributary.llm import get_client
    from tributary.model.io import save_model
    from tributary.model.propose import proposal_quality, propose_model
    from tributary.profile.profiler import load_profiles

    model = propose_model(load_profiles(profiles_path), get_client(llm))
    header = f"# PROPOSED by `trib model propose` ({llm}). Review and edit before committing.\n"
    save_model(model, out, header=header)
    for e in model.entities:
        console.print(
            f"[bold]{e.name}[/bold] key={e.key} fields={len(e.fields)} match={e.match_fields}"
        )
        console.print(f"   {e.justification}")
    if truth:
        from tributary.synth.dirtifier import load_truth

        q = proposal_quality(model, load_truth(truth).column_truth)
        console.print(f"proposal quality vs ground truth: {q}")
    console.print(f"[green]proposal written to {out}[/green]")


# ---------------------------------------------------------------- profile


@app.command()
def profile(
    sources: Path = typer.Argument(Path("demo/sources"), help="Directory of source files."),
    out: Path = typer.Option(Path("profiles.json"), "-o", "--out"),
    quiet: bool = typer.Option(False, "--quiet", "-q"),
) -> None:
    """Profile every source table (types, nulls, uniqueness, patterns)."""
    from tributary.connectors import load_sources
    from tributary.profile.profiler import print_profiles, profile_sources, save_profiles

    profiles = profile_sources(load_sources(sources))
    save_profiles(profiles, out)
    if not quiet:
        print_profiles(profiles, console)
    console.print(f"[green]profiles written to {out}[/green]")


# ---------------------------------------------------------------- map

map_app = typer.Typer(
    help="Map source columns onto the canonical model.", invoke_without_command=True
)
app.add_typer(map_app, name="map")


@map_app.callback()
def map_cmd(
    ctx: typer.Context,
    sources: Path = typer.Option(Path("demo/sources"), help="Directory of source files."),
    model_path: Path = typer.Option(Path("demo/model.yaml"), "--model", help="model.yaml"),
    out: Path = typer.Option(Path("mapping.yaml"), "-o", "--out"),
    llm: str = typer.Option("fake", help="Suggestion source: fake | anthropic | none"),
    auto_approve: bool = typer.Option(False, "--auto-approve", help="Approve confident proposals."),
    threshold: float | None = typer.Option(
        None, help="Auto-approve threshold (default from config: 0.9)."
    ),
    config_path: Path | None = typer.Option(None, "--config"),
) -> None:
    """Propose column → field mappings (with confidence + evidence) and write mapping.yaml."""
    if ctx.invoked_subcommand is not None:
        return
    from tributary.config import load_config
    from tributary.connectors import load_sources
    from tributary.llm import get_client
    from tributary.mapping.io import auto_approve as do_auto_approve
    from tributary.mapping.io import load_mapping, merge_decisions, save_mapping
    from tributary.mapping.pipeline import propose_mapping
    from tributary.model.io import load_model
    from tributary.profile.profiler import profile_sources

    config = load_config(config_path)
    tables = load_sources(sources)
    profiles = profile_sources(tables)
    model = load_model(model_path)
    client = None if llm == "none" else get_client(llm)
    mf = propose_mapping(tables, profiles, model, config, client)
    mf.meta = {"sources": sources.as_posix(), "model": model_path.as_posix()}
    mf = merge_decisions(mf, load_mapping(out) if out.exists() else None)
    approved = 0
    if auto_approve:
        approved = do_auto_approve(
            mf, threshold if threshold is not None else config.mapping.auto_approve_threshold
        )
    save_mapping(mf, out)
    _print_mapping_summary(mf)
    pending = sum(m.status == "proposed" for m in mf.mappings)
    console.print(
        f"[green]{len(mf.mappings)} mappings written to {out}[/green] "
        f"(auto-approved {approved}, pending review {pending}; run `trib map review {out}`)"
    )


def _print_mapping_summary(mf) -> None:
    from rich.table import Table as RichTable

    rt = RichTable(title="mapping proposals", title_justify="left")
    for col in ("column", "target", "conf", "status", "transforms"):
        rt.add_column(col, overflow="fold")
    for m in mf.mappings:
        rt.add_row(
            m.key,
            m.target,
            f"{m.confidence:.2f}",
            m.status,
            " | ".join(str(t) for t in m.transforms),
        )
    console.print(rt)


@map_app.command("review")
def map_review(
    mapping_path: Path = typer.Argument(Path("mapping.yaml")),
    all_: bool = typer.Option(False, "--all", help="Also revisit already-decided mappings."),
) -> None:
    """Interactively approve / change / ignore proposed mappings."""
    from tributary.config import load_config
    from tributary.connectors import load_sources
    from tributary.mapping.io import load_mapping, save_mapping
    from tributary.mapping.review import review_mappings
    from tributary.model.io import load_model
    from tributary.profile.profiler import profile_sources

    mf = load_mapping(mapping_path)
    tables = load_sources(Path(mf.meta.get("sources", "demo/sources")))
    model = load_model(Path(mf.meta.get("model", "demo/model.yaml")))
    stats = review_mappings(
        mf,
        tables,
        profile_sources(tables),
        model,
        console,
        include_decided=all_,
        region=load_config().default_region,
    )
    save_mapping(mf, mapping_path)
    console.print(f"[green]saved {mapping_path}[/green] {stats}")


# ---------------------------------------------------------------- resolve / explain

resolve_app = typer.Typer(
    help="Resolve entities and build golden records.", invoke_without_command=True
)
app.add_typer(resolve_app, name="resolve")


@resolve_app.callback()
def resolve_cmd(
    ctx: typer.Context,
    sources: Path = typer.Option(Path("demo/sources")),
    model_path: Path = typer.Option(Path("demo/model.yaml"), "--model"),
    mapping_path: Path = typer.Option(Path("mapping.yaml"), "--mapping"),
    out: Path = typer.Option(Path("out"), "-o", "--out"),
    llm: str = typer.Option("none", help="Adjudicate the uncertain band: none | fake | anthropic"),
    max_llm_calls: int | None = typer.Option(None, help="Cap on adjudication calls (default 200)."),
    method: str | None = typer.Option(
        None, help="fellegi_sunter | lr | auto (lr when >= 50 labels)"
    ),
    config_path: Path | None = typer.Option(None, "--config"),
) -> None:
    """Standardise, match, cluster and build golden records with lineage into OUT/."""
    if ctx.invoked_subcommand is not None:
        return
    from tributary.config import load_config
    from tributary.pipeline import RunOptions, run_resolve

    summary = run_resolve(
        RunOptions(
            sources=sources,
            model_path=model_path,
            mapping_path=mapping_path,
            out_dir=out,
            config=load_config(config_path),
            adjudicator=llm,
            max_llm_calls=max_llm_calls,
            method=method,
        )
    )
    rep = summary["standardise"]
    if rep["unmapped_columns"]:
        console.print(
            f"[yellow]unmapped / unreviewed columns (not used): {', '.join(rep['unmapped_columns'])}[/yellow]"
        )
    if rep["transform_errors"]:
        console.print(f"[yellow]transform errors: {rep['transform_errors']}[/yellow]")
    for ent, st in summary["resolve"].items():
        line = f"  {ent:<11} records={st['records']:<6} clusters={st['clusters']:<6} method={st['method']}"
        if "bands" in st:
            b = st["bands"]
            line += (
                f" pairs={st['candidate_pairs']} match/uncertain/non={b['match']}/{b['uncertain']}/{b['non_match']}"
                f" llm={st['llm_calls']} human={st['human_decisions']}"
            )
        console.print(line)
    console.print(
        f"[green]unified model written to {out}/unified.sqlite[/green] ({summary['seconds']}s)"
    )


@resolve_app.command("review")
def resolve_review(
    out: Path = typer.Argument(Path("out")),
    entity: str = typer.Option("customer"),
    limit: int | None = typer.Option(None, help="Stop after N pairs."),
) -> None:
    """Label uncertain pairs (most uncertain first); answers persist in OUT/decisions.jsonl."""
    from tributary.output import read_pairs
    from tributary.resolve.constraints import load_constraints
    from tributary.resolve.review import review_pairs
    from tributary.standardise import read_staged

    pairs = read_pairs(out / f"pairs_{entity}.csv")
    records = {r.record_uid: r for r in read_staged(out / "staged.jsonl").get(entity, [])}
    decisions = out / "decisions.jsonl"
    stats = review_pairs(
        pairs, records, decisions, load_constraints(decisions), console, limit=limit
    )
    console.print(
        f"[green]{stats}[/green] - re-run `trib resolve` to apply (labels also train the LR)."
    )


@app.command()
def explain(
    entity: str = typer.Argument(..., help="Entity name, e.g. customer"),
    golden_id: str = typer.Argument(..., help="Golden id, e.g. G-000123"),
    field: str | None = typer.Argument(None, help="One field (default: all)"),
    out: Path = typer.Option(Path("out"), "--out"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Explain a golden record field: value <- rule <- source record <- raw value <- transforms."""
    import json

    from tributary.lineage import explain as do_explain
    from tributary.lineage import print_explanation

    result = do_explain(out, entity, golden_id, field)
    if as_json:
        console.print_json(json.dumps(result, default=str))
    else:
        print_explanation(result, console)


# ---------------------------------------------------------------- evaluate / report / demo


@app.command()
def evaluate(
    out: Path = typer.Argument(Path("out")),
    truth: Path = typer.Option(Path("demo/sources/ground_truth.json"), help="ground_truth.json"),
    ablations: bool = typer.Option(
        True, help="Also run FS / LR / LLM ablations (~10s on the demo)."
    ),
) -> None:
    """Score a resolve run against ground truth -> OUT/metrics.json."""
    from tributary.evaluate.run import evaluate_run

    m = evaluate_run(out, truth, ablations=ablations)
    _print_headline(m)
    console.print(f"[green]metrics written to {out}/metrics.json[/green]")


def _print_headline(m: dict) -> None:
    mp, pw, b3, bl, g = (
        m["mapping"]["proposed"],
        m["matching"]["pairwise"],
        m["matching"]["bcubed"],
        m["matching"]["blocking"],
        m["golden"],
    )
    console.print(
        f"mapping   P {mp['precision']:.3f}  R {mp['recall']:.3f}  transforms {mp['transform_accuracy']:.3f}\n"
        f"matching  pairwise P {pw['precision']:.3f}  R {pw['recall']:.3f}  F1 {pw['f1']:.3f} | B3 F1 {b3['f1']:.3f}\n"
        f"blocking  recall {bl['pairs_completeness']:.4f}  reduction ratio {bl['reduction_ratio']:.4f}\n"
        f"golden    field accuracy lenient {g['overall_lenient']:.3f}  strict {g['overall_strict']:.3f}"
    )
    for a in m.get("ablations") or []:
        console.print(
            f"  ablation  {a['variant']:<48} F1 {a['f1']:.3f}  labels {a['labels']:<4} llm calls {a['llm_calls']}"
        )


@app.command()
def report(
    out: Path = typer.Argument(Path("out")),
    open_: bool = typer.Option(False, "--open", help="Open the report in a browser."),
) -> None:
    """Render OUT/metrics.json into OUT/report.html (single file, inline SVG)."""
    from tributary.report.html import render_from_dir

    path = render_from_dir(out)
    console.print(f"[green]report written to {path}[/green]")
    if open_:
        import webbrowser

        webbrowser.open(path.resolve().as_uri())


@app.command("demo-data")
def demo_data(
    seed: int = typer.Option(7),
    customers: int = typer.Option(2000),
    profile: str = typer.Option("medium"),
    out: Path = typer.Option(Path("demo")),
) -> None:
    """Regenerate the demo: clean company + messy sources + ground truth."""
    from tributary.synth.company import generate_company, write_company
    from tributary.synth.dirtifier import dirtify

    write_company(generate_company(seed=seed, n_customers=customers), out / "clean")
    from tributary.synth.company import read_company

    truth = dirtify(read_company(out / "clean"), out / "sources", profile=profile, seed=seed)
    console.print(
        f"[green]demo data written to {out}[/green] ({sum(truth.mess_log.values())} mess injections)"
    )


@app.command()
def demo(
    sources: Path = typer.Option(Path("demo/sources")),
    model_path: Path = typer.Option(Path("demo/model.yaml"), "--model"),
    out: Path = typer.Option(Path("out")),
    llm: bool = typer.Option(
        False, "--llm", help="Use Claude for suggestions + adjudication (needs ANTHROPIC_API_KEY)."
    ),
    max_llm_calls: int = typer.Option(200),
    threshold: float = typer.Option(0.5, help="Auto-approve threshold for this unattended run."),
    open_: bool = typer.Option(False, "--open"),
) -> None:
    """End to end, unattended: profile -> map (auto-approve) -> resolve -> evaluate -> report."""
    from tributary.config import load_config
    from tributary.connectors import load_sources
    from tributary.evaluate.run import evaluate_run
    from tributary.llm import get_client
    from tributary.mapping.io import auto_approve, save_mapping
    from tributary.mapping.pipeline import propose_mapping
    from tributary.model.io import load_model
    from tributary.pipeline import RunOptions, run_resolve
    from tributary.profile.profiler import profile_sources, save_profiles
    from tributary.report.html import render_from_dir

    provider = "anthropic" if llm else "fake"
    if llm:
        from tributary.llm.anthropic_client import has_api_key

        if not has_api_key():
            console.print(
                "[red]ANTHROPIC_API_KEY not set; run without --llm for the offline demo[/red]"
            )
            raise typer.Exit(1)
    config = load_config()
    out.mkdir(parents=True, exist_ok=True)
    console.rule("1/5 profile")
    tables = load_sources(sources)
    profiles = profile_sources(tables)
    save_profiles(profiles, out / "profiles.json")
    console.print(f"{len(profiles.tables)} tables, {len(profiles.all_columns())} columns profiled")
    console.rule("2/5 map")
    model = load_model(model_path)
    mf = propose_mapping(
        tables, profiles, model, config, get_client(provider, max_calls=max_llm_calls)
    )
    mf.meta = {"sources": sources.as_posix(), "model": model_path.as_posix()}
    n = auto_approve(mf, threshold)
    save_mapping(mf, out / "mapping.yaml")
    console.print(f"{n}/{len(mf.mappings)} mappings auto-approved at confidence >= {threshold}")
    console.rule("3/5 resolve")
    summary = run_resolve(
        RunOptions(
            sources=sources,
            model_path=model_path,
            mapping_path=out / "mapping.yaml",
            out_dir=out,
            config=config,
            adjudicator=provider,
            max_llm_calls=max_llm_calls,
        )
    )
    st = summary["resolve"]["customer"]
    console.print(
        f"customers: {st['records']} records -> {st['clusters']} clusters; {st['llm_calls']} adjudication calls ({provider})"
    )
    console.rule("4/5 evaluate")
    truth = sources / "ground_truth.json"
    if truth.exists():
        _print_headline(evaluate_run(out, truth, ablations=True))
    else:
        console.print(
            "[yellow]no ground_truth.json next to the sources; skipping evaluation[/yellow]"
        )
        return
    console.rule("5/5 report")
    path = render_from_dir(out)
    console.print(f"[green]report: {path}[/green]")
    if open_:
        import webbrowser

        webbrowser.open(path.resolve().as_uri())


bench_app = typer.Typer(help="Optional public benchmarks (needs network).", no_args_is_help=True)
app.add_typer(bench_app, name="bench")


@bench_app.command("leipzig")
def bench_leipzig(
    dataset: str = typer.Option("abt-buy", help="abt-buy | amazon-google | dblp-acm"),
) -> None:
    """Download (cached in data/benchmarks/) and run a Leipzig two-source benchmark."""
    from tributary.evaluate.benchmarks import DATASETS, BenchmarkUnavailable, run_benchmark

    if dataset not in DATASETS:
        console.print(f"[red]unknown dataset {dataset}; choose from {', '.join(DATASETS)}[/red]")
        raise typer.Exit(2)
    try:
        console.print(run_benchmark(dataset))
    except BenchmarkUnavailable as exc:
        console.print(f"[yellow]skipped: {exc}[/yellow]")


if __name__ == "__main__":
    app()
