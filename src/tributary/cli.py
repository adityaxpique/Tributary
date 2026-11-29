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


if __name__ == "__main__":
    app()
