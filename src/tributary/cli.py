"""Tributary command-line interface (`trib`)."""

import typer

app = typer.Typer(help="Tributary: unify messy multi-source data into one explainable model.")


@app.command()
def version() -> None:
    """Print the version."""
    from tributary import __version__

    typer.echo(__version__)


if __name__ == "__main__":
    app()
