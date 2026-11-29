"""Optional two-source benchmarks from the Leipzig ER benchmark collection.

`trib bench leipzig --dataset abt-buy` downloads the dataset once into data/benchmarks/
(never committed), runs `match_to_reference` in two-source mode and reports pairwise
P/R/F1 against the published perfect mapping. Offline, it skips cleanly. We report only
numbers we computed; no comparison with published results is claimed.
"""

from __future__ import annotations

import io
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from tributary.api import FieldRule, MatchConfig, match_to_reference

BASE = "https://dbs.uni-leipzig.de/files/datasets/"
DATASETS: dict[str, dict[str, Any]] = {
    "abt-buy": {
        "zip": "Abt-Buy.zip",
        "left": "Abt.csv",
        "right": "Buy.csv",
        "truth": "abt_buy_perfectMapping.csv",
        "truth_cols": ("idAbt", "idBuy"),
        "fields": [FieldRule(query="name", reference="name", comparator="token_set")],
    },
    "amazon-google": {
        "zip": "Amazon-GoogleProducts.zip",
        "left": "Amazon.csv",
        "right": "GoogleProducts.csv",
        "truth": "Amzon_GoogleProducts_perfectMapping.csv",
        "truth_cols": ("idAmazon", "idGoogleBase"),
        "fields": [FieldRule(query="title", reference="name", comparator="token_set")],
    },
    "dblp-acm": {
        "zip": "DBLP-ACM.zip",
        "left": "DBLP2.csv",
        "right": "ACM.csv",
        "truth": "DBLP-ACM_perfectMapping.csv",
        "truth_cols": ("idDBLP", "idACM"),
        "fields": [
            FieldRule(query="title", comparator="token_set"),
            FieldRule(query="authors", comparator="token_set", weight=0.5, optional=True),
            FieldRule(query="year", comparator="exact", weight=0.3, optional=True),
        ],
    },
}


class BenchmarkUnavailable(RuntimeError):
    pass


def fetch(name: str, cache: Path = Path("data/benchmarks")) -> Path:
    spec = DATASETS[name]
    target = cache / name
    if (target / spec["truth"]).exists():
        return target
    try:
        with urllib.request.urlopen(BASE + spec["zip"], timeout=30) as resp:  # noqa: S310 - fixed URL
            data = resp.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise BenchmarkUnavailable(
            f"could not download {spec['zip']} ({exc}); are you offline?"
        ) from exc
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for member in zf.namelist():
            base = Path(member).name
            if base:  # flatten, and never write outside target
                (target / base).write_bytes(zf.read(member))
    return target


def _read(path: Path) -> pd.DataFrame:
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, dtype=str)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path}")


def run_benchmark(
    name: str, cache: Path = Path("data/benchmarks"), upper: float = 0.85, lower: float = 0.55
) -> dict[str, Any]:
    spec = DATASETS[name]
    d = fetch(name, cache)
    left, right = _read(d / spec["left"]), _read(d / spec["right"])
    truth_df = _read(d / spec["truth"])
    lcol, rcol = spec["truth_cols"]
    truth = {(str(a), str(b)) for a, b in zip(truth_df[lcol], truth_df[rcol], strict=True)}
    config = MatchConfig(
        fields=spec["fields"],
        method="fellegi_sunter",
        upper=upper,
        lower=lower,
        blocking=["sorted_neighbourhood"] + [f"exact:f{i}" for i in range(len(spec["fields"]))],
    )
    lid, rid = left.columns[0], right.columns[0]
    results = match_to_reference(left, right, config, query_id=lid, reference_id=rid)
    predicted = {(str(r.query_id), str(r.reference_id)) for r in results if r.decision == "match"}
    tp = len(predicted & truth)
    p = tp / len(predicted) if predicted else 0.0
    r = tp / len(truth) if truth else 0.0
    return {
        "dataset": name,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
        "predicted": len(predicted),
        "true": len(truth),
        "left_rows": len(left),
        "right_rows": len(right),
    }
