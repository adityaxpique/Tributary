"""SQLite response cache so repeated runs are reproducible and free."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any


class ResponseCache:
    def __init__(self, path: Path | str = ".tributary/llm_cache.sqlite") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(self.path)
        self._con.execute(
            "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, model TEXT, "
            "task TEXT, response TEXT)"
        )
        self._con.commit()

    @staticmethod
    def make_key(model: str, task: str, system: str, prompt: str) -> str:
        blob = json.dumps([model, task, system, prompt], sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        row = self._con.execute("SELECT response FROM responses WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, model: str, task: str, response: dict[str, Any]) -> None:
        self._con.execute(
            "INSERT OR REPLACE INTO responses VALUES (?,?,?,?)",
            (key, model, task, json.dumps(response, sort_keys=True)),
        )
        self._con.commit()

    def close(self) -> None:
        self._con.close()
