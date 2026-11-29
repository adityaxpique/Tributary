"""Core Pydantic data models shared by every pipeline stage (brief §4)."""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

InferredType = Literal[
    "string",
    "int",
    "float",
    "bool",
    "date",
    "datetime",
    "email",
    "phone",
    "postcode",
    "currency",
    "id",
]


class Table(BaseModel):
    """One tabular source table. `rows` holds the raw data as strings (nulls as None)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    source_id: str
    name: str
    columns: list[str]
    rows: pd.DataFrame
    primary_key: str | None = None

    @property
    def qualified_name(self) -> str:
        return f"{self.source_id}:{self.name}"

    def __len__(self) -> int:
        return len(self.rows)


class ColumnProfile(BaseModel):
    source_id: str
    table: str
    column: str
    inferred_type: InferredType = "string"
    null_rate: float = 0.0
    unique_rate: float = 0.0
    row_count: int = 0
    top_values: list[tuple[str, int]] = Field(default_factory=list)
    patterns: dict[str, float] = Field(default_factory=dict)
    example_values: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.source_id}:{self.table}:{self.column}"


class TableProfile(BaseModel):
    source_id: str
    table: str
    row_count: int
    columns: list[ColumnProfile]
    candidate_keys: list[str] = Field(default_factory=list)


class Profiles(BaseModel):
    tables: list[TableProfile] = Field(default_factory=list)

    def column(self, source_id: str, table: str, column: str) -> ColumnProfile | None:
        for t in self.tables:
            if t.source_id == source_id and t.table == table:
                for c in t.columns:
                    if c.column == column:
                        return c
        return None

    def all_columns(self) -> list[ColumnProfile]:
        return [c for t in self.tables for c in t.columns]


# ---------------------------------------------------------------- canonical model

FieldType = Literal[
    "string",
    "name",
    "org_name",
    "email",
    "phone",
    "address",
    "postcode",
    "date",
    "datetime",
    "int",
    "float",
    "money",
    "id",
    "bool",
]


class FieldDef(BaseModel):
    name: str
    type: FieldType = "string"
    required: bool = False
    description: str = ""
    aliases: list[str] = Field(default_factory=list)
    survivorship: str | None = None


class EntityDef(BaseModel):
    name: str
    description: str = ""
    fields: list[FieldDef]
    key: str
    match_fields: list[str] = Field(default_factory=list)
    timestamp_field: str | None = None
    justification: str = ""

    def field(self, name: str) -> FieldDef | None:
        return next((f for f in self.fields if f.name == name), None)

    @property
    def key_fields(self) -> list[str]:
        """Composite keys are written `a+b` in model.yaml."""
        return self.key.split("+")


class Relationship(BaseModel):
    from_field: str  # "order.customer_id"
    to_field: str  # "customer.customer_id"


class CanonicalModel(BaseModel):
    entities: list[EntityDef]
    relationships: list[Relationship] = Field(default_factory=list)
    source_priority: list[str] = Field(default_factory=list)

    def entity(self, name: str) -> EntityDef:
        for e in self.entities:
            if e.name == name:
                return e
        raise KeyError(f"unknown entity {name!r}")

    def targets(self) -> list[str]:
        return [f"{e.name}.{f.name}" for e in self.entities for f in e.fields]

    def field_def(self, target: str) -> FieldDef:
        ent, fld = target.split(".", 1)
        f = self.entity(ent).field(fld)
        if f is None:
            raise KeyError(target)
        return f


# ---------------------------------------------------------------- mapping


class TransformStep(BaseModel):
    fn: str
    args: dict[str, Any] = Field(default_factory=dict)

    def __str__(self) -> str:
        if not self.args:
            return self.fn
        inner = ", ".join(f"{k}={v!r}" for k, v in self.args.items())
        return f"{self.fn}({inner})"


MappingStatus = Literal["proposed", "approved", "rejected", "edited"]


class ColumnMapping(BaseModel):
    source_id: str
    table: str
    column: str
    target: str  # "entity.field" or "ignore"
    transforms: list[TransformStep] = Field(default_factory=list)
    confidence: float = 0.0
    evidence: dict[str, float] = Field(default_factory=dict)
    alternatives: list[tuple[str, float]] = Field(default_factory=list)
    justification: str = ""
    status: MappingStatus = "proposed"
    decided_by: Literal["auto", "human"] = "auto"

    @property
    def key(self) -> str:
        return f"{self.source_id}:{self.table}:{self.column}"

    @property
    def is_active(self) -> bool:
        return self.status in ("approved", "edited") and self.target != "ignore"


class MappingFile(BaseModel):
    meta: dict[str, str] = Field(default_factory=dict)  # sources dir, model path
    mappings: list[ColumnMapping] = Field(default_factory=list)

    def get(self, key: str) -> ColumnMapping | None:
        return next((m for m in self.mappings if m.key == key), None)


# ---------------------------------------------------------------- staging + resolution


class FieldProvenance(BaseModel):
    source_column: str
    raw_value: str | None
    transforms: list[str] = Field(default_factory=list)
    error: str | None = None


class StagedRecord(BaseModel):
    entity: str
    record_uid: str
    source_id: str
    fields: dict[str, Any]
    provenance: dict[str, FieldProvenance] = Field(default_factory=dict)


Band = Literal["match", "uncertain", "non_match"]
Method = Literal["fs", "lr", "llm", "human", "rule", "weighted"]


class PairDecision(BaseModel):
    uid_a: str
    uid_b: str
    features: dict[str, float] = Field(default_factory=dict)
    score: float = 0.0
    band: Band = "non_match"
    method: Method = "fs"
    explanation: str = ""


class Cluster(BaseModel):
    cluster_id: str
    entity: str
    member_uids: list[str]
    cohesion: float = 1.0


class FieldLineage(BaseModel):
    winning_uid: str | None
    rule: str
    source_column: str | None = None
    raw_value: str | None = None
    transforms: list[str] = Field(default_factory=list)
    alternatives: list[dict[str, Any]] = Field(default_factory=list)


class GoldenRecord(BaseModel):
    golden_id: str
    entity: str
    fields: dict[str, Any]
    field_lineage: dict[str, FieldLineage] = Field(default_factory=dict)
    member_uids: list[str] = Field(default_factory=list)


class ColumnTruth(BaseModel):
    target: str
    transforms: list[TransformStep] = Field(default_factory=list)


class GroundTruth(BaseModel):
    column_truth: dict[str, ColumnTruth] = Field(default_factory=dict)
    entity_truth: dict[str, dict[str, str]] = Field(
        default_factory=dict
    )  # entity -> uid -> true id
    golden_truth: dict[str, dict[str, dict[str, Any]]] = Field(
        default_factory=dict
    )  # entity -> true id -> field values
    mess_log: dict[str, int] = Field(default_factory=dict)
