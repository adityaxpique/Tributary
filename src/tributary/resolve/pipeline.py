"""Adapter: run the resolver over staged records for each entity of the canonical model."""

from __future__ import annotations

from collections import defaultdict

from tributary.config import Config
from tributary.models import CanonicalModel, Cluster, EntityDef, StagedRecord
from tributary.resolve.compare import COMPARATOR_FOR_TYPE
from tributary.resolve.constraints import Constraints
from tributary.resolve.engine import Adjudicator, Record, ResolveOutput, Resolver, ResolveSettings


def settings_for(entity: EntityDef, config: Config, method: str | None = None) -> ResolveSettings:
    comparators = {
        f: COMPARATOR_FOR_TYPE.get(entity.field(f).type, "jaro_winkler")
        for f in entity.match_fields
        if entity.field(f)
    }
    rc = config.resolve
    s = ResolveSettings(
        comparators=comparators,
        method=method or rc.method,
        cohesion_threshold=rc.cohesion_threshold,
        max_llm_calls=rc.max_llm_calls,
        min_labels_for_lr=rc.min_labels_for_lr,
        region=config.default_region,
    )
    if rc.upper is not None:
        s.upper = rc.upper
    if rc.lower is not None:
        s.lower = rc.lower
    return s


def resolve_entity(
    records: list[StagedRecord],
    entity: EntityDef,
    config: Config,
    constraints: Constraints | None = None,
    adjudicator: Adjudicator | None = None,
    method: str | None = None,
) -> ResolveOutput:
    resolver = Resolver(settings_for(entity, config, method))
    recs = [Record(uid=r.record_uid, source_id=r.source_id, fields=r.fields) for r in records]
    return resolver.run(recs, constraints=constraints, adjudicator=adjudicator, entity=entity.name)


def key_clusters(records: list[StagedRecord], entity: EntityDef) -> list[Cluster]:
    """Entities without match fields: records with the same key value are the same thing."""
    groups: dict[str, list[str]] = defaultdict(list)
    for r in records:
        key = "|".join(str(r.fields.get(k)) for k in entity.key_fields)
        groups[key].append(r.record_uid)
    return [
        Cluster(cluster_id=f"{entity.name}-{n:06d}", entity=entity.name, member_uids=members)
        for n, (_, members) in enumerate(sorted(groups.items()), 1)
    ]


def matchable_entities(model: CanonicalModel) -> list[EntityDef]:
    return [e for e in model.entities if e.match_fields]
