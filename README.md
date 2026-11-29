# Tributary

> Many messy streams flow into one clean river.

Work in progress (full README lands with M11). See PROGRESS.md.

## Library API (stable)

`match_to_reference`, `MatchConfig`, `FieldRule`, `MatchResult`, `normalise`,
`resolve_dataframe` and `explain_match` are the **stable interface**; they change only
additively. Everything else is internal.

```python
from tributary import match_to_reference, MatchConfig, FieldRule, normalise

config = MatchConfig(
    fields=[FieldRule(query="supplier_name", reference="company_name", comparator="org_name", weight=1.0),
            FieldRule(query="town", reference="address_town", comparator="token_set", weight=0.3, optional=True)],
    blocking=["org_name_tokens", "org_name_phonetic"],
    method="fellegi_sunter",          # or "weighted" or "lr" (with labels)
    upper=0.85, lower=0.55,
)
results = match_to_reference(query_df, reference_df, config,
                             query_id="row_id", reference_id="company_num")
normalise.org_name("ACME IT SOLUTIONS LIMITED t/a Acme")
# OrgName(registered='acme it solutions', trading='acme')
```
