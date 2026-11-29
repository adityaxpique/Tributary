# Tributary

> Many messy streams flow into one clean river.

Every company has the same mess: customers in a CRM, orders in an ERP, payments in a
finance spreadsheet. Column names differ, IDs don't line up, the same customer appears
three times with different spellings, and nobody can say where a number came from.

**Tributary takes several messy sources and produces one unified, explainable data model:**

1. **Profile** every source: types, null rates, uniqueness, formats (Eircodes, IE/UK phones, ambiguous dates…).
2. **Map** source columns onto a canonical model, using heuristics plus optional LLM suggestions. Every mapping has a confidence, an evidence breakdown and a review status.
3. **Resolve entities**: find records that are the same real-world customer, within and across sources, and cluster them.
4. **Build golden records** with survivorship rules, and **track lineage** for every field, back to the source cell and the transforms applied.
5. **Measure everything**: a built-in *dirtifier* creates messy sources from a clean fictional company, so every mapping, match and golden value has a known correct answer.

Fully offline by default. The LLM (Claude) is optional and only ever *suggests* or adjudicates the uncertain cases.

---

## 5-minute quickstart

```bash
uv sync                 # Python 3.12
make demo               # or, without make:  uv run trib demo
# open out/report.html
```

`make demo` runs the whole pipeline unattended on the committed demo company (≈2,000
customers, "medium" mess, split into `crm.sqlite`, `erp_orders.csv` and `finance.xlsx`):
profile → map (auto-approve) → resolve → evaluate → report.

**Headline metrics (medium demo, offline, no API key):**

| Stage | Metric | Result |
|---|---|---|
| Mapping | column → field precision / recall (46 columns) | **1.00 / 1.00** |
| Mapping | transform correctness | **1.00** (0.98 with `--llm none`, see D-016) |
| Blocking | pairs completeness / reduction ratio | **0.9998 / 0.9957** (49k of 11.4M pairs) |
| Matching | pairwise P / R / F1 | **0.988 / 0.940 / 0.963** |
| Matching | B-cubed F1 | **0.980** |
| Golden records | field accuracy, lenient / strict | **0.915 / 0.877** |

Ablations (pairwise F1): Fellegi–Sunter alone **0.961** · + logistic regression on 300
simulated labels **0.978** · + Fake LLM adjudication (200 calls) **0.963** · LR + LLM
**0.977**. With `make demo-llm` (needs `ANTHROPIC_API_KEY`, capped at 200 calls) Claude
replaces the rule-based Fake adjudicator.

Other commands:

```bash
make test        # pytest (offline, no API key needed)
make lint        # ruff
make demo-data   # regenerate demo/ (seeded, deterministic)
```

---

## The pipeline

```
 sources/ (CSV, XLSX, SQLite, JSON)
        │
        ▼
 1. PROFILE ──▶ profiles.json  (types, nulls, uniqueness, patterns, samples)
        ▼
 2. MODEL   ──▶ model.yaml     (canonical entities, fields, keys, relationships)   ← human-written or proposed
        ▼
 3. MAP     ──▶ mapping.yaml   (column → field + transform chain + confidence + status)  ← review UI
        ▼
 4. STANDARDISE (apply transforms → staged records with per-field provenance)
        ▼
 5. RESOLVE: block → compare → score (Fellegi–Sunter EM | LR | LLM for the uncertain band)
            → cluster → split chains          ↑ must-link / cannot-link from review
        ▼
 6. GOLDEN RECORDS (survivorship rules per field) + LINEAGE
        ▼
 7. OUTPUT ──▶ unified.sqlite (entity tables + xref + lineage), CSVs, lineage.jsonl
        ▼
 8. EVALUATE (vs ground truth) + REPORT ──▶ metrics.json, report.html
```

| Stage | Command | What happens |
|---|---|---|
| Profile | `trib profile demo/sources -o profiles.json` | Infers types and detects emails, IE/UK/international phones, Eircodes, UK postcodes, date formats (ambiguous `01/02/2024` is flagged and resolved using values > 12), currencies, amounts in cents, ID-like columns and VAT hints. |
| Model | `trib init`, `trib model propose profiles.json` | Hand-written `model.yaml`, or a proposal (LLM, or rule-based Fake) with a justification per entity and the source columns behind each field. |
| Map | `trib map --sources … --model … [--auto-approve]`, `trib map review mapping.yaml` | Scores every column against every field. Confidence = weighted sum of **name** (tokens + synonyms: `tel→phone`, `e_mail→email`), **type** compatibility, **value overlap** with columns already mapped in other sources, and an optional **LLM** vote. A table-level *coherence* pass knows `Account No` is the customer key in one sheet and a foreign key in another. The review TUI shows the profile, the candidates with evidence, and a 5-row transform preview. |
| Standardise | (inside `trib resolve`) | Applies approved mappings. Every staged field keeps its source column, raw value and transform chain. Unmapped/rejected columns are reported, never silently dropped. |
| Resolve | `trib resolve …`, `trib resolve review out/` | See *How matching works* below. |
| Golden + lineage | `trib explain customer G-000123 email` | Survivorship per field; each golden field records the winning record, the rule and the alternatives it beat. |
| Evaluate + report | `trib evaluate out/`, `trib report out/ --open` | Precision/recall for every stage, ablations, a threshold sweep, error analysis, example golden records with lineage. |

---

## Why a safe transform language instead of generated code

A mapping can only reference functions from a registry of **named, pure, unit-tested
transforms** (`strip_currency(symbol="€")`, `parse_date(formats=["%d/%m/%Y"])`,
`cents_to_units`, `remove_vat(rate=0.23)`, `normalise_phone(region="IE")`,
`reorder_name(order="last_first")`, …), with literal arguments only. Nothing in
`mapping.yaml`, or in an LLM response, is ever executed as code.

- **Auditable**: a reviewer reads `cents_to_units | remove_vat(rate=0.23)` and knows exactly what happens to money.
- **Safe**: no code execution from a YAML file or a model output; `trib map review`'s "edit transform" parses the chain with `ast` and accepts literals only.
- **Testable**: every function has table-driven tests, and `None` always flows through untouched.
- **Lineage-friendly**: the chain is data, so it is stored with every golden field.

The trade-off is flexibility: a genuinely new transform needs a code change and review,
which is intentional. Amount-changing transforms like `remove_vat` are never inferred by
heuristics; they come only from an LLM suggestion or a human, and say so in the mapping.

---

## How matching works (in plain language)

1. **Normalise.** Names lose accents, honorifics and punctuation; nicknames map to canonical names (Bill → William); Irish prefixes join (Ó Briain → obriain). Company names lose legal suffixes (Ltd, Limited, DAC, PLC, UC, CLG, Teoranta…), `&` becomes `and`, and `t/a` / `trading as` split into registered and trading names. Phones become E.164 and postcodes are compacted.
2. **Block.** Comparing every pair of 4,770 records is 11.4M comparisons. Instead, records that share a cheap key become candidates: a phonetic (Soundex) name key that ignores first/last order, name-token pairs, email and email prefix, phone tail, postcode, house number + street, plus a sorted-neighbourhood pass. On the demo this keeps 99.98% of true pairs while discarding 99.6% of all pairs.
3. **Compare.** Each match field produces a similarity in [0, 1] (Jaro-Winkler for names, token-set for organisations, exact for email/phone, and so on), discretised into agreement levels.
4. **Score with Fellegi–Sunter.** For each field and level, the model learns how likely that agreement is among true matches (*m*) and among non-matches (*u*), unsupervised via EM. Every pair's score is a sum of per-field evidence in bits ("email agreed: +9.8"), converted into a match probability. No labels are needed.
5. **Optionally learn from labels.** With ≥ 50 reviewed pairs, a numpy logistic regression on the same agreement levels takes over.
6. **Band.** Probability ≥ 0.9 is a match, ≤ 0.2 a non-match, and anything between is *uncertain*. Uncertain pairs go to the LLM (capped, cached, most-uncertain first) and/or the human review queue. Human answers become must-link / cannot-link constraints that override the scorer on every re-run.
7. **Cluster and split chains.** Matches form a graph; connected components become clusters. If a cluster's weakest internal link is below 0.5 (A~B and B~C, but A≠C), it is re-clustered with average linkage.

---

## Lineage example

```
$ trib explain customer G-000005 full_name
customer G-000005  (3 source records)
└── full_name = 'Anne Duffy'
    ├── rule: most_frequent
    │   └── winning record: crm:customers:CRM002408
    │       └── source column: crm:customers:full_name  raw value: 'Duffy, Anne'
    │           └── transforms: reorder_name(order='last_first')
    └── beat 2 alternative(s)
        ├── 'Anne Duffy' from erp_orders:erp_orders:E05475
        └── 'Anne duffy' from finance:Customer Accounts:ACC-31265 @ 2023-11-20
```

`unified.sqlite` holds one table per entity, an `xref` table (every source record →
golden id) and a `lineage` table. Foreign keys such as `payment.customer_id` are
rewritten from source-local ids to golden customer ids, and the translation is recorded in the lineage.

---

## Library API (stable)

`match_to_reference`, `MatchConfig`, `FieldRule`, `MatchResult`, `normalise`,
`resolve_dataframe` and `explain_match` are the **stable interface** (used by Bidwise).
They change only additively; everything else is internal. Covered by `tests/test_api.py`.

```python
from tributary import match_to_reference, MatchConfig, FieldRule, MatchResult, normalise

config = MatchConfig(
    fields=[FieldRule(query="supplier_name", reference="company_name", comparator="org_name", weight=1.0),
            FieldRule(query="town", reference="address_town", comparator="token_set", weight=0.3, optional=True)],
    blocking=["org_name_tokens", "org_name_phonetic"],
    method="fellegi_sunter",          # or "weighted" (simple weighted average) or "lr" (with labels)
    upper=0.85, lower=0.55,
)
results: list[MatchResult] = match_to_reference(query_df, reference_df, config,
                                                query_id="row_id", reference_id="company_num",
                                                labels=None)   # optional [(query_id, reference_id, is_match)]
for r in results:
    print(r.query_id, r.reference_id, r.decision, r.score)   # decision: match | possible | no_match
    # r.candidates: top-3 [(reference_id, score)], r.features: per-field similarity, r.explanation: str

normalise.org_name("ACME IT SOLUTIONS LIMITED t/a Acme")
# OrgName(registered='acme it solutions', trading='acme')
normalise.person_name("Dr. Bill O'Brien")      # 'william obrien'
normalise.phone("087 123 4567")                # '+353871234567'
```

Dedupe within one table, and explain a match:

```python
from tributary import resolve_dataframe, explain_match

deduped = resolve_dataframe(customers_df,
                            MatchConfig(fields=[FieldRule(query="name", comparator="name"),
                                                FieldRule(query="email", comparator="email", optional=True)],
                                        method="weighted", upper=0.85),
                            id_column="id")          # adds cluster_id, cluster_size
print(explain_match(results[0]))
```

Notes: comparators are `name, org_name, token_set, jaro_winkler, exact, email, phone,
postcode, address, date, numeric`. `optional=True` ignores a missing value; otherwise
missing counts as disagreement. With fewer than 200 candidate pairs, Fellegi–Sunter
can't be estimated reliably, so it falls back to `weighted` and says so in `explanation`.
`lr` needs ≥ 10 labels of both classes.

---

## Evaluation methodology

The dirtifier (`trib synth dirty --profile light|medium|heavy`) splits a seeded clean
company into three sources, each with its own ID scheme and conventions (CRM stores
`Surname, First`; ERP dates are `DD/MM/YYYY` with some ISO, amounts like `€1,234.50`;
finance uses title-case headers, ISO dates and VAT-inclusive amounts in cents). It injects
recorded mess at configurable rates: keyboard-adjacent typos, case and whitespace noise,
nicknames, swapped names, missing values, outdated contact details after a move (with
older timestamps), 3.5% within-source duplicates, mixed date formats, phone formats,
legal-suffix variants and `t/a` names, fadas stripped or kept, and conflicting values.
`ground_truth.json` stores the correct mapping and transform chain for every column, the
true customer for every source record, and the clean golden values.

- **Mapping**: per-column precision/recall; transform correctness compares the proposed chain's output with the true chain's on up to 300 raw values (≥ 98% agreement).
- **Matching**: pairwise P/R/F1 and B-cubed P/R over the final clusters; blocking recall (pairs completeness) and reduction ratio; LLM and human decision counts; a threshold sweep.
- **Golden records**: per-field accuracy against the clean company, strict (case-insensitive exact) and lenient (after normalisation).

**What the dirtifier does not simulate:** transliteration and non-Latin scripts; shared
household or company emails; mergers and renamed businesses; free-text addresses with
embedded postcodes; unseen nicknames (the nickname and given-name tables are shared with
the resolver, so those parts of recall are optimistic, see DECISIONS D-013); reviewers
who make mistakes (ablation labels are perfect). Treat the numbers as a regression
harness and a lower bound on *how much* mess the system handles, not a promise about your data.

---

## Positioning

- **Splink, dedupe, Zingg** are excellent *matching* libraries: Tributary's resolver borrows Splink's Fellegi–Sunter framing. They start from records already in one schema.
- **dbt** is a *transformation* framework: great once you know what the model is, silent about which columns mean what, which records are the same customer, or where a golden value came from.
- **Tributary** covers the messy first weeks of a data engagement as one explainable workflow: **profiling → mapping (with a safe transform language) → matching → golden records → lineage**, with human review queues whose decisions persist, and a known-answer harness that measures every stage.

---

## Roadmap

- Term-frequency-adjusted Fellegi–Sunter (rare names count for more; today that evidence lives in the adjudicator).
- Address-group survivorship (address line, town and postcode from the same record).
- Incremental mode: assign new records to existing golden ids without a full re-run.
- Leipzig/Mannheim benchmark runner (`trib bench`), and a model-proposal quality metric in the report.
- Export the canonical model as a dbt `schema.yml`; a minimal local web UI for the review queues.

See `DECISIONS.md` for the reasoning behind every design choice and `PROGRESS.md` for status.
