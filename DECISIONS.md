# Decisions

Architecture and design decisions, in order. Format per §11 of the brief.

## D-001: Synthetic company + dirtifier for known answers
- Milestone: M2
- Context: Data-unification tools are hard to evaluate because real messy data has no answer key. Without one, "it looks right" is the only quality bar.
- Options considered: (a) hand-label a real dataset; (b) public ER benchmarks only (Leipzig/Febrl); (c) generate a clean company and corrupt it with controlled, recorded mess.
- Decision: (c) as the primary harness, with (b) as an optional extra.
- Why (including trade-offs accepted): Every column mapping, entity match and golden value then has a known correct answer, so each stage reports precision and recall automatically and regressions show up in CI. Trade-off: synthetic mess is only as realistic as the corruption model, and we risk overfitting heuristics to our own generator. We reduce that by keeping the dirtifier's mess types independent of the resolver code and by supporting real benchmarks.
- Revisit if: the resolver scores far better on synthetic data than on public benchmarks.

## D-002: Safe transform registry instead of generated code
- Milestone: M5
- Context: Mappings need transforms (parse dates, strip currency, split names). An LLM could write arbitrary Python per column.
- Options considered: (a) LLM-generated Python snippets executed per column; (b) a SQL/Jinja expression language; (c) a registry of named, pure, unit-tested functions with typed args.
- Decision: (c). `mapping.yaml` can only reference registered function names with JSON-serialisable args.
- Why (including trade-offs accepted): Auditability (a reviewer can read `parse_date(format="%d/%m/%Y")` and know exactly what it does), safety (no code execution from a YAML file or an LLM response), testability (each function has table-driven tests) and lineage (the chain is data, so it can be stored per field). Trade-off: less flexible. A genuinely new transform needs a code change and review, which we consider a feature rather than a bug.
- Revisit if: users routinely need one-off transforms that can't be composed from the library.

## D-003: Fellegi–Sunter EM as the default scorer
- Milestone: M7
- Context: Matching must work on day one of an engagement, when there are zero labelled pairs.
- Options considered: (a) hand-tuned weighted average; (b) unsupervised Fellegi–Sunter with EM; (c) supervised classifier only; (d) LLM on every pair.
- Decision: (b) by default; (c) logistic regression switches on once ≥ 50 labels exist; (a) is available through the public API for simple cases.
- Why (including trade-offs accepted): F–S is the standard probabilistic record-linkage model, it needs no labels, and its per-field match weights are explainable ("email agreement contributed +6.2 bits"). EM learns m/u probabilities from the data itself. Trade-off: it assumes conditional independence between fields (it's naïve Bayes), which overcounts correlated evidence such as email and name. We accept that because banding and human review catch the edge cases.
- Revisit if: correlated fields cause systematic false merges that LR doesn't fix.

## D-004: LLM only for the uncertain band
- Milestone: M8
- Context: LLMs are good at judging "is this the same customer?" but cost money, add latency and are non-deterministic.
- Options considered: (a) LLM on every candidate pair; (b) LLM on uncertain pairs only, capped; (c) no LLM.
- Decision: (b), capped by `--max-llm-calls`, cached in SQLite, optional and off by default. The Fake adjudicator (stricter rules) keeps the code path exercised offline.
- Why (including trade-offs accepted): Most pairs are clear matches or non-matches, and spending calls on them adds nothing. The uncertain band is small and is exactly where extra judgement improves F1. Caching makes runs reproducible. Trade-off: if the band thresholds are badly placed, the LLM never sees the hard cases.
- Revisit if: ablations show the LLM adds negligible F1 for its cost.

## D-005: Chain-splitting clustering
- Milestone: M7
- Context: Taking connected components of the match graph is transitive: A~B and B~C merges A with C even when A and C clearly differ (chaining).
- Options considered: (a) plain connected components; (b) correlation clustering; (c) components, then re-cluster low-cohesion components with average linkage.
- Decision: (c).
- Why (including trade-offs accepted): Simple, explainable and cheap. Most components are small and cohesive and are left untouched; only suspicious ones are split. Trade-off: average linkage needs pairwise scores inside the component, which we compute on demand (fine for components of a few dozen records).
- Revisit if: very large components appear (e.g. a shared generic email), which would need a cap or better blocking.

## D-006: Survivorship rules per field
- Milestone: M9
- Context: Merged records disagree. The golden record must pick one value and say why.
- Options considered: (a) take the first non-null value; (b) configurable rules per field with type defaults; (c) ML-based truth discovery.
- Decision: (b): `most_recent`, `source_priority`, `most_complete`, `most_frequent`, `longest`, with defaults per field type and overrides in config.
- Why (including trade-offs accepted): Business users understand and can argue about rules ("finance wins for billing address"). Each golden field records the rule and the alternatives it beat, which feeds lineage. Trade-off: rules can't learn source reliability. Truth discovery is a roadmap item.
- Revisit if: users keep overriding rule outcomes manually.

## D-007: SQLite as the output format
- Milestone: M9
- Context: The unified model needs to be queryable, portable and inspectable.
- Options considered: Parquet files, DuckDB, Postgres, SQLite.
- Decision: SQLite (`unified.sqlite`) plus CSV exports.
- Why (including trade-offs accepted): Stdlib (no extra dependency), a single file, readable by every BI tool and language, and well suited to xref and lineage tables. Trade-off: not columnar and slower for analytics at scale; DuckDB can attach it directly when that matters.
- Revisit if: outputs exceed a few GB.

## D-008: pandas over polars
- Milestone: M0
- Context: A tabular library is needed for connectors and transforms.
- Options considered: pandas, polars.
- Decision: pandas (fixed by the brief).
- Why (including trade-offs accepted): Ubiquitous, read_excel/read_sql integration, familiar to clients. Our hot loops (pair comparison) are in rapidfuzz/numpy anyway. Trade-off: slower and more memory-hungry than polars at scale.
- Revisit if: sources exceed ~10M rows.

## D-009: Public matching API stability for Bidwise
- Milestone: M10
- Context: A separate project (Bidwise) depends on `match_to_reference`, `MatchConfig`, `FieldRule`, `MatchResult`, `normalise`, `resolve_dataframe`, `explain_match`.
- Options considered: expose internals directly; expose a thin, stable façade.
- Decision: A façade in `tributary/api.py`, re-exported from `tributary/__init__.py`, covered by dedicated tests (`tests/test_api.py`). Internals may change freely; façade signatures change only additively.
- Why (including trade-offs accepted): Decouples Bidwise from pipeline refactors. Trade-off: some duplication between the façade's config and the pipeline's config.
- Revisit if: a breaking change is unavoidable. Then bump the minor version and keep a deprecation shim.

## D-010: Makefile plus `trib demo` equivalents (no `make` on the dev box)
- Milestone: M0
- Context: The brief asks for a Makefile, but the development machine (Windows) has no `make`.
- Options considered: install make; only provide the Makefile; provide both.
- Decision: Ship the Makefile as specified, and add `trib demo-data` / `trib demo` CLI commands that do the same work, so the demo runs anywhere uv runs. The Makefile just calls them.
- Why (including trade-offs accepted): Portability with no extra tooling. Trade-off: two entry points, but the Makefile is a thin wrapper.
- Revisit if: never really; cheap to keep.

## D-011: Git branch renamed `master` → `main`
- Milestone: M0
- Context: The repo was initialised on `master` with no commits; the brief pushes to `main`.
- Decision: `git branch -m main` before the first commit. No history rewritten.
- Why (including trade-offs accepted): Matches the brief's push target.
- Revisit if: n/a.
