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

## D-012: One `full_name` field plus a `reorder_name` transform, not first/last split
- Milestone: M2
- Context: Sources disagree on name layout (CRM stores `Surname, Firstname`; ERP and finance store `First Last`). The brief mentions `split_name(order="last_first")`, but a mapping maps one column to one target field.
- Options considered: (a) canonical `first_name` + `last_name` and allow one column to fan out to two targets; (b) canonical `full_name` (`First Last`) with a `reorder_name(order="last_first")` transform; name tokens are compared order-insensitively at match time.
- Decision: (b). `split_name` exists in the registry as an alias of `reorder_name`, for compatibility with the brief's wording.
- Why (including trade-offs accepted): Keeps "one column → one field" (simpler mapping UI, simpler lineage). The resolver compares names with order-insensitive token similarity anyway, which also absorbs the dirtifier's swapped-first/last mess. Trade-off: no separate surname field for downstream use. It could be derived later as a computed field.
- Revisit if: a consumer needs first/last separately.

## D-013: Nickname table shared by the dirtifier and the normaliser
- Milestone: M2
- Context: The dirtifier injects nicknames (Bill for William) and the name normaliser folds them back to canonical names.
- Options considered: separate tables (realistic mismatch) vs one shared table.
- Decision: One shared table in `tributary/reference.py`.
- Why (including trade-offs accepted): Real resolvers ship nickname tables too, so this is what production would do. But it means nickname recall on our synthetic data is optimistic, because every injected nickname is in the table. Recorded here so the metric isn't oversold, and called out in the README's "what the dirtifier doesn't simulate" section.
- Revisit if: evaluating on real data, where unseen nicknames exist.

## D-014: Foreign keys filled through relationships when a column is also an entity key
- Milestone: M2
- Context: In the ERP export, `cust_ref` is both the customer's key and the order's customer reference; `order_no` is both the order key and the order line's parent. One column maps to one field.
- Options considered: multi-target mappings vs relationship propagation.
- Decision: Map the column to the *key* (`customer.customer_id`), and during standardisation fill any relationship field (`order.customer_id → customer.customer_id`) from the referenced key mapped in the same table row.
- Why (including trade-offs accepted): Mapping stays one-to-one and declarative; the relationship lives in `model.yaml`, where a human can see it. Trade-off: propagation only works within one table row (which is exactly the denormalised-export case).
- Revisit if: sources need cross-table joins before mapping.

## D-015: Customer appears in a source with probability, not always
- Milestone: M2
- Context: For realism, not every customer exists in every system.
- Decision: CRM holds ~90% of customers; ERP holds every customer with at least one order (via its own id scheme); finance holds every customer with at least one payment. Within-source duplicates are 3.5% (medium), and ERP/finance duplicates only occur for customers with ≥2 orders/payments, so each duplicate id really appears in the data.
- Why (including trade-offs accepted): This yields singletons, pairs and triples (plus duplicates), so clustering is tested on varied cluster sizes. Trade-off: ERP rows carry no phone or address, so ERP-only evidence is weaker (realistic).
- Revisit if: n/a.

## D-016: VAT removal is never inferred by heuristics
- Milestone: M5
- Context: The finance sheet stores gross (VAT-inclusive) amounts in cents; the canonical `payment.amount` is net. A transform that silently changes money is dangerous.
- Options considered: (a) infer `remove_vat` whenever the header mentions VAT; (b) only add it when the LLM suggestion (or a human) flags it.
- Decision: (b). The profiler records a `vat_hint` note, the heuristic chain is `cents_to_units` only, and `remove_vat(rate=0.23)` is added only from the suggestion step. The offline Fake suggester flags VAT from the header wording and says so in the mapping justification, so the decision is visible and reviewable.
- Why (including trade-offs accepted): Changing amounts is a business decision (which VAT rate? are some rows zero-rated?). Without suggestions (`--llm none`), transform accuracy drops by exactly that one column, which is the honest number.
- Revisit if: sources carry an explicit VAT-rate column (then a per-row transform would be needed).

## D-017: Table "home entity" coherence in mapping
- Milestone: M5
- Context: Identical headers mean different things in different tables (`Account No` is the customer key in "Customer Accounts" but a foreign key in "Payments"). Per-column scoring can't tell them apart.
- Options considered: (a) per-column argmax; (b) a global assignment (ILP / Hungarian) per table; (c) a home entity per table (from the table name) plus a support rule: a column may land in a non-home entity only if at least two non-id columns of the table support that entity; plus "a FK whose referenced entity is well supported maps to that entity's key".
- Decision: (c), with one field per table (columns claim fields in confidence order).
- Why (including trade-offs accepted): Explainable in one sentence and fixes all the hard cases in the demo (payment FKs, contacts vs customers, denormalised ERP rows). Trade-off: relies on table names being meaningful; when no entity matches the table name, the entity with the most support becomes home.
- Revisit if: sources have opaque table names (e.g. `T0042`).

## D-018: Fake LLM suggestions are on by default for mapping
- Milestone: M5
- Context: The brief requires everything to work offline, and LLM suggestions are an optional signal.
- Decision: `trib map --llm fake` is the default. The Fake suggester trusts strong name matches and flags VAT from headers; its vote is shown as the `llm` evidence component, so a reviewer can see it. `--llm none` gives pure heuristics.
- Why (including trade-offs accepted): Exercises the suggestion code path in every offline run and test. Trade-off: the Fake vote partly echoes the heuristics, so it inflates confidence somewhat; the per-signal evidence breakdown keeps that transparent.
- Revisit if: users misread Fake confidence as independent evidence.

## D-019: EM re-estimates u on candidate pairs (u from random pairs is only the starting point)
- Milestone: M7
- Context: The first implementation fixed u from 30k random record pairs (as Splink does) and ran EM only for m and lambda. On the demo, EM converged to a degenerate solution: lambda = 0.70, with the "match" class describing pairs that disagree on everything (pairwise F1 ≈ 0). Blocked non-matches agree on names far more often than random pairs do, so a u learned on random pairs makes every blocked pair look like a match.
- Options considered: (a) keep u fixed and blocking-aware (estimate u on random pairs *within blocks*); (b) full EM over m, u and lambda on the candidate pairs, initialised from the random-pair u and an m that strongly favours high agreement levels; (c) drop blocking-dependent pairs from EM.
- Decision: (b), the textbook Winkler approach.
- Why (including trade-offs accepted): Converges in ~25 iterations to lambda ≈ 0.083 (true share of matches among candidates: 4,276 / 49,189 = 0.087) and pairwise F1 0.96 with zero labels. Trade-off: full EM can still pick the wrong mode on a different dataset. The initialisation guards against that, and the test suite checks that EM separates known matches from non-matches and never decreases the log-likelihood.
- Revisit if: lambda looks implausible on a new dataset (the report prints it).

## D-020: Blocking rules and block-size cap
- Milestone: M7
- Context: 4,770 customer records means 11.4M possible pairs.
- Decision: The union of phonetic name keys (Soundex(token) + first letter of another token, order-insensitive), name-token pairs, org-name tokens/phonetic, exact email, email domain + 3-char local prefix, phone last-7, postcode, house number + street token, and a sorted neighbourhood (window 4) over sorted name tokens. Blocks over 300 records are skipped and reported.
- Why (including trade-offs accepted): Medium demo: pairs completeness 0.9998 (4,276 of 4,277 true pairs) with reduction ratio 0.9957 (49k candidate pairs). Multiple independent keys mean a typo in one field doesn't lose the pair. Trade-off: ~9% pair quality, so the scorer must reject many pairs (cheap).
- Revisit if: datasets grow past ~1M records (needs a canopy/LSH approach and block-size tuning).

## D-021: Bands and thresholds
- Milestone: M7
- Context: Scores are FS posterior probabilities.
- Decision: Defaults: match ≥ 0.9, non-match ≤ 0.2, uncertain in between. Without adjudication, uncertain pairs are decided at 0.5. With adjudication, the LLM/Fake decision replaces the score for uncertain pairs, most uncertain first, capped by `max_llm_calls`. Configurable in tributary.yaml.
- Why (including trade-offs accepted): Posterior probabilities are interpretable, so fixed defaults are reasonable. Calibrating thresholds to a target precision needs labels; the report's threshold sweep shows the trade-off.
- Revisit if: the threshold sweep shows a much better operating point.

## D-022: Logistic regression on agreement-level indicators, not raw similarities
- Milestone: M8
- Context: The first LR used raw similarities plus missing indicators with L2 = 1. On 300 labels it learned tiny coefficients and collapsed recall (pairwise F1 0.50 vs 0.96 for FS). Raw similarities are poor linear features: two unrelated emails still score ~0.65 Jaro-Winkler.
- Options considered: (a) more labels; (b) weaker regularisation only; (c) one-hot FS agreement levels + missing indicators, L2 = 0.1.
- Decision: (c). The LR is the discriminative counterpart of the FS model (same discretisation), trained with Newton/IRLS in numpy.
- Why (including trade-offs accepted): Medium demo, 300 simulated labels: F1 0.967 (vs FS 0.961). Same explainability as FS (one weight per agreement level). Trade-off: thresholds on the levels are hand-set rather than learned.
- Revisit if: labels are plentiful (then gradient-boosted trees on raw similarities would likely win).

## D-023: Adjudicator gets name-frequency context
- Milestone: M8
- Context: The uncertain band is dominated by pairs where only the name agrees exactly (ERP records have no phone or address), and about 62% of them are true matches. Whether "exact name, nothing else" means "same person" depends on how common the name is.
- Decision: The adjudicator receives `name_count`, the number of records sharing the exact normalised name. The Fake adjudicator says "same" for an exact, rare (≤ 3) name with no conflicting identifiers; the Claude prompt states the count too.
- Why (including trade-offs accepted): This is term-frequency evidence any human steward would use. Trade-off: computed per run over the whole entity, so it costs one pass over the prepared records. A cleaner long-term fix is term-frequency-adjusted m/u in Fellegi–Sunter itself (roadmap).
- Revisit if: FS gains TF adjustments.

## D-024: Ablation labels are simulated reviewer answers
- Milestone: M8
- Context: Ablating "+ supervised LR" needs labels, and nobody reviews overnight.
- Decision: 150 most-uncertain FS pairs (what active learning would show first) + 150 random candidate pairs, answered from the ground truth. As in the real review flow, they also become must/cannot-link constraints.
- Why (including trade-offs accepted): Mirrors how a human session would go. Trade-off: perfect answers (real reviewers make mistakes), so the LR gain is an upper bound. Stated in the report.
- Revisit if: we collect real review sessions.

## D-025: Default survivorship per field type, and FK translation through xref
- Milestone: M9
- Context: Each golden field needs a default rule, and foreign keys in orders/payments hold *source-local* customer ids.
- Decision: Contact details (email, phone, address, postcode, plus town/county) default to `most_recent`, because customers move and the newest timestamp is the best evidence of the current value; with no timestamps it falls back to `most_frequent` and says so in the lineage. Names, org names, amounts and strings default to `most_frequent` (normalised grouping; the representative prefers the most common spelling, then accents, then length, so "Seán" beats "Sean" and "Limited" beats "Ltd"). Ids use `source_priority`. Overrides go in `tributary.yaml` (`resolve.survivorship`) or on the field in model.yaml. Golden records for referenced entities are built first, so `order.customer_id` / `payment.customer_id` are rewritten to golden customer ids via `(source_id, source key) -> golden id`, and the lineage records the translation.
- Why (including trade-offs accepted): Rules a business user can argue with; every choice is visible in `trib explain`. Trade-off: fields are chosen independently, so the golden address line and town can come from different records (an "address group" rule is on the roadmap).
- Revisit if: golden-field accuracy for town/county lags address_line1.

## D-026: The unattended demo auto-approves at confidence 0.5, not 0.9
- Milestone: M11
- Context: `trib map --auto-approve` defaults to 0.9 as the brief asks. On the demo, 2–4 correct mappings sit below 0.9 (e.g. finance `Contact Name` → `customer.full_name` at ~0.5–0.65, because "contact" points at the contact entity and only coherence + value overlap rescue it). Unapproved columns are not standardised, so the finance names would be dropped and matching would suffer, purely because nobody is there to click "approve".
- Options considered: (a) keep 0.9 in the demo and accept lower matching quality; (b) lower the demo threshold and report both views; (c) inflate confidences.
- Decision: (b). `trib demo` / `make demo` pass `--threshold 0.5` (configurable). The report shows mapping accuracy both "as proposed" and "as used", plus the confidence and evidence of every mapping. The CLI default stays 0.9 and nothing is approved without `--auto-approve`.
- Why (including trade-offs accepted): The demo shows the pipeline end to end without pretending a human reviewed it; on real data the low-confidence ones are exactly what the review queue is for. Trade-off: at 0.5 a wrong proposal could be auto-approved. On the demo none is (precision 1.0), and the report makes it visible.
- Revisit if: a dataset produces wrong proposals in the 0.5–0.9 range.

## D-027: Survivorship refinements: medoid ties, given-name preference, typo-aware recency
- Milestone: M11
- Context: The first golden-record evaluation showed typos winning: when CRM, ERP and finance each spell a name differently, `most_frequent` ties and source priority picked "Gerqrd O'Sullivan", "Nowak Aoife" (swapped) or "Ed" over "Edward". Full-name accuracy was 0.92 (lenient).
- Decision: (1) names group by sorted normalised tokens, so swapped names agree; (2) tied groups are broken by medoid (most similar to all other values), then source priority; (3) among spellings, prefer one that starts with a canonical given name (a reference list shared with the generator, the same caveat as D-013); (4) `most_recent` is typo-aware: if near-identical spellings (similarity ≥ 90) of the newest value exist, the best-corroborated spelling wins, while a genuinely different (moved) value is never pulled in. Lineage reports `most_frequent (tie→medoid)` when a tie was broken.
- Why (including trade-offs accepted): full_name 0.92 → 0.95 lenient, 0.85 → 0.88 strict; overall golden accuracy 0.912 → 0.915. Trade-off: the given-name list makes name survivorship somewhat optimistic on our own generator's names.
- Revisit if: real data has many non-Irish/UK names (then the medoid alone should carry ties).
