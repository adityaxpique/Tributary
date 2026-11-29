# Progress

## Milestones
- [x] M0 Scaffold
- [x] M1 Models, connectors (CSV/XLSX/SQLite/JSON), LLM layer (Fake + Anthropic + SQLite cache)
- [x] M2 Synthetic company + dirtifier + ground truth; default demo committed in demo/
- [x] M3 Profiler (emails, IE/UK/intl phones, Eircodes, UK postcodes, date formats incl. ambiguous dd/mm, currency, cents, ids, VAT hints)
- [x] M4 Canonical model template (`trib init`), Fake/LLM proposer (`trib model propose`), demo `model.yaml`; offline proposal pair-F1 0.84 vs truth
- [x] M5 Transform registry (safe language), mapping candidates (name/type/overlap/LLM + coherence), Fake/LLM suggestions, review TUI, mapping eval. Demo: mapping P/R 1.00, transform accuracy 1.00 (0.98 with `--llm none`)
- [x] M6 Standardise with per-field provenance (raw value, source column, transform chain, errors), relationship propagation, unmapped/ignored columns reported
- [x] M7 Normalisers, blocking (recall 0.9998, RR 0.9957), comparators, Fellegi–Sunter EM, clustering with chain-splitting. FS-only demo: pairwise F1 0.96, B³ F1 0.98
- [x] M8 Supervised LR (numpy IRLS on agreement levels), LLM/Fake adjudication (capped, name-rarity context), must/cannot-link constraints (decisions.jsonl), pair review TUI, ablations. Demo F1: FS 0.961 / +LR(300 sim. labels) 0.967 / +Fake LLM (200 calls) 0.963 / LR+LLM 0.971
- [x] M9 Golden records (survivorship rules + per-field lineage), FK translation via xref, unified.sqlite (entity tables + xref + lineage), CSV + lineage.jsonl exports, `trib explain`
- [x] M10 Public library API (`match_to_reference`, `resolve_dataframe`, `explain_match`, `normalise`, `MatchConfig`/`FieldRule`/`MatchResult`) + tests + README section

## Blocked
(none)
