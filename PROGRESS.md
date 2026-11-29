# Progress

## Morning summary

**Status: M0–M11 complete and green**: 158 tests and ruff clean, all offline with no API
key. Every milestone was committed and pushed to `origin/main`.

**How to run the demo**
```bash
uv sync
make demo            # or: uv run trib demo     (no `make` on this Windows box: the trib command does the same)
# -> out/report.html, out/unified.sqlite, out/metrics.json
uv run trib explain customer G-000005 full_name --out out
```

**Headline metrics (committed medium demo, offline)**

| Stage | Result |
|---|---|
| Mapping precision / recall / transform correctness | 1.00 / 1.00 / 1.00 (transforms 0.98 with `--llm none`) |
| Blocking recall / reduction ratio | 0.9998 / 0.9957 |
| Matching pairwise P / R / F1 | 0.988 / 0.940 / 0.963 |
| B-cubed F1 | 0.980 |
| Golden field accuracy (lenient / strict) | 0.915 / 0.877 |
| Ablations, pairwise F1 | FS 0.961 · +LR (300 simulated labels) 0.978 · +Fake LLM (200 calls) 0.963 · LR+LLM 0.977 |

**What works**: profile; model template + proposer (Fake/LLM); mapping with an evidence
breakdown; review TUIs whose decisions persist; the safe transform registry;
standardisation with provenance; normalisers (Irish legal suffixes, `t/a`, fadas,
nicknames); blocking; Fellegi–Sunter EM; numpy LR; LLM/Fake adjudication of the uncertain
band (capped, cached); must/cannot-link constraints; chain-splitting clustering; golden
records with lineage; `unified.sqlite` with xref and lineage; `trib explain`; the stable
public API for Bidwise; evaluation; the single-file HTML report.

**What doesn't / caveats**
- The real Claude path (`make demo-llm`, `--llm anthropic`) is implemented but **was never run**: there was no API key here. Every LLM number above comes from the rule-based Fake adjudicator.
- `trib bench leipzig` is implemented (downloads, caches in `data/benchmarks/`, skips cleanly offline) but **was not run**, and its blocking is basic (exact title + sorted neighbourhood). Expect weak recall until token blocking for `token_set` fields is added.
- `make` isn't installed on the dev machine, so the Makefile is untested; each target just calls a tested `trib` command (D-010).
- The demo auto-approves mappings at 0.5 rather than 0.9 so it can run unattended (D-026). The report shows the confidence of every mapping.
- The weakest golden field is address_line1 (0.82 lenient): mostly cases where every source holds a stale address after a move, or only one record carries the value.
- Nickname and given-name tables are shared by the generator and the resolver, so those parts of recall are optimistic (D-013, D-027).

**Top 3 next steps**
1. Run `make demo-llm` with a key and put Claude's adjudication next to the Fake in the ablation table (cost vs F1).
2. Term-frequency-adjusted Fellegi–Sunter (moves name-rarity evidence from the adjudicator into the scorer) and address-group survivorship.
3. Incremental mode (assign new records to existing golden ids), then harden and actually run the Leipzig benchmarks.

## Milestones
- [x] M0 Scaffold
- [x] M1 Models, connectors (CSV/XLSX/SQLite/JSON), LLM layer (Fake + Anthropic + SQLite cache)
- [x] M2 Synthetic company + dirtifier + ground truth; default demo committed in demo/
- [x] M3 Profiler (emails, IE/UK/intl phones, Eircodes, UK postcodes, date formats incl. ambiguous dd/mm, currency, cents, ids, VAT hints)
- [x] M4 Canonical model template (`trib init`), Fake/LLM proposer (`trib model propose`), demo `model.yaml`; offline proposal pair-F1 0.84 vs truth
- [x] M5 Transform registry (safe language), mapping candidates (name/type/overlap/LLM + coherence), Fake/LLM suggestions, review TUI, mapping eval
- [x] M6 Standardise with per-field provenance (raw value, source column, transform chain, errors), relationship propagation, unmapped/ignored columns reported
- [x] M7 Normalisers, blocking, comparators, Fellegi–Sunter EM, clustering with chain-splitting
- [x] M8 Supervised LR (numpy IRLS on agreement levels), LLM/Fake adjudication (capped, name-rarity context), must/cannot-link constraints (decisions.jsonl), pair review TUI, ablations
- [x] M9 Golden records (survivorship rules + per-field lineage), FK translation via xref, unified.sqlite (entity tables + xref + lineage), CSV + lineage.jsonl exports, `trib explain`
- [x] M10 Public library API (`match_to_reference`, `resolve_dataframe`, `explain_match`, `normalise`, `MatchConfig`/`FieldRule`/`MatchResult`) + tests + README section
- [x] M11 Evaluate (mapping / matching / golden / ablations / error analysis), single-file HTML report with inline SVG, `trib demo`, full README

## Stretch
- [~] Leipzig benchmark runner (`trib bench leipzig`): implemented, not run (no network use tonight)
- [x] Model-proposal quality metric (`trib model propose --truth …`; the Fake proposer scores pair-F1 0.84)
- [ ] Incremental mode
- [ ] dbt schema.yml export
- [ ] Local web UI for review queues

## Blocked
(none: no step needed the 30-minute escape hatch. Notable course corrections are logged as D-019 (EM degenerate solution), D-022 (LR features) and D-027 (survivorship typos).)
