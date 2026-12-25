# BDFE Codebase Audit & Remediation Log

Before packaging `bdfe-open`, the full research repository underwent a multi-worker independent audit (`richman`, 4 specialized `gpt-6.3-astra` auditors inspecting execution pipelines, data/Track B controls, evaluation gates, and open-source architecture). Every P0/P1 release blocker identified was remediated in `release/bdfe-open/`:

## 1. Execution & Transport Fixes (`src/bdfe_open/client.py`, `runners/track_a0.py`)

| Audited Issue (Research Repo) | Fix in `bdfe-open` |
|---|---|
| Same-budget retries on length-truncated A0 responses silently discarded by host deduplication | Strict first-attempt policy: transport retries only; immutable deduplication keyed by `(model, task_id, variant, target_id, sample_idx)` |
| Unreachable non-streaming JSON branch & silent acceptance of 200-OK error bodies | Unified validation after both SSE and JSON decoders; rejects 200-OK error objects and empty payloads |
| Implicit SSE encoding caused UTF-8 mojibake; malformed SSE chunks silently dropped | Explicit `raw_line.decode("utf-8", errors="replace")` + strict JSON validation + `with requests.post(...) as resp:` context managers |
| Unbounded wall-clock retries, sleep after final attempt, abrupt worker-thread process exit | Single monotonic `wall_timeout_sec` deadline across connect/read/backoff; zero post-final sleep; clean exception propagation |
| Internal gateway URLs, key-file paths, and 271 rows with internal hostnames in errors | Standard `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `--base-url` env interface; automatic URL/key redaction in error logs |

## 2. Harbor Coding-Agent Fixes (`src/bdfe_open/runners/track_a1.py`, `src/bdfe_open/harbor/`)

| Audited Issue (Research Repo) | Fix in `bdfe-open` |
|---|---|
| Default task builder omitted `M8c` (12 instead of 13 tasks) | `tasks="all"` builds all 13 tasks (`M1`–`M11` incl. `M8a/b/c`) deterministically sorted by slug |
| Generated `task.toml` declared `900s` & `allow_internet = true`, relying on launcher overrides | Directly bakes `timeout_sec = 3600` and `allow_internet = false` into `task.toml` plus `compose_airgap.yaml` (`network_mode: "none"`) |
| `Dockerfile.base` required `gates.py` and `bdfe_tools.py` in the same flat context | Repo-root-relative `COPY` paths with pinned Python 3.12.7 and exact scientific package versions |
| Missing job directory silently fell back to full manifest (fabricating failures); filtered reruns overwrote outputs | Explicit `FileNotFoundError` on missing job dirs; isolated per-run `run_dir/` layout; synchronized container `verifier.py` importing identical `gates.py` |

## 3. Scoring, Data Hygiene & Progression Fixes (`src/bdfe_open/evaluation/`)

| Audited Issue (Research Repo) | Fix in `bdfe-open` |
|---|---|
| Backward brace scan in JSON extractor ignored quoted braces/escapes and arrays | Forward string/escape-aware top-level `{...}` scanner; malformed final fenced block fails explicitly |
| Missing `isinstance(pdb_text, str)` guard caused `non_string_pdb` failures in post-processing | Explicit type/empty validation in `parse_pdb_backbone()` |
| Subset / Track AT summaries returned `pass_at_1: null` against full-task denominators | Explicit `--subset-aware` mode and `k_complete` guard suppressing incomplete `@4` entries |
| Heterogeneous Stage-1 column names across tasks prevented uniform Local → Global reporting | Unified `stage1_pass` boolean emitted for every task + 4-level disjoint Local → Global progression calculator |
| Raw research archives contained private labels, raw completions, and cluster paths | Bundled `paper_results.jsonl.gz` & `paper_summary.json` contain strictly allowlisted sanitized fields, verified by automated hygiene tests |
