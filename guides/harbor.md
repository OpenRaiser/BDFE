# Air-Gapped Harbor Coding-Agent Guide (Track A1)

Track A1 evaluates frontier models as autonomous coding agents inside an air-gapped Docker workspace orchestrated by [Harbor](https://github.com/laude-institute/harbor) (`harbor>=0.28.0`, `terminus-2` agent).

## Container Contract

- **Turn & Time Budget**: `25` turns (`max_episodes=25`), `3,600` seconds wall-clock per target (baked directly into generated `task.toml`).
- **Strict Air-Gap**: `allow_internet = false` in `task.toml` AND `network_mode: "none"` via `src/bdfe_open/harbor/compose_airgap.yaml`.
- **Available Tools**: Python 3.12, NumPy, SciPy, Biopython, RDKit, and `bdfe-tools` (deterministic Stage-1 local geometry/chemistry validation).
- **Withheld from Container**: No internet access, no neural folding predictors (ESMFold / Protenix-v1), no docking engines, no private reference answers, and no host API credentials.

## Step-by-Step Reproduction

```bash
# 1. Build base image from repository root
docker build -f src/bdfe_open/harbor/Dockerfile -t bdfe-open-base:v3.1 .

# 2. Verify task generation without Docker (--dry-run)
bdfe run-a1 --model gpt-4o --data-dir ./data/bdfe_v3.1 --run-dir ./runs/dry-a1 --tasks M3,M7 --limit 2 --dry-run

# 3. Launch live air-gapped Harbor run
export OPENAI_API_KEY="sk-..."
bdfe run-a1 \
  --model gpt-4o \
  --agent terminus-2 \
  --data-dir ./data/bdfe_v3.1 \
  --run-dir ./runs/gpt4o-a1 \
  --tasks all \
  --max-turns 25 \
  --timeout-sec 3600 \
  --concurrency 4

# 4. Score collected predictions with the unified host evaluator
bdfe score --run-dir ./runs/gpt4o-a1 --data-dir ./data/bdfe_v3.1 --stage all
```
