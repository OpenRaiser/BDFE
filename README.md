<div align="center">

# 🧬 Biomolecular Design's First Exam (BDFE)

**Frontier Models and Coding Agents vs. Specialists in 3D Biomolecular Design**

[![Project Page](https://img.shields.io/badge/Project%20Page-openraiser.github.io%2FBDFE-3b5bc4?style=flat-square)](https://openraiser.github.io/BDFE)
[![Dataset](https://img.shields.io/badge/Dataset-BDFE--v3.1%20(539%20targets)-2864A8?style=flat-square)](#benchmark-scope)
[![Evaluator](https://img.shields.io/badge/Evaluator-BDFE--v3.0--hardened-1F7E5F?style=flat-square)](guides/evaluation.md)
[![Tasks](https://img.shields.io/badge/Tasks-13%20across%204%20molecular%20classes-C95237?style=flat-square)](#benchmark-scope)
[![License](https://img.shields.io/badge/License-Apache--2.0-5B6573?style=flat-square)](LICENSE)

[**English**](README.md) · [**简体中文**](README_ZH.md) · [**Evaluation Protocol**](guides/evaluation.md) · [**Harbor Air-Gap Guide**](guides/harbor.md) · [**Code Audit & Fixes**](guides/audit_and_fixes.md)

</div>

---

## ✨ Why BDFE?

A designed protein backbone can satisfy a discontinuous 3D motif to **0.094 Å** yet fold into an unrelated structure **6.88 Å** away once verified by a structure predictor. **BDFE** is the first unified benchmark evaluating **10 frontier models**, **air-gapped Harbor coding agents**, and **28 pre-2026 domain specialists** across **539 targets** (449 distinct 2026 PDB structures + 90 de novo structural specifications) spanning **proteins, RNA, DNA, and small molecules**.

<p align="center">
  <img src="assets/readme_hero_banner.png" alt="BDFE Hero: PDB 37XM and 44-Motif Phase-Space Collapse" width="100%" />
  <br />
  <em><b>Figure 1.</b> Local motif geometry masks global folding collapse. On 44 discontinuous protein motifs (Pass@4), GPT-6.3 Astra matches RFdiffusion-MPNN on Stage-1 geometry (37 vs. 38) yet collapses to 4 vs. 25 under ESMFold (3 vs. 28 under Protenix).</em>
</p>

### Key Findings at a Glance

- **Local Chemistry vs. Global Folding Divide**: Across 10 paired frontier models, air-gapped Harbor coding containers lift local chemistry by **+11.49 pp** (`[+8.61, +14.41]`) while shifting protein & RNA folding by only **+0.33 pp** (`[-0.31, +1.01]`).
- **Specialists Dominate Proteins; Generalists Lead Local Chemistry & Simple RNA**: Specialists lead all 6 protein tasks (**46.98% vs. 16.57%**, `+30.41 pp`), while GPT-6.3 Astra leads task-weighted small molecules (**92.78% vs. 55.98%**) and overall RNA (**31.33% vs. 18.17%**), though ODesign dominates ≥3-stem RNA junctions (`59.3%` vs. `12.0%`).
- **Stage-1 Geometry Is Not Designability**: Passing local bond/motif checks does not guarantee global self-consistency — even with explicit global RMSD/TM prompts, Astra moves only from `4 → 7 / 44` (vs. `25` ESMFold / `28` Protenix for RFdiffusion-MPNN).

---

## 🗺️ Benchmark Scope

BDFE spans **4 molecular classes × 3 output modalities** (`9` populated matrix cells, `13` tasks, `539` targets, `508` structural bootstrap clusters):

<p align="center">
  <img src="assets/readme_architecture.png" alt="BDFE-v3.1 Benchmark Architecture and 13-Task Matrix" width="100%" />
  <br />
  <em><b>Figure 2.</b> End-to-end BDFE-v3.1 pipeline (2026 sanitized inputs → Track A0 / Harbor A1 / Track B → Two-stage verification → Chance-corrected 9-cell &amp; Local→Global reporting) and 13-task scope across four molecular classes.</em>
</p>

---

## ⚡ Quickstart (Zero GPU Required for Scoreboard & Smoke Test)

```bash
git clone https://github.com/OpenRaiser/BDFE.git
cd BDFE

python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"

# 1. Verify environment & run zero-GPU synthetic smoke test (< 1s)
bdfe doctor
bdfe smoke

# 2. Verify bundled golden paper results (23,723 sanitized official records)
bdfe verify

# 3. Inspect ALL tracks (A0 / A1 / AT / B / Native / Random) + Local -> Global progression
bdfe report --tracks A0,A1,AT,B,Native,Random --views scoreboard,progression
```

---

## 🚀 Reproducing Single-Model (Track A0) & Harbor Coding-Agent (Track A1)

All runners use standard environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or custom `--base-url`). Zero hardcoded gateways or keys.

### 1. Single-Model Zero-Tool Evaluation (Track A0)

```bash
export OPENAI_API_KEY="sk-..."

# Full 13-task benchmark (539 targets x 4 samples = 2,156 runs)
bdfe run-a0 \
  --provider openai \
  --model gpt-4o \
  --data-dir ./data/bdfe_v3.1 \
  --run-dir ./runs/my-model-a0 \
  --tasks all \
  --k 4 \
  --concurrency 4

# Score Stage-1 (CPU) or Stage-1 + Stage-2 (GPU)
bdfe score --run-dir ./runs/my-model-a0 --data-dir ./data/bdfe_v3.1 --stage all
```

### 2. Air-Gapped Harbor Coding-Agent Evaluation (Track A1)

```bash
# Build the reproducible air-gapped Docker base image (contains Python, NumPy, SciPy, RDKit, Biopython, bdfe-tools; NO neural folding oracles)
docker build -f src/bdfe_open/harbor/Dockerfile -t bdfe-open-base:v3.1 .

# Launch Harbor coding agent (25 turns, 3,600s timeout, network_mode: none baked in)
bdfe run-a1 \
  --model gpt-4o \
  --agent terminus-2 \
  --data-dir ./data/bdfe_v3.1 \
  --run-dir ./runs/my-model-a1 \
  --tasks all \
  --max-turns 25 \
  --timeout-sec 3600 \
  --concurrency 4

# Compare your A0 and A1 runs directly against all published tracks
bdfe report --run ./runs/my-model-a0 --run ./runs/my-model-a1 --views scoreboard,progression
```

> Tip: Add `--dry-run` to `bdfe run-a1` to build and inspect all Harbor `task.toml`, `instruction.md`, and synchronized Stage-1 `verifier.py` files without launching Docker.

---

## 📊 Multi-Track Leaderboard & Local → Global Progression

### Benchmark Results Across All Models & Modalities (`Overall → Protein → RNA → Molecule`)

<p align="center">
  <img src="assets/bdfe_leaderboard_overall.png" alt="BDFE Overall BDFE@1 Leaderboard" width="100%" />
</p>
<p align="center">
  <img src="assets/bdfe_leaderboard_protein.png" alt="BDFE Protein Design Leaderboard" width="100%" />
</p>
<p align="center">
  <img src="assets/bdfe_leaderboard_rna.png" alt="BDFE RNA Design Leaderboard" width="100%" />
</p>
<p align="center">
  <img src="assets/bdfe_leaderboard_molecule.png" alt="BDFE Small-Molecule Design Leaderboard" width="100%" />
</p>

### Official Multi-Track Summary (Chance-Corrected %, `BDFE-v3.0-hardened`)

| Track | Model / Control | BDFE@1 | BDFE@4 | Local (4) | Seq IF (2) | Struct (3) | CoDes (4) | Macro3D (7) | Global (9) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A0** | **GPT-6.3 Astra** | **45.74** | **55.78** | **89.35** | 16.76 | 41.50 | 8.85 | 22.84 | 21.49 |
| **A0** | GPT-6.2 Sol | 29.87 | 39.14 | 71.00 | 9.88 | 14.22 | 3.75 | 8.24 | 8.60 |
| **A0** | Kimi K3.1 Pro | 12.60 | 16.50 | 29.89 | 7.66 | 2.69 | 0.62 | 1.51 | 2.88 |
| **A1** | **GPT-6.2 Sol (Harbor)** | **40.47** | — | **86.94** | 9.88 | 35.69 | 5.15 | 18.24 | 16.38 |
| **A1** | GPT-6.3 Astra (Harbor) | 35.13 | — | 74.47 | 16.20 | 29.61 | 7.54 | 17.00 | 16.82 |
| **A1** | Kimi K3.1 Pro (Harbor) | 21.25 | — | 62.99 | 7.88 | 1.36 | 1.25 | 1.30 | 2.76 |
| **A1** | GLM-5.4 (Harbor) | 19.83 | — | 55.72 | 5.66 | 3.33 | 0.00 | 1.43 | 2.37 |
| **B** | **Best Specialists (28 models)** | 42.05 | 50.49 | 61.17 | **36.49** | **49.22** | **28.94** | **37.63** | **37.38** |
| **Native** | Native PDB / Ref. Replay | 46.38 | — | 91.86 | 30.61 | 21.75 | 31.23 | 27.17 | 27.93 |
| **Random** | Empirical Random Control | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### Local → Global Progression (Stage-1 Geometry/Chemistry → Strict Global Pass@1)

| Progression Level (Disjoint, Σ = 539) | Tasks | N | Astra A0 (Stage-1 → Strict) | Drop | Sol A1 (Stage-1 → Strict) | Drop |
|---|---|---:|---|---:|---|---:|
| **Level 1 · Local Chemistry** | M3, M4, M8b, M11 | 156 | `154/156 (98.7%)` → `138/156 (88.5%)` | `-10.3 pp` | `156/156 (100.0%)` → `134/156 (85.9%)` | `-14.1 pp` |
| **Level 2 · Global Sequence IF** | M1, M2 | 91 | `77/91 (84.6%)` → `15/91 (16.5%)` | `-68.1 pp` | `69/91 (75.8%)` → `9/91 (9.9%)` | `-65.9 pp` |
| **Level 3 · Global 3D Structure** | M5, M6, M9 | 138 | `106/138 (76.8%)` → `56/138 (40.6%)` | `-36.2 pp` | `135/138 (97.8%)` → `48/138 (34.8%)` | `-63.1 pp` |
| **Level 4 · Global 3D Co-Design** | M7, M8a, M8c, M10 | 154 | `121/154 (78.6%)` → `14/154 (9.1%)` | `-69.5 pp` | `108/154 (70.1%)` → `8/154 (5.2%)` | `-64.9 pp` |

<p align="center">
  <img src="assets/readme_local_to_global.png" alt="Local to Global Progression and 3D Structural Contrasts" width="100%" />
  <br />
  <em><b>Figure 3.</b> Four-level Local → Global progression (Stage-1 local geometry/chemistry vs. strict global pass@1) paired with real 2026 3D contrasts across β-folds, VHH CDR3 loops, 3D pocket ligands, and 3-stem RNA junctions.</em>
</p>

---

## 📂 Repository Structure

```text
bdfe-open/
├── README.md / README_ZH.md        # Bilingual documentation with visual figures & tables
├── pyproject.toml                  # Installable package exposing the `bdfe` CLI
├── configs/run.example.yaml        # Provider-agnostic config (OpenAI / Anthropic / custom)
├── docs/                           # Evaluation spec, Harbor air-gap guide, code audit log
├── assets/                         # High-resolution benchmark & 3D structural figures
├── src/bdfe_open/
│   ├── cli.py                      # Unified CLI (`doctor`, `smoke`, `verify`, `run-a0`, `run-a1`, `score`, `report`)
│   ├── schema.py                   # 13-task taxonomy, 9-cell matrix, 4-level Local->Global ladder
│   ├── prompts.py                  # Frozen 13-task prompt templates (+ optional explicit-global M7)
│   ├── client.py                   # Hardened OpenAI/Anthropic client (UTF-8 SSE, monotonic deadline, safe retries)
│   ├── runners/                    # Single-model Track A0 & Harbor Track A1 runners
│   ├── harbor/                     # Reproducible Dockerfile, air-gap compose overlay, `bdfe-tools`, verifier
│   ├── evaluation/                 # Hardened Stage-1 gates, subset-aware scorer, 508-cluster bootstrap metrics
│   ├── reporting/                  # Multi-track scoreboard & Local->Global progression renderer
│   └── resources/                  # Sanitized paper summary, gzipped outcomes, offline smoke fixtures
├── scripts/                        # Archive exporter & GitHub-style local preview server
└── tests/                          # Automated pytest suite (hygiene, gates, Harbor dry-run, golden scores)
```

---

## 📖 Citation

```bibtex
@inproceedings{bdfe2027,
  title     = {Biomolecular Design's First Exam: Frontier Models and Coding Agents vs. Specialists in 3D Design},
  author    = {BDFE Authors},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2027}
}
```
