# BDFE-v3.1 Evaluation Protocol (`BDFE-v3.0-hardened`)

## Two-Stage Verification Cascade

Every candidate submission `y` for model `m`, target `i` in task `t`, and sample `k in {0, ..., K-1}` must pass:

1. **Stage 1 (Deterministic Local Validity, Geometry & Chemistry — CPU)**:
   - Valid JSON matching required task keys.
   - Sequence complexity & alphabet checks (`M1`, `M2`, `M3`).
   - Peptide bond lengths (`C-N in [1.15, 1.55] A`, `CA-CA in [2.8, 4.3] A`), zero steric clashes, L-chirality / D-ribose chirality, `Rg` & topology bounds (`M5`, `M6`, `M7`, `M8a`, `M8c`, `M9`, `M10`).
   - RDKit sanitization, 3D pharmacophore alignment (`<= 1.00 A`, `0.70x vdW` clash-free), fragment preservation (`<= 0.15 A`), and PoseBusters physical validity (`M4`, `M8b`, `M11`).
2. **Stage 2 (Frozen Open Folding Predictors & Docking Oracles — GPU/CPU)**:
   - **ESMFold**: Monomeric proteins (`M1`, `M5` via 2x ProteinMPNN, full-chain `M6`, `M7`).
   - **Protenix-v1**: RNA (`M2`, `M9` via 2x ComplexMPNN, `M10`), protein complexes (`M8a`, joint-template `M8c`), and independent `M7` cross-check.
   - **AutoDock Vina**: Unanchored pocket ligands (`M11`, preserving the exact `22 A` box for in-box ligands and minimally expanding up to `40 A` for Stage-1-valid ligands past `+/- 10.5 A`).

## Chance-Corrected 9-Cell Score & Local → Global Ladder

- Per-task chance correction: `c_t^(K) = max(0, (p_t^(K) - r_t^(K)) / (1 - r_t^(K)))`, using empirical random baselines (`M3`: `12.24% / 55.10%`; `M10`: `0.0% / 2.5%`; all other tasks `0.0%`).
- Official `BDFE@K`: equal average across the **9 populated matrix cells** (`seq_protein`, `seq_rna`, `seq_dna`, `seq_mol`, `struct_protein`, `struct_rna`, `codesign_protein`, `codesign_rna`, `codesign_mol`).
- **4-Level Local → Global Progression** (disjoint partition of all 539 targets):
  1. `Level 1 · Local Chemistry` (`M3, M4, M8b, M11` — 156 targets)
  2. `Level 2 · Global Sequence IF` (`M1, M2` — 91 targets)
  3. `Level 3 · Global 3D Structure` (`M5, M6, M9` — 138 targets)
  4. `Level 4 · Global 3D Co-Design` (`M7, M8a, M8c, M10` — 154 targets)
