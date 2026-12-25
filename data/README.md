# BDFE-v3.1 Benchmark Dataset (`mvp9_v2`)

- **539 total targets**: 449 distinct experimental 2026 PDB entries (resolution <= 3.0 A, zero cross-task PDB overlap, 182 deposited in 2026 and 267 deposited earlier and released in 2026) + 90 de novo structural specifications (50 protein fold classes in M5, 40 RNA tertiary topologies in M9).
- **`mvp9_v2/main/`**: Sanitized public benchmark prompts and stripped minimal backbones (headers, B-factors, residue identities, and experimental side-chain coordinates removed on inverse-folding tasks).
- **`mvp9_v2/private/`**: Ground-truth evaluation references, PDB provenance metadata, deposition dates, and 508 structural resampling cluster IDs.
- **`mvp9_v2/diagnostics/`**: 25-target protein inverse-folding side-chain leakage probe (`M1`) and separate identity/geometry vs. joint co-design triplets (`M6`, `M7`, `M8b`, `M10`).
