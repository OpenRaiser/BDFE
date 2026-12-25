"""Canonical BDFE-v3.1 task taxonomy, 9-cell matrix, and Local->Global progression groups."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

DATASET_VERSION = "BDFE-v3.1"
EVALUATOR_VERSION = "BDFE-v3.0-hardened"


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    name: str
    entity: str          # protein | rna | dna | small_molecule
    modality: str        # sequence | structure | codesign
    cell: str            # one of the 9 populated matrix cells
    n_targets: int
    progression_tier: str  # local_chemistry | global_sequence | global_structure | global_codesign
    calibration_class: str # native_pdb_replay | spec_witness | prescreened_positive
    stage2_oracle: str     # cpu_only | esmfold | protenix_v1 | vina
    required_json_keys: Tuple[str, ...]


TASKS: Dict[str, TaskSpec] = {
    "M1": TaskSpec("M1", "Protein Inverse Folding", "protein", "sequence", "seq_protein", 41,
                   "global_sequence", "native_pdb_replay", "esmfold", ("sequence",)),
    "M2": TaskSpec("M2", "RNA 3D Inverse Folding", "rna", "sequence", "seq_rna", 50,
                   "global_sequence", "native_pdb_replay", "protenix_v1", ("sequence",)),
    "M3": TaskSpec("M3", "6-bp DNA Recognition Window", "dna", "sequence", "seq_dna", 49,
                   "local_chemistry", "native_pdb_replay", "cpu_only", ("window_sequence",)),
    "M4": TaskSpec("M4", "Pharmacophore-Constrained SMILES", "small_molecule", "sequence", "seq_mol", 42,
                   "local_chemistry", "native_pdb_replay", "cpu_only", ("smiles",)),
    "M5": TaskSpec("M5", "De Novo Protein Backbone", "protein", "structure", "struct_protein", 50,
                   "global_structure", "spec_witness", "esmfold", ("pdb",)),
    "M6": TaskSpec("M6", "Flanking-Context Protein Loop", "protein", "structure", "struct_protein", 48,
                   "global_structure", "native_pdb_replay", "esmfold", ("loop_sequence", "pdb")),
    "M9": TaskSpec("M9", "De Novo RNA Backbone", "rna", "structure", "struct_rna", 40,
                   "global_structure", "spec_witness", "protenix_v1", ("pdb",)),
    "M7": TaskSpec("M7", "Discontinuous Protein Motif", "protein", "codesign", "codesign_protein", 44,
                   "global_codesign", "native_pdb_replay", "esmfold", ("sequence", "motif_placement_1based", "pdb")),
    "M8a": TaskSpec("M8a", "Peptide/Protein Binder", "protein", "codesign", "codesign_protein", 40,
                    "global_codesign", "native_pdb_replay", "protenix_v1", ("binder_sequence", "binder_pdb")),
    "M8c": TaskSpec("M8c", "VHH Antibody CDR3 Loop", "protein", "codesign", "codesign_protein", 30,
                    "global_codesign", "native_pdb_replay", "protenix_v1", ("cdr3_sequence", "cdr3_pdb")),
    "M10": TaskSpec("M10", "3D RNA Motif Scaffolding", "rna", "codesign", "codesign_rna", 40,
                    "global_codesign", "native_pdb_replay", "protenix_v1", ("sequence", "motif_placement_1based", "pdb")),
    "M8b": TaskSpec("M8b", "3D Fragment Linker", "small_molecule", "codesign", "codesign_mol", 25,
                    "local_chemistry", "native_pdb_replay", "cpu_only", ("sdf",)),
    "M11": TaskSpec("M11", "Unanchored Pocket Ligand", "small_molecule", "codesign", "codesign_mol", 40,
                    "local_chemistry", "prescreened_positive", "vina", ("smiles", "sdf")),
}

TASK_ORDER: List[str] = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8a", "M8b", "M8c", "M9", "M10", "M11"]

# Official 9 populated cells (equal cell weight in BDFE@K)
NINE_CELLS: Dict[str, List[str]] = {
    "seq_protein":      ["M1"],
    "seq_rna":          ["M2"],
    "seq_dna":          ["M3"],
    "seq_mol":          ["M4"],
    "struct_protein":   ["M5", "M6"],
    "struct_rna":       ["M9"],
    "codesign_protein": ["M7", "M8a", "M8c"],
    "codesign_rna":     ["M10"],
    "codesign_mol":     ["M8b", "M11"],
}

# Disjoint 4-level Local -> Global progression ladder (covers all 13 tasks, 539 targets)
PROGRESSION_LEVELS: List[Tuple[str, str, List[str]]] = [
    ("local_chemistry",  "Level 1 · Local Chemistry (4)",       ["M3", "M4", "M8b", "M11"]),
    ("global_sequence",  "Level 2 · Global Sequence IF (2)",    ["M1", "M2"]),
    ("global_structure", "Level 3 · Global 3D Structure (3)",   ["M5", "M6", "M9"]),
    ("global_codesign",  "Level 4 · Global 3D Co-Design (4)",   ["M7", "M8a", "M8c", "M10"]),
]

# Operational paper slices
SLICE_GROUPS: Dict[str, List[str]] = {
    "local_4":           ["M3", "M4", "M8b", "M11"],
    "global_9":          ["M1", "M2", "M5", "M6", "M7", "M8a", "M8c", "M9", "M10"],
    "macro3d_7":         ["M5", "M6", "M7", "M8a", "M8c", "M9", "M10"],
    "protein_6":         ["M1", "M5", "M6", "M7", "M8a", "M8c"],
    "rna_3":             ["M2", "M9", "M10"],
    "protein_codesign_3": ["M7", "M8a", "M8c"],
    "small_mol_3":       ["M4", "M8b", "M11"],
}

# Empirical random baselines used for chance correction (Pass@1, Pass@4)
RANDOM_BASELINES: Dict[str, Dict[int, float]] = {
    t: {1: (0.1224 if t == "M3" else 0.0), 4: (0.5510 if t == "M3" else (0.0250 if t == "M10" else 0.0))}
    for t in TASK_ORDER
}


def parse_task_list(spec: str) -> List[str]:
    """Parse 'all' or comma-separated task IDs into a validated list."""
    if not spec or spec.strip().lower() == "all":
        return list(TASK_ORDER)
    items = [x.strip() for x in spec.split(",") if x.strip()]
    unknown = [x for x in items if x not in TASKS]
    if unknown:
        raise ValueError(f"Unknown task ID(s): {unknown}. Valid: {TASK_ORDER}")
    return items
