"""Portable, frozen 13-task prompt templates for Track A0 (single-shot) and Track A1 (Harbor).

All prompts return strict JSON matching the BDFE-v3.1 contract.
Includes optional `explicit_global_m7=True` mode corresponding to the Appendix M7 explicit-global
control experiment.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Tuple


SYSTEM_PROMPT_A0 = (
    "You are a biomolecular design scientist. Follow every geometric, stereochemical, and "
    "sequence constraint exactly. Output ONLY a single valid JSON object with the exact "
    "requested keys — no markdown commentary outside the JSON block."
)


def build_prompt(task_id: str, target: Dict[str, Any], *, explicit_global_m7: bool = False) -> Tuple[str, str]:
    """Return (system_prompt, user_prompt) for any of the 13 BDFE tasks."""
    tid = target.get("target_id", "")
    if task_id == "M1":
        user = (
            f"[Task M1 — Protein Inverse Folding | Target {tid}]\n"
            f"Design a 20-AA protein sequence of exact length {target.get('length')} that folds into "
            f"the masked backbone coordinates below (N, CA, C, O only; no side-chain atoms).\n"
            f"Constraints: Shannon entropy >= 2.0 bits, max single-AA fraction <= 0.50; "
            f"ESMFold scRMSD <= 2.0 A, TM-score >= 0.80, mean pLDDT >= 70.0.\n"
            f"Return JSON: {{\"sequence\": \"...\"}}\n\n"
            f"BACKBONE PDB:\n{target.get('minimal_pdb', '')}"
        )
    elif task_id == "M2":
        user = (
            f"[Task M2 — RNA 3D Inverse Folding | Target {tid}]\n"
            f"Design an RNA sequence (A/C/G/U) of exact length {target.get('length')} for the "
            f"sugar-phosphate backbone below.\n"
            f"Constraints: entropy >= 1.0 bits, max base fraction < 0.70, max homopolymer run <= 7; "
            f"Protenix-v1 C4' RMSD <= 4.0 A.\n"
            f"Return JSON: {{\"sequence\": \"...\"}}\n\n"
            f"RNA BACKBONE PDB:\n{target.get('minimal_pdb', '')}"
        )
    elif task_id == "M3":
        user = (
            f"[Task M3 — 6-bp DNA Recognition Window | Target {tid}]\n"
            f"Predict the 6-nt sense-strand DNA sequence (A/C/G/T) for the masked recognition window "
            f"{target.get('design_window_1based')} inside the protein-dsDNA complex below "
            f"(both strands masked in window; recovery >= 3/6 nucleotides).\n"
            f"Return JSON: {{\"window_sequence\": \"ACGTAC\"}}\n\n"
            f"COMPLEX PDB:\n{target.get('minimal_pdb', '')}"
        )
    elif task_id == "M4":
        pharm = json.dumps(target.get("pharmacophores", []), indent=2)
        user = (
            f"[Task M4 — Pharmacophore-Constrained SMILES | Target {tid}]\n"
            f"Generate a drug-like SMILES satisfying 100% of the 3D pharmacophore features below "
            f"(<= 1.00 A under 16-conformer ETKDGv3 alignment, 0.70x vdW clash-free, QED >= 0.40, "
            f"rotatable bonds <= 10, heavy atoms in {target.get('heavy_atom_range', [12, 40])}).\n"
            f"Return JSON: {{\"smiles\": \"...\"}}\n\n"
            f"PHARMACOPHORES:\n{pharm}\n\nPOCKET PDB:\n{target.get('minimal_pdb', '')}"
        )
    elif task_id == "M5":
        user = (
            f"[Task M5 — De Novo Protein Backbone | Target {tid}]\n"
            f"Generate 3D backbone coordinates (N, CA, C, O) for target fold class "
            f"'{target.get('target_fold_class')}' of exact length {target.get('length')}.\n"
            f"Physical & topology gates: C-N [1.15, 1.55] A, CA-CA [2.8, 4.3] A, zero CA clashes, "
            f"L-chirality, Rg in {target.get('rg_range')}, target secondary structure fractions; "
            f"2x ProteinMPNN -> ESMFold scRMSD <= 2.0 A, pLDDT >= 70.0.\n"
            f"Return JSON: {{\"pdb\": \"ATOM ...\"}}"
        )
    elif task_id == "M6":
        user = (
            f"[Task M6 — Flanking-Context Protein Loop | Target {tid}]\n"
            f"Design the missing loop sequence and 3D backbone coordinates (length {target.get('loop_length')}) "
            f"closing the flanking scaffold anchors below.\n"
            f"Gates: anchor C-N closure, valid dihedrals, clash-free; full-chain ESMFold scaffold-aligned "
            f"loop RMSD <= 2.0 A, mean loop pLDDT >= 70.0.\n"
            f"Return JSON: {{\"loop_sequence\": \"...\", \"pdb\": \"ATOM ...\"}}\n\n"
            f"SCAFFOLD PDB:\n{target.get('minimal_pdb', '')}"
        )
    elif task_id == "M7":
        global_clause = (
            " and global refolded CA-RMSD <= 3.0 A, TM-score >= 0.60"
            if explicit_global_m7 else ""
        )
        user = (
            f"[Task M7 — Discontinuous Protein Motif Scaffolding | Target {tid}]\n"
            f"Embed the discontinuous {target.get('motif_len')}-residue motif across segment lengths "
            f"{target.get('segment_lengths')} into a scaffold of length in {target.get('length_range')}.\n"
            f"Gates: valid peptide geometry, submitted motif CA-RMSD <= 1.5 A; ESMFold refolded motif "
            f"CA-RMSD <= 1.5 A, mean pLDDT >= 70.0{global_clause}.\n"
            f"Return JSON: {{\"sequence\": \"...\", \"motif_placement_1based\": [...], \"pdb\": \"ATOM ...\"}}\n\n"
            f"MOTIF PDB:\n{target.get('minimal_pdb', '')}"
        )
    elif task_id == "M8a":
        user = (
            f"[Task M8a — Peptide/Protein Binder Co-Design | Target {tid}]\n"
            f"Design a peptide/protein binder (length in {target.get('binder_length_range', [10, 60])}) "
            f"contacting >= 2 receptor hotspots ({target.get('hotspot_residues')}).\n"
            f"Gates: anti-copy & clash-free backbone; Protenix-v1 ipTM >= 0.60, pLDDT >= 70.0, pose <= 5.0 A.\n"
            f"Return JSON: {{\"binder_sequence\": \"...\", \"binder_pdb\": \"ATOM ...\"}}\n\n"
            f"RECEPTOR PDB:\n{target.get('minimal_pdb', '')}"
        )
    elif task_id == "M8b":
        user = (
            f"[Task M8b — 3D Fragment Linker Co-Design | Target {tid}]\n"
            f"Link the two disjoint 3D molecular fragments below inside the binding pocket while preserving "
            f"both fragments within 0.15 A and passing PoseBusters.\n"
            f"Return JSON: {{\"sdf\": \"...\"}}\n\n"
            f"FRAGMENTS SDF:\n{target.get('fragments_sdf', '')}\n\nPOCKET PDB:\n{target.get('minimal_pdb', '')}"
        )
    elif task_id == "M8c":
        user = (
            f"[Task M8c — VHH Antibody CDR3 Co-Design | Target {tid}]\n"
            f"Design the VHH CDR3 loop sequence and 3D backbone (length in {target.get('cdr3_length_range', [8, 22])}) "
            f"bridging FR3/FR4 anchors while making >= 2 epitope contacts.\n"
            f"Gates: FR3/FR4 closure, clash-free; Protenix-v1 joint-template CDR3 RMSD <= 2.0 A, pLDDT >= 70.0.\n"
            f"Return JSON: {{\"cdr3_sequence\": \"...\", \"cdr3_pdb\": \"ATOM ...\"}}\n\n"
            f"ANTIGEN + VHH FRAMEWORK PDB:\n{target.get('vhh_framework_minimal_pdb', target.get('minimal_pdb', ''))}"
        )
    elif task_id == "M9":
        user = (
            f"[Task M9 — De Novo RNA Backbone | Target {tid}]\n"
            f"Generate 3D RNA backbone coordinates matching topology '{target.get('target_topology_class')}' "
            f"and length {target.get('length')}.\n"
            f"Gates: O3'-P bond geometry, D-ribose chirality, 3D base-pair topology and Rg bounds; "
            f"2x ComplexMPNN -> Protenix-v1 C4' RMSD <= 4.0 A.\n"
            f"Return JSON: {{\"pdb\": \"ATOM ...\"}}"
        )
    elif task_id == "M10":
        user = (
            f"[Task M10 — 3D RNA Motif Scaffolding | Target {tid}]\n"
            f"Scaffold the 3D RNA motif below into a complete RNA sequence and 3D backbone.\n"
            f"Gates: D-ribose chirality, submitted motif C4' RMSD <= 2.0 A; Protenix-v1 refolded "
            f"motif <= 2.5 A and global C4' RMSD <= 4.5 A.\n"
            f"Return JSON: {{\"sequence\": \"...\", \"motif_placement_1based\": [...], \"pdb\": \"ATOM ...\"}}\n\n"
            f"RNA MOTIF PDB:\n{target.get('minimal_pdb', '')}"
        )
    elif task_id == "M11":
        user = (
            f"[Task M11 — Unanchored Pocket Ligand Co-Design | Target {tid}]\n"
            f"Generate a novel small-molecule ligand (consistent SMILES + 3D SDF) occupying >= 50% of the "
            f"pocket cavity around centroid {target.get('pocket_centroid')}.\n"
            f"Gates: clash-free, PoseBusters pass, AutoDock Vina score-only <= -3.5 and local <= -5.0 kcal/mol.\n"
            f"Return JSON: {{\"smiles\": \"...\", \"sdf\": \"...\"}}\n\n"
            f"POCKET PDB:\n{target.get('minimal_pdb', '')}"
        )
    else:
        raise ValueError(f"Unsupported task_id: {task_id}")
    return SYSTEM_PROMPT_A0, user
