#!/usr/bin/env python3.12
"""Reproducibly compute and persist all v7/v9 statistical checks from active data/mvp9_v2 & outputs/eval_v2."""
import glob
import json
import pathlib
from collections import Counter, defaultdict
import numpy as np
from scipy.stats import binomtest

ROOT = pathlib.Path("<BDFE_ROOT>")
VD = json.loads((ROOT / "paper/scratch/verified_data.json").read_text())
V4 = json.loads((ROOT / "paper/scratch/v4_audit_stats.json").read_text())
AT = json.loads((ROOT / "paper/scratch/track_at_results.json").read_text())

CELL_DEF = [
    ("Protein", "Sequence", ["M1"]),
    ("RNA", "Sequence", ["M2"]),
    ("DNA", "Sequence", ["M3"]),
    ("SmallMol", "Sequence", ["M4"]),
    ("Protein", "Structure", ["M5", "M6"]),
    ("RNA", "Structure", ["M9"]),
    ("Protein", "Co-Design", ["M7", "M8a", "M8c"]),
    ("RNA", "Co-Design", ["M10"]),
    ("SmallMol", "Co-Design", ["M8b", "M11"]),
]
CELL_DEF_M6 = [
    ("Protein", "Sequence", ["M1"]),
    ("RNA", "Sequence", ["M2"]),
    ("DNA", "Sequence", ["M3"]),
    ("SmallMol", "Sequence", ["M4"]),
    ("Protein", "Structure", ["M5"]),
    ("RNA", "Structure", ["M9"]),
    ("Protein", "Co-Design", ["M6", "M7", "M8a", "M8c"]),
    ("RNA", "Co-Design", ["M10"]),
    ("SmallMol", "Co-Design", ["M8b", "M11"]),
]
TASKS_ALL = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8a", "M8b", "M8c", "M9", "M10", "M11"]


def load_jsonl(p):
    return [json.loads(ln) for ln in open(p) if ln.strip()]


def mcnemar_exact(a_list, b_list):
    n11 = sum(1 for a, b in zip(a_list, b_list) if a and b)
    n10 = sum(1 for a, b in zip(a_list, b_list) if a and not b)
    n01 = sum(1 for a, b in zip(a_list, b_list) if not a and b)
    n00 = sum(1 for a, b in zip(a_list, b_list) if not a and not b)
    p = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    return {"n11": n11, "n10": n10, "n01": n01, "n00": n00, "p": p}


def cc(p, c):
    return max(0.0, (p - c) / (1.0 - c)) if c < 1.0 else p


def first_sample(rows):
    rs = sorted(rows, key=lambda x: x.get("sample_idx", 0))
    assert rs and rs[0].get("sample_idx") == 0, f"Missing sample_idx==0 in {rs[:1]}"
    return rs[0]


# 1. Exact random chance baselines from verified_data.json
rand_key = "control:RandomSequence"
chance_base = {
    tk: float((VD["per_model_groups"][rand_key]["groups"].get(f"{tk}:main") or {}).get("pass_at_1") or 0.0)
    for tk in TASKS_ALL
}

# 2. Load ACTIVE dataset metadata strictly from data/mvp9_v2/{main,private}
meta_by_tid = {}
for subdir in ["main", "private"]:
    for p in sorted((ROOT / "data/mvp9_v2" / subdir).glob("*.jsonl")):
        for row in load_jsonl(p):
            if "target_id" in row:
                meta_by_tid[row["target_id"]] = row

# 3. Exact active 539 targets, Pass@1 (explicit sample_idx==0), and active structural clusters
task_targets = {}
target_cluster = {}
task_cluster_info = {}
astra_p1 = {}
a1_p1 = {}
scored_a1 = {}

for tk in TASKS_ALL:
    rows_a0 = [r for r in load_jsonl(ROOT / f"outputs/eval_v2/scored_trackA_aihub_gpt-6.3-astra_{tk}.jsonl") if r.get("variant") == "main"]
    by_t0 = defaultdict(list)
    for r in rows_a0:
        by_t0[r["target_id"]].append(r)
    tids = sorted(by_t0.keys())
    task_targets[tk] = tids
    for tid in tids:
        astra_p1[tid] = 1.0 if first_sample(by_t0[tid]).get("strict_pass") else 0.0

    rows_a1 = [r for r in load_jsonl(ROOT / f"outputs/eval_v2/scored_trackA1_harbor_aihub_gpt-6.3-astra_3600s_{tk}.jsonl") if r.get("variant") == "main"]
    by_t1 = defaultdict(list)
    for r in rows_a1:
        by_t1[r["target_id"]].append(r)
    for tid in tids:
        r1 = first_sample(by_t1[tid])
        a1_p1[tid] = 1.0 if r1.get("strict_pass") else 0.0
        scored_a1[tid] = r1

    key_used = Counter()
    clusters = set()
    for tid in tids:
        row = meta_by_tid.get(tid, {})
        meta = row.get("meta") or {}
        cid = row.get("pair_id") or meta.get("pair_id") or row.get("cluster30") or meta.get("cluster30") or row.get("cluster_id") or meta.get("cluster_id")
        if cid:
            src = "pair_id" if (row.get("pair_id") or meta.get("pair_id")) else ("cluster30" if (row.get("cluster30") or meta.get("cluster30")) else "cluster_id")
            key_used[src] += 1
            target_cluster[tid] = f"{tk}:{cid}"
            clusters.add(f"{tk}:{cid}")
        else:
            key_used["target_id"] += 1
            target_cluster[tid] = tid
            clusters.add(tid)
    task_cluster_info[tk] = {
        "n_targets": len(tids),
        "n_clusters": len(clusters),
        "key_sources": dict(key_used),
    }

# 4. M7 Paired Reversal (Astra A0 vs RFdiffusion-MPNN, N=44 matched targets)
a0_m7 = [r for r in load_jsonl(ROOT / "outputs/eval_v2/scored_trackA_aihub_gpt-6.3-astra_M7.jsonl") if r.get("variant") == "main"]
tb_m7 = [r for r in load_jsonl(ROOT / "outputs/eval_v2/scored_trackB_RFdiffusion-MPNN_M7.jsonl") if r.get("variant") == "main"]


def group_by_t(rows):
    d = defaultdict(list)
    for r in rows:
        d[r["target_id"]].append(r)
    for k in d:
        d[k].sort(key=lambda x: x.get("sample_idx", 0))
    return d


ga0, gtb = group_by_t(a0_m7), group_by_t(tb_m7)
m7_tids = sorted(set(ga0) & set(gtb))


def geom_full(r):
    return bool(r.get("geom_ok")) and bool(r.get("submitted_motif_ok")) and bool(r.get("motif_id_preserved"))


a_g4 = [any(geom_full(r) for r in ga0[t][:4]) for t in m7_tids]
b_g4 = [any(geom_full(r) for r in gtb[t][:4]) for t in m7_tids]
a_p4 = [any(bool(r.get("strict_pass")) for r in ga0[t][:4]) for t in m7_tids]
b_p4 = [any(bool(r.get("strict_pass")) for r in gtb[t][:4]) for t in m7_tids]
a_g1 = [geom_full(first_sample(ga0[t])) for t in m7_tids]
b_g1 = [geom_full(first_sample(gtb[t])) for t in m7_tids]
a_p1 = [bool(first_sample(ga0[t]).get("strict_pass")) for t in m7_tids]
b_p1 = [bool(first_sample(gtb[t]).get("strict_pass")) for t in m7_tids]
shared20 = [i for i in range(len(m7_tids)) if a_g4[i] and b_g4[i]]

m7_reversal = {
    "n_targets": len(m7_tids),
    "pass4_geom": {"astra": sum(a_g4), "astra_pct": round(100.0 * sum(a_g4) / len(m7_tids), 1),
                   "rfdiff": sum(b_g4), "rfdiff_pct": round(100.0 * sum(b_g4) / len(m7_tids), 1),
                   "mcnemar": mcnemar_exact(a_g4, b_g4)},
    "pass4_final": {"astra": sum(a_p4), "astra_pct": round(100.0 * sum(a_p4) / len(m7_tids), 1),
                    "rfdiff": sum(b_p4), "rfdiff_pct": round(100.0 * sum(b_p4) / len(m7_tids), 1),
                    "mcnemar": mcnemar_exact(a_p4, b_p4)},
    "shared_geom_pass4": {"n_shared": len(shared20),
                          "astra_final": sum(a_p4[i] for i in shared20),
                          "rfdiff_final": sum(b_p4[i] for i in shared20),
                          "mcnemar": mcnemar_exact([a_p4[i] for i in shared20], [b_p4[i] for i in shared20])},
    "pass1_geom": {"astra": sum(a_g1), "astra_pct": round(100.0 * sum(a_g1) / len(m7_tids), 1),
                   "rfdiff": sum(b_g1), "rfdiff_pct": round(100.0 * sum(b_g1) / len(m7_tids), 1),
                   "mcnemar": mcnemar_exact(a_g1, b_g1)},
    "pass1_final": {"astra": sum(a_p1), "astra_pct": round(100.0 * sum(a_p1) / len(m7_tids), 1),
                    "rfdiff": sum(b_p1), "rfdiff_pct": round(100.0 * sum(b_p1) / len(m7_tids), 1),
                    "mcnemar": mcnemar_exact(a_p1, b_p1)},
}

# 5. Best Track B Pass@1 (explicit sample_idx==0) & Active-Cluster Bootstrap Sensitivity
tb_files_by_task = defaultdict(dict)
for p in glob.glob(str(ROOT / "outputs/eval_v2/scored_trackB_*.jsonl")):
    bn = pathlib.Path(p).name[len("scored_trackB_"):-len(".jsonl")]
    for tk in sorted(TASKS_ALL, key=len, reverse=True):
        if bn.endswith("_" + tk):
            tb_files_by_task[tk][bn[:-(len(tk) + 1)]] = p
            break

tb_p1 = {}
for tk in TASKS_ALL:
    bm = VD["best_trackb_p1"][tk]["model"].replace("trackB:", "")
    fp = next(v for k, v in tb_files_by_task[tk].items() if k.lower() == bm.lower())
    by_tb = defaultdict(list)
    for r in load_jsonl(fp):
        if r.get("variant") == "main":
            by_tb[r["target_id"]].append(r)
    for tid in task_targets[tk]:
        tb_p1[tid] = 1.0 if first_sample(by_tb[tid]).get("strict_pass") else 0.0


def score_subset(d, cdef, excl=()):
    cs = []
    for _, _, tks in cdef:
        kept = [tk for tk in tks if tk not in excl]
        if not kept:
            continue
        cs.append(float(np.mean([cc(float(np.mean([d[t] for t in task_targets[tk]])), chance_base[tk]) for tk in kept])))
    return float(np.mean(cs)) * 100.0


def cboot_diff(da, db, cdef, excl=(), n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    tclus = {}
    for _, _, tks in cdef:
        for tk in tks:
            if tk in excl:
                continue
            cm = defaultdict(list)
            for tid in task_targets[tk]:
                cm[target_cluster[tid]].append(tid)
            tclus[tk] = list(cm.values())
    pa, pb = score_subset(da, cdef, excl), score_subset(db, cdef, excl)
    diffs = []
    for _ in range(n_boot):
        ca, cb = [], []
        for _, _, tks in cdef:
            kept = [tk for tk in tks if tk not in excl]
            if not kept:
                continue
            ta, tb = [], []
            for tk in kept:
                cl = tclus[tk]
                idx = rng.integers(0, len(cl), size=len(cl))
                sa = [da[t] for ci in idx for t in cl[ci]]
                sb = [db[t] for ci in idx for t in cl[ci]]
                ta.append(cc(float(np.mean(sa)), chance_base[tk]))
                tb.append(cc(float(np.mean(sb)), chance_base[tk]))
            ca.append(float(np.mean(ta)))
            cb.append(float(np.mean(tb)))
        diffs.append((float(np.mean(ca)) - float(np.mean(cb))) * 100.0)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"astra": round(pa, 2), "spec": round(pb, 2), "diff": round(pa - pb, 2), "ci95": [round(float(lo), 2), round(float(hi), 2)]}


sens = {
    "all_13": cboot_diff(astra_p1, tb_p1, CELL_DEF, ()),
    "excl_M4_M5_M9_10tasks": cboot_diff(astra_p1, tb_p1, CELL_DEF, ("M4", "M5", "M9")),
    "excl_smallmol_M5_M9_8tasks": cboot_diff(astra_p1, tb_p1, CELL_DEF, ("M4", "M5", "M9", "M8b", "M11")),
    "m6_in_codesign": cboot_diff(astra_p1, tb_p1, CELL_DEF_M6, ()),
}

# 6. Exact 539-target Astra A1 Waterfall (full reproducible classification)
raw_a1 = {}
for fp in glob.glob(str(ROOT / "outputs/**/trackA1*astra_3600s*.jsonl"), recursive=True):
    for r in load_jsonl(fp):
        if r.get("variant") == "main":
            raw_a1[r["target_id"]] = r

task_w = {}
for _, _, tks in CELL_DEF:
    for tk in tks:
        c = chance_base[tk]
        task_w[tk] = (1.0 / 9.0) * (1.0 / len(tks)) * (1.0 / len(task_targets[tk])) * (1.0 / (1.0 - c)) * 100.0

wf_cnt = Counter()
wf_del = Counter()
err_types = Counter()
for tk in TASKS_ALL:
    for tid in task_targets[tk]:
        sr = scored_a1[tid]
        rr = raw_a1.get(tid, {})
        if sr.get("parseable"):
            cat = "parseable"
        else:
            e = str(rr.get("error") or "")
            err_types[e] += 1
            if e == "BadRequestError":
                cat = "safety"
            elif "timeout" in e.lower():
                cat = "timeout"
            elif "missing" in e.lower() or e == "" or "no_output" in e.lower() or "output.json" in e.lower():
                cat = "missing_output"
            else:
                cat = "api_error"
        wf_cnt[cat] += 1
        wf_del[cat] += (a1_p1[tid] - astra_p1[tid]) * task_w[tk]

# 7. Track AT Model x Protocol Interaction
ma = AT["models"]["GPT-6.3 Astra"]["by_task"]
ms = AT["models"]["GPT-6.2 Sol"]["by_task"]
tasks_at = ["M1", "M2", "M4", "M6", "M9", "M11"]
folding_at = ["M1", "M2", "M6", "M9"]
at_inter = {}
for label, tset in [
    ("all_48", tasks_at),
    ("excl_M9_40", [t for t in tasks_at if t != "M9"]),
    ("folding_32", folding_at),
    ("folding_excl_M9_24", [t for t in folding_at if t != "M9"]),
]:
    n = sum(ma[t]["n"] for t in tset)
    a_a0 = sum(ma[t]["a0_pass"] for t in tset) / n * 100.0
    a_at = sum(ma[t]["at_pass"] for t in tset) / n * 100.0
    a_a1 = sum(ma[t]["a1_pass"] for t in tset) / n * 100.0
    s_a0 = sum(ms[t]["a0_pass"] for t in tset) / n * 100.0
    s_at = sum(ms[t]["at_pass"] for t in tset) / n * 100.0
    s_a1 = sum(ms[t]["a1_pass"] for t in tset) / n * 100.0
    at_inter[label] = {
        "n": n,
        "astra": {"a0": round(a_a0, 2), "at": round(a_at, 2), "a1": round(a_a1, 2), "a1_minus_at": round(a_a1 - a_at, 2)},
        "sol": {"a0": round(s_a0, 2), "at": round(s_at, 2), "a1": round(s_a1, 2), "a1_minus_at": round(s_a1 - s_at, 2)},
        "interaction_sol_minus_astra_pp": round((s_a1 - s_at) - (a_a1 - a_at), 2),
    }
at_inter["mean_turns"] = {
    "astra_at": round(float(np.mean([ma[t]["at_mean_turns"] for t in tasks_at])), 2),
    "sol_at": round(float(np.mean([ms[t]["at_mean_turns"] for t in tasks_at])), 2),
}

hs_astra = next(r["harbor_stats"] for r in VD["scoreboard_rows"] if r["model"] == "harbor:gpt-6.3-astra_3600s")
a0_total = score_subset(astra_p1, CELL_DEF)
a1_total = score_subset(a1_p1, CELL_DEF)
tb_total = score_subset(tb_p1, CELL_DEF)

out = {
    "metadata_source": "data/mvp9_v2",
    "total_targets": sum(v["n_targets"] for v in task_cluster_info.values()),
    "total_clusters": sum(v["n_clusters"] for v in task_cluster_info.values()),
    "m7_reversal": m7_reversal,
    "interface_sensitivity": sens,
    "astra_a0_total": round(a0_total, 4),
    "astra_a1_total": round(a1_total, 4),
    "best_spec_total": round(tb_total, 4),
    "astra_harbor_stats": hs_astra,
    "astra_waterfall": {
        "a0": round(a0_total, 4),
        "a1": round(a1_total, 4),
        "counts": dict(wf_cnt),
        "deltas_pp": {k: round(v, 4) for k, v in wf_del.items()},
        "error_types": dict(err_types),
    },
    "track_at_interaction": at_inter,
    "task_cluster_info": task_cluster_info,
    "entity_contrib_v4": V4["molecule_class_contributions"],
}
(ROOT / "paper/scratch/v7_stats.json").write_text(json.dumps(out, indent=2))
print(f"VERIFIED: A0={a0_total:.4f}% A1={a1_total:.4f}% Spec={tb_total:.4f}% | clusters={out['total_clusters']}/{out['total_targets']}")
print("M2 cluster info:", task_cluster_info["M2"])
print("Sensitivity (active data/mvp9_v2):", json.dumps(sens, indent=2))
print("Waterfall:", out["astra_waterfall"])
