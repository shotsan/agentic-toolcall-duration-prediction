"""
Evaluate estimators on the v2 measurements (P-core pinned, native perf ground truth).

Ground truth per command (native pass):
  wall_s, P-core instructions and cycles, task-clock (CPU time).
Per-container floor: median wall/instructions/cycles of the `true` steps (-1, -2),
i.e. the cost of `docker exec bash -lc` itself. Command work = measurement - floor.

Cachegrind estimate (pass B), per process p: W_p = Ir + 100*LLmiss + 15*mispredicts.
  W_sum : sum over all processes
  W_tree: process-tree rule; sibling processes that run the same program
          (2 or more under one parent) are treated as parallel workers and
          contribute their maximum, not their sum. Everything else is summed.
Time estimate: d_hat = d0 + W / f, d0 = the container's measured floor wall,
f = 5.1 GHz (the measured P-core clock; perf reports 5.07 GHz under load).

History baselines (no knowledge of the command's work), in task order:
  tool-name history : running mean of earlier durations with the same first word
  argument history  : same, keyed by the first two words
"""
from __future__ import annotations
from pathlib import Path
import json, sys
from collections import defaultdict
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
DATA, RES = ROOT / "data", ROOT / "results"
F = 5.1e9


def load():
    nat = [json.loads(l) for l in open(DATA / "native_perf_v2.jsonl")]
    cg = {(r["instance_id"], r["step"]): r for r in map(json.loads, open(DATA / "cachegrind_v2.jsonl"))}
    floor = defaultdict(list)
    rows = []
    for r in nat:
        if r["step"] in (-1, -2):
            floor[r["instance_id"]].append(r)
    for r in nat:
        if r["step"] < 0:
            continue
        k = (r["instance_id"], r["step"])
        fl = floor[r["instance_id"]]
        f_wall = np.median([x["wall_s"] for x in fl]) if fl else np.nan
        f_ins = np.median([x.get("p_instructions") or 0 for x in fl]) if fl else np.nan
        f_cyc = np.median([x.get("p_cycles") or 0 for x in fl]) if fl else np.nan
        c = cg.get(k)
        row = dict(iid=r["instance_id"], step=r["step"], cmd=r["command"],
                   wall=r["wall_s"], timed_out=r["timed_out"],
                   ins=r.get("p_instructions"), cyc=r.get("p_cycles"),
                   cpu_s=(r.get("task_clock_ms") or np.nan) / 1e3,
                   f_wall=f_wall, f_ins=f_ins, f_cyc=f_cyc,
                   cg_ok=bool(c and c.get("has_valgrind") and not c.get("timed_out") and c.get("processes")))
        if row["cg_ok"]:
            procs = c["processes"]
            ws, irs = {}, 0
            for p in procs:
                n = p["counts"] or {}
                ws[p["pid"]] = n.get("Ir", 0) + 100 * (n.get("ILmr", 0) + n.get("DLmr", 0)) \
                    + 15 * (n.get("Bcm", 0) + n.get("Bim", 0))
                irs += n.get("Ir", 0)
            row["cg_ir"] = irs
            row["W_sum"] = sum(ws.values())
            row["W_tree"] = tree_work(procs, ws)
            row["nproc"] = len(procs)
        rows.append(row)
    return pd.DataFrame(rows)


def tree_work(procs, ws):
    pids = {p["pid"] for p in procs}
    kids = defaultdict(list)
    roots = []
    for p in procs:
        if p["ppid"] in pids and p["ppid"] != p["pid"]:
            kids[p["ppid"]].append(p)
        else:
            roots.append(p)
    prog = {p["pid"]: (p["cmd"].split() or ["?"])[0] for p in procs}

    def work(pid, depth=0):
        if depth > 200:
            return ws[pid]
        groups = defaultdict(list)
        for ch in kids[pid]:
            groups[prog[ch["pid"]]].append(work(ch["pid"], depth + 1))
        tot = ws[pid]
        for g in groups.values():
            tot += max(g) if len(g) >= 2 else sum(g)
        return tot
    return sum(work(p["pid"]) for p in roots)


def history(d):
    d = d.sort_values(["iid", "step"]).reset_index(drop=True)
    tok = d.cmd.str.split()
    d["k1"] = tok.str[0].fillna("")
    d["k2"] = tok.str[:2].str.join(" ").fillna("")
    for key, col in (("k1", "hist1"), ("k2", "hist2")):
        S, N, out, gs, gn = {}, {}, [], 0.0, 0
        for k, a in zip(d[key], d.wall):
            out.append(S[k] / N[k] if N.get(k) else (gs / gn if gn else 0.1))
            S[k] = S.get(k, 0) + a; N[k] = N.get(k, 0) + 1; gs += a; gn += 1
        d[col] = out
    return d


def report(d):
    d = d[~d.timed_out].copy()
    d["cg_sum"] = d.f_wall + d.W_sum / F
    d["cg_tree"] = d.f_wall + d.W_tree / F
    ok = d.cg_ok
    print(f"commands {len(d)}  cachegrind finished {ok.sum()}  not finished {(~ok).sum()}")
    print(f"floor wall median {d.f_wall.median():.3f}s  floor instr median {d.f_ins.median():.3g}")
    print(f"P-core clock: cycles/cpu_s median {(d.cyc / (d.cpu_s*1e9)).median():.2f} GHz")
    x = d[ok]
    work_ins = (x.ins - x.f_ins).clip(lower=1)
    print(f"work check: cachegrind Ir / native (instr - floor): median {(x.cg_ir / work_ins).median():.2f}, "
          f"Spearman {spearmanr(x.cg_ir, work_ins).correlation:.3f}")
    print(f"native IPC of command work: median {((x.ins-x.f_ins)/(x.cyc-x.f_cyc).clip(lower=1)).median():.2f}")
    print(f"parallelism cpu/wall: median {(x.cpu_s/x.wall).median():.2f}, >1.5: {(x.cpu_s/x.wall>1.5).sum()}")
    h = x.wall >= 1; L = x.wall > 2
    print(f"\nfinished set: n={len(x)}, >=1s {h.sum()}, >2s {L.sum()}")
    for c, name in (("hist1", "tool-name history"), ("hist2", "argument history"),
                    ("cg_sum", "Cachegrind time (sum)"), ("cg_tree", "Cachegrind time (tree)")):
        r = spearmanr(x.wall, x[c]).correlation; rh = spearmanr(x.wall[h], x[c][h]).correlation
        print(f"{name:24s} rho {r:.2f}  >=1s {rh:.2f}  >2s above: {(x[c][L] > 2).sum()}/{L.sum()}  "
              f"<=2s below: {(x[c][~L] <= 2).sum()}/{(~L).sum()}  median est/wall {(x[c]/x.wall).median():.2f}")
    if (~ok).any():
        print("\nnot finished under Cachegrind:", (~ok).sum(), "wall median", d.wall[~ok].median())
    d.to_csv(RES / "eval_v2.csv", index=False)


if __name__ == "__main__":
    report(history(load()))
