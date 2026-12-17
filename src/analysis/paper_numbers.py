"""
Compute every number and figure in the paper from data/ and write
paper/numbers.tex (LaTeX macros) and paper/fig_*.pdf.

Inputs
  data/trajs_commands.jsonl        commands in agent order
  data/swe_verified_durations.jsonl  wall-clock duration (ground truth, Oct 2026 replay)
  data/measure_v2.jsonl            native perf counts + Cachegrind per-process counts
  data/apriori_scores.jsonl        static estimators

Run:  python3 src/analysis/paper_numbers.py
"""
from __future__ import annotations
from pathlib import Path
import json, re
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA, PAPER, RES = ROOT / "data", ROOT / "paper", ROOT / "results"
F_CLK = 5.1e9          # measured P-core clock of the i7-13700F
THR = 2.0              # Continuum's pin threshold (s)
TIMEOUT = 119.0        # replay timeout of the ground-truth run
plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42})

M = {}                 # macro name -> text


def put(name, val, fmt="{}"):
    M[name] = fmt.format(val) if not isinstance(val, str) else val


def rho(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return spearmanr(a, b).correlation if len(a) > 2 else float("nan")


def f2(x):
    return f"{x:.2f}".replace("-", "$-$")


def comma(n):
    return f"{int(n):,}"


# ---------------------------------------------------------------- ground truth
gt = {}
for l in open(DATA / "swe_verified_durations.jsonl"):
    r = json.loads(l)
    gt.setdefault((r["instance_id"], r["step"]), r)
order = []
seen = set()
for l in open(DATA / "trajs_commands.jsonl"):
    r = json.loads(l)
    k = (r["instance_id"], r["step"])
    if k not in seen:
        seen.add(k); order.append(k)
order.sort()
g = pd.DataFrame([{"iid": k[0], "step": k[1], "dur": gt[k]["duration_s"],
                   "cmd": gt[k]["command"]} for k in order if k in gt])
n_tasks_all, n_cmds_all = g.iid.nunique(), len(g)
n_timeout = int((g.dur >= TIMEOUT).sum())
g = g[g.dur < TIMEOUT].reset_index(drop=True)

# ------------------------------------------------------------ history estimators
tok = g.cmd.str.split()
g["k1"] = tok.str[0].fillna("")
g["k2"] = tok.str[:2].str.join(" ").fillna("")


def online(key):
    S, N, out, GS, GN = {}, {}, [], 0.0, 0
    for k, a in zip(g[key], g.dur):
        out.append(S[k] / N[k] if N.get(k) else (GS / GN if GN else 0.1))
        S[k] = S.get(k, 0.0) + a; N[k] = N.get(k, 0) + 1; GS += a; GN += 1
    return np.array(out)


g["hist_tool"] = online("k1")
g["hist_arg"] = online("k2")

# ------------------------------------------------------------------- categories
def category(c):
    s = c.strip()
    if re.search(r"\bpytest\b|runtests\.py|\btox\b|unittest|\bnose", s): return "test"
    if re.search(r"pip (-q )?install|setup\.py|compileall|\bmake\b|conda install", s): return "install/build"
    if re.search(r"(^|\s|&&\s*)(applypatch|sed -i|perl -pi|patch\b)|cat\s*(<<[^>]*)?>|tee\b", s): return "edit"
    if re.search(r"(^|\s|=\S*\s)python3?\b", s): return "Python script"
    if re.search(r"^(nl|sed|cat|grep|rg|ls|head|tail|find|wc|git|echo|printf|awk|tree)\b", s): return "read"
    return "other"


g["cat"] = g.cmd.map(category)

# --------------------------------------------------------------- static scores
st = {}
for l in open(DATA / "apriori_scores.jsonl"):
    r = json.loads(l)
    st[(r["instance_id"], r["step"])] = r["scores"]
for name in ("bytecode_count", "weighted_bytecode", "complexity_bigO", "wcet_bound"):
    g[name] = [st.get((a, b), {}).get(name, np.nan) for a, b in zip(g.iid, g.step)]

# ----------------------------------------------------------- measurement run v2
N, C, pdone = {}, {}, set()
for fpath in sorted(DATA.glob("measure_v2*.jsonl")):
    for l in open(fpath):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue                    # line being written by a running worker
        if r.get("phase_done"):
            pdone.add((r["instance_id"], r["phase"]))
            continue
        (N if r["phase"] == "native" else C)[(r["instance_id"], r["step"])] = r
done = {i for i, p in pdone if p == "cachegrind" and (i, "native") in pdone}


conda_ir, conda_tasks = [], set()
for k, c in C.items():
    for v in ((c or {}).get("procs") or {}).values():
        if "conda shell" in v.get("cmd", ""):
            conda_ir.append(v.get("Ir", 0)); conda_tasks.add(k[0])


def cg_fields(c):
    P = (c or {}).get("procs") or {}
    ir = sum(v.get("Ir", 0) for v in P.values())
    ll = sum(v.get("ILmr", 0) + v.get("DLmr", 0) + v.get("DLmw", 0) for v in P.values())
    bm = sum(v.get("Bcm", 0) + v.get("Bim", 0) for v in P.values())
    return ir, ll, bm, len(P)


rows = []
for i, r in g.iterrows():
    k = (r.iid, r.step)
    n, c = N.get(k), C.get(k)
    ir, ll, bm, npr = cg_fields(c)
    rows.append(dict(meas=r.iid in done and n is not None and c is not None,
                     ins=(n or {}).get("instructions"), ins_u=(n or {}).get("instructions_u"),
                     cyc=(n or {}).get("cycles"), cyc_u=(n or {}).get("cycles_u"),
                     task_s=((n or {}).get("task_clock_ms") or np.nan) / 1e3,
                     wall_v2=(n or {}).get("wall_s"),
                     cg_timeout=bool((c or {}).get("timeout")), ir=ir, ll=ll, bm=bm, nproc=npr))
g = pd.concat([g, pd.DataFrame(rows)], axis=1)
g["W"] = g.ir + 100 * g.ll + 15 * g.bm
g["cg_time"] = g.W / F_CLK
g["cg_ins_time"] = g.ir / F_CLK
g["mispred"] = g.bm
g["native_time"] = g.cyc / F_CLK

m = g[g.meas & ~g.cg_timeout & (g.ir > 0) & g.ins_u.notna() & (g.ins_u > 0)].copy()
partial = len(done) < n_tasks_all
put("TasksMeasured", comma(len(done)))
put("TasksAll", comma(n_tasks_all))
put("CmdsAll", comma(n_cmds_all))
put("CmdsTimeout", comma(n_timeout))
put("CmdsEval", comma(len(g)))
put("CmdsMeas", comma(len(m)))
put("CgUnfinished", comma(int((g.meas & g.cg_timeout).sum())))
M["PartialFlag"] = (r"\textcolor{red}{[partial: %s of %s tasks measured]}"
                    % (comma(len(done)), comma(n_tasks_all))) if partial else ""

# ------------------------------------------------------------- IV. characterization
d = g.dur
put("DurMedian", f"{d.median():.2f}")
put("DurPNinety", f"{d.quantile(.9):.2f}")
put("DurPNinetyNine", f"{d.quantile(.99):.1f}")
put("DurMax", f"{d.max():.0f}")
put("NLong", comma((d >= 1).sum()))
put("NLongTwo", comma((d > THR).sum()))
put("LongShareCount", f"{100*(d>=1).mean():.1f}")
put("LongShareTime", f"{100*d[d>=1].sum()/d.sum():.0f}")
put("ShortShareCount", f"{100*(d<0.2).mean():.0f}")
for w, tag in (("ls", "Ls"), ("pytest", "Pytest"), ("python", "Python")):
    x = d[g.k1 == w]
    put(f"N{tag}", comma(len(x)))
    put(f"{tag}Min", f"{x.min():.2f}")
    put(f"{tag}Max", f"{x.max():.1f}")
put("LsLaMedian", f"{d[g.cmd.str.strip() == 'ls -la'].median():.2f}")
put("LsLaN", comma((g.cmd.str.strip() == "ls -la").sum()))
big = g.groupby("k1").dur.agg(["count", lambda s: s.quantile(.95) / s.quantile(.05)])
big = big[big["count"] >= 20]
put("NWordsTwenty", comma(len(big)))
put("WordsSpreadTen", comma((big.iloc[:, 1] >= 10).sum()))

cats = ["read", "edit", "Python script", "test", "install/build", "other"]
cat_rows = []
for cname in cats:
    x = g[g.cat == cname]
    cat_rows.append((cname, len(x), x.dur.median(), x.dur.quantile(.99), 100 * x.dur.sum() / d.sum(),
                     (x.dur >= 1).sum()))
tab2 = "\n".join(f"{c} & {comma(n)} & {med:.2f} & {p99:.1f} & {sh:.0f}\\% & {comma(nl)}\\\\"
                 for c, n, med, p99, sh, nl in cat_rows)
M["TabCategories"] = tab2

# start-up and parallelism (measured subset)
triv = m[m.cmd.str.strip().isin(["ls -la", "ls", "pwd", "ls -la src"])]
put("CondaIr", f"{np.median(conda_ir)/1e9:.2f}" if conda_ir else "n/a")
put("CondaTasks", comma(len(conda_tasks)))
put("TrivIns", f"{triv.ins.median()/1e9:.2f}")
put("TrivDur", f"{triv.dur.median():.2f}")
put("TrivN", comma(len(triv)))
par = m.task_s / m.wall_v2
put("ParMedian", f"{par.median():.2f}")
put("ParAboveOneFive", comma((par > 1.5).sum()))
put("ParRuntests", f"{par[m.cmd.str.contains('runtests.py')].median():.1f}")
put("GHzMedian", f"{(m.cyc / m.task_s / 1e9).median():.1f}")
put("IPCMedian", f"{(m.ins / m.cyc).median():.2f}")
put("RhoNativeAll", f2(rho(m.native_time, m.dur)))
put("RhoNativeLong", f2(rho(m.native_time[m.dur >= 1], m.dur[m.dur >= 1])))
put("RhoTaskAll", f2(rho(m.task_s, m.dur)))

# ------------------------------------------------------------- III. validation
ratio = m.ir / m.ins_u
put("ValRatioMedian", f"{ratio.median():.2f}")
put("ValRatioPTen", f"{ratio.quantile(.1):.2f}")
put("ValRatioPNinety", f"{ratio.quantile(.9):.2f}")
put("ValRho", f2(rho(m.ir, m.ins_u)))
put("CycModelRatio", f"{(m.W / m.cyc_u).median():.2f}")
put("CycModelRho", f2(rho(m.W, m.cyc_u)))

# ------------------------------------------------------------- VI. evaluation
est = [("Tool-name history", "hist_tool", True), ("Argument history", "hist_arg", True),
       ("Native cycles/$f$ (measured)", "native_time", True),
       ("Cachegrind time", "cg_time", True), ("Cachegrind instructions/$f$", "cg_ins_time", True),
       ("Mispredict count", "mispred", False),
       ("Bytecode count", "bytecode_count", False), ("Weighted bytecode", "weighted_bytecode", False),
       ("Complexity class", "complexity_bigO", False), ("WCET bound", "wcet_bound", False)]
L = m.dur >= 1
LL2 = m.dur > THR
lines = []
for name, col, secs in est:
    x = m[col]
    ok = x.notna()
    ra = rho(x[ok], m.dur[ok]); rl = rho(x[ok & L], m.dur[ok & L])
    if secs:
        above = int((x[LL2] > THR).sum()); below = int((x[~LL2] <= THR).sum())
        pl = f"{above} & {comma(below)}"
    else:
        pl = "-- & --"
    lines.append(f"{name} & {comma(ok.sum())} & {f2(ra)} & {f2(rl)} & {pl}\\\\")
    key = re.sub(r"[^A-Za-z]", "", name)
    put(f"Rho{key}", f2(ra)); put(f"RhoLong{key}", f2(rl))
    if secs:
        put(f"Above{key}", str(int((x[LL2] > THR).sum())))
        put(f"Below{key}", comma(int((x[~LL2] <= THR).sum())))
M["TabMain"] = "\n".join(lines)
put("MeasLong", comma(int(L.sum())))
put("MeasLongTwo", comma(int(LL2.sum())))
put("MeasShortTwo", comma(int((~LL2).sum())))
# d0 check: adding a 0.1 s floor does not change placement
same = all(int(((m[c] + 0.1)[LL2] > THR).sum()) == int((m[c][LL2] > THR).sum()) for c in ("cg_time",))
put("FloorNoChange", "does not change" if same else "changes")

# long commands: parallelism and Cachegrind/native agreement
Lm = m[m.dur >= 1]
parL = Lm.task_s / Lm.wall_v2
put("ParLongMedian", f"{parL.median():.1f}")
put("ParLongAboveOneFive", comma((parL > 1.5).sum()))
pyL = Lm[Lm.cat == "Python script"]
put("ParPyLong", f"{(pyL.task_s / pyL.wall_v2).median():.1f}" if len(pyL) else "n/a")
put("NPyLong", comma(len(pyL)))
rL = Lm.ir / Lm.ins_u
put("ValRatioLongMedian", f"{rL.median():.2f}")
infl = Lm[rL > 2]
put("InflN", comma(len(infl)))
put("InflTestN", comma((infl.cat == "test").sum()))
put("InflMaxRatio", f"{rL.max():.0f}")
ok_long = Lm[rL <= 2]
put("NotInflN", comma(len(ok_long)))
put("RhoLongCgNotInfl", f2(rho(ok_long.cg_time, ok_long.dur)))
put("RhoLongNatNotInfl", f2(rho(ok_long.native_time, ok_long.dur)))
put("RhoLongTaskWall", f2(rho(Lm.task_s, Lm.dur)))
mx = (Lm.cg_time / Lm.dur).idxmax() if len(Lm) else None
if mx is not None:
    put("CgMaxDur", f"{Lm.dur[mx]:.0f}"); put("CgMaxEst", comma(round(Lm.cg_time[mx])))
# how often history gives a long command an estimate below 1 s
put("HistLongBelowOne", comma((Lm.hist_tool < 1).sum()))

# per category
cat_lines = []
for cname in cats:
    x = m[m.cat == cname]
    if len(x) < 10:
        continue
    cat_lines.append(f"{cname} & {comma(len(x))} & {f2(rho(x.hist_tool, x.dur))} & "
                     f"{f2(rho(x.hist_arg, x.dur))} & {f2(rho(x.cg_time, x.dur))}\\\\")
M["TabPerCat"] = "\n".join(cat_lines)

# where work and duration separate
tr = m[(m.cat == "test") & (m.dur >= 1)]
put("TestN", comma(len(tr)))
put("TestRatio", f"{(tr.cg_time / tr.dur).median():.1f}")
put("TestPar", f"{(tr.task_s / tr.wall_v2).median():.1f}")
ib = m[(m.cat == "install/build") & (m.dur >= 1)]
put("InstN", comma(len(ib)))
put("InstWorkShare", f"{(ib.task_s / ib.wall_v2).median():.2f}")

# running example rows
def ex(mask):
    x = m[mask].sort_values("dur", ascending=False)
    return x.iloc[0] if len(x) else None
exrows = []
lsla = m[m.cmd.str.strip() == "ls -la"]
if len(lsla):
    exrows.append((r"\cmd{ls -la} (median of %d)" % len(lsla), lsla.dur.median(), lsla.hist_tool.median(),
                   lsla.cg_time.median()))
for lab, mask in ((r"\cmd{ls -la \&\& <tree walk>}", m.cmd.str.startswith("ls -la &&")),
                  (r"\cmd{pip install ...}", m.cmd.str.contains("pip install")),
                  (r"\cmd{python tests/runtests.py ...}", m.cmd.str.contains("runtests.py")),
                  (r"\cmd{pytest ...}", m.k1 == "pytest")):
    r = ex(mask)
    if r is not None:
        exrows.append((lab, r.dur, r.hist_tool, r.cg_time))
M["TabExamples"] = "\n".join(f"{a} & {b:.2f} & {c:.2f} & {e:.2f}\\\\" for a, b, c, e in exrows)

# ------------------------------------------------------------------ figures
fig, ax = plt.subplots(figsize=(3.45, 1.6))
s = np.sort(d.values)
ax.plot(s, np.arange(1, len(s) + 1) / len(s), label="share of commands")
ax.plot(s, np.cumsum(s) / s.sum(), label="share of tool time")
ax.axvline(1, color="0.6", lw=.5); ax.set_xscale("log")
ax.set_xlabel("duration (s)", labelpad=1); ax.set_ylabel("cumulative share", labelpad=1)
ax.legend(fontsize=6, frameon=False, loc="upper left"); ax.tick_params(labelsize=6)
plt.tight_layout(pad=.2); plt.savefig(PAPER / "fig_cdf.pdf"); plt.close()

fig, ax = plt.subplots(figsize=(3.45, 1.7))
ax.scatter(m.ins_u, m.ir, s=2, alpha=.3, lw=0, rasterized=True)
lo, hi = m.ins_u.min() * .5, m.ins_u.max() * 2
ax.plot([lo, hi], [lo, hi], "k--", lw=.6)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("native user-mode instructions (perf)", labelpad=1)
ax.set_ylabel("Cachegrind instructions", labelpad=1); ax.tick_params(labelsize=6)
plt.tight_layout(pad=.2); plt.savefig(PAPER / "fig_validate.pdf", dpi=300); plt.close()

fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.6), sharey=True)
for a, col, t in ((axs[0], "hist_tool", "Tool-name history"), (axs[1], "cg_time", "Cachegrind time")):
    y = m[col].clip(lower=1e-4)
    a.axhspan(1e-4, THR, color="0.93", lw=0)
    a.scatter(m.dur[~L], y[~L], s=1.5, alpha=.25, color="0.5", lw=0, rasterized=True)
    a.scatter(m.dur[L], y[L], s=4, color="C3", lw=0, rasterized=True, label=r"duration $\geq$1 s")
    a.plot([1e-2, 400], [1e-2, 400], "k--", lw=.6)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(.05, 120); a.set_ylim(1e-4, 1000)
    a.set_title(t, fontsize=7, pad=2); a.set_xlabel("duration (s)", labelpad=1); a.tick_params(labelsize=6)
axs[0].set_ylabel("estimate (s)", labelpad=1)
axs[1].legend(fontsize=5.5, frameon=False, loc="lower right")
plt.tight_layout(pad=.15, w_pad=.4); plt.savefig(PAPER / "fig_scatter.pdf", dpi=300); plt.close()

# ------------------------------------------------------------------ write
with open(PAPER / "numbers.tex", "w") as fh:
    fh.write("% generated by src/analysis/paper_numbers.py -- do not edit\n")
    for k, v in M.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
g.drop(columns=["cmd"]).to_csv(RES / "paper_table.csv", index=False)
print(f"tasks measured {len(done)}/{n_tasks_all}; commands with measurements {len(m)}; macros {len(M)}")
for k in ("ValRatioMedian", "ValRho", "RhoToolnamehistory", "RhoCachegrindtime", "RhoLongToolnamehistory",
          "RhoLongCachegrindtime", "AboveCachegrindtime", "MeasLongTwo", "RhoNativeAll", "CycModelRatio"):
    print(k, M.get(k))
