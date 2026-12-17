"""
Corrected measurement pipeline (v2).

Per instance, two fresh containers, both pinned to the P-cores (CPUs 0-15):

  Phase A (native): replay the commands in trajectory order. For each command,
    record wall-clock duration and hardware counters for every process in the
    container (perf stat --for-each-cgroup on the container's cgroup):
    P-core instructions, cycles, branch misses, and task-clock (CPU time).

  Phase B (cachegrind): fresh container, same order. Each command runs under
    valgrind --tool=cachegrind --trace-children=yes with a per-command output
    directory and per-PID valgrind logs (which record each process's parent PID),
    so the process tree is kept and per-process work can be combined later.

Fixes over v1:
  * every command gets its own output directory;
  * after every command, every process in the container except PID 1 is killed,
    so nothing from a timed-out command leaks into the next one;
  * timeout raised so long commands finish (native 600 s, cachegrind 5400 s);
  * pinned to P-cores, so durations and counters refer to one core type.

Output: data/measure_v2.jsonl, one record per (instance, step, phase).
Resumable per (instance, phase).

Usage: python measure_v2.py [start] [count]
"""
from __future__ import annotations
from pathlib import Path as _P
ROOT = _P(__file__).resolve().parents[2]
DATA = ROOT / "data"
import json, re, shlex, subprocess, sys, time
from collections import defaultdict

import os
OUT = DATA / os.environ.get("MV2_OUT", "measure_v2.jsonl")
CPUS = os.environ.get("MV2_CPUS", "0-15")   # P-cores of the i7-13700F (cpu_core PMU)
PHASES = tuple(os.environ.get("MV2_PHASES", "native,cachegrind").split(","))
REVERSE = os.environ.get("MV2_REVERSE") == "1"
LONG_FIRST = os.environ.get("MV2_LONG_FIRST") == "1"   # tasks with >=1 s commands first
PART = os.environ.get("MV2_PART")                     # "even" or "odd" positions of the long-first list
NATIVE_TIMEOUT = 600
CG_TIMEOUT = 5400
EVENTS = ("cpu_core/instructions/,cpu_core/instructions/u,cpu_core/cycles/,"
          "cpu_core/cycles/u,cpu_core/branch-misses/,task-clock")

KILL_ALL = ("for p in /proc/[0-9]*; do q=${p#/proc/}; "
            "[ \"$q\" != 1 ] && [ \"$q\" != $$ ] && kill -9 \"$q\" 2>/dev/null; done; true")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def image(iid):
    return f"swebench/sweb.eval.x86_64.{iid.replace('__', '_1776_')}:latest".lower()


def sh(args, timeout=None):
    return subprocess.run(args, capture_output=True, text=True, errors="replace",
                          timeout=timeout)


def load_cmds():
    """Commands in trajectory order, one per (instance, step), timeout rows kept."""
    by, seen = defaultdict(list), set()
    for l in open(DATA / "trajs_commands.jsonl"):
        r = json.loads(l)
        k = (r["instance_id"], r["step"])
        if k in seen:
            continue
        seen.add(k)
        by[r["instance_id"]].append(r)
    for v in by.values():
        v.sort(key=lambda r: r["step"])
    return by


def done_phases():
    """Phases finished by any worker (all data/measure_v2*.jsonl files)."""
    s = set()
    for f in DATA.glob("measure_v2*.jsonl"):
        for l in open(f):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            if r.get("phase_done"):
                s.add((r["instance_id"], r["phase"]))
    return s


def start_container(img):
    cid = sh(["docker", "run", "-d", "--rm", "--cpuset-cpus", CPUS, "-w", "/testbed",
              img, "sleep", "infinity"]).stdout.strip()
    full = sh(["docker", "inspect", "-f", "{{.Id}}", cid]).stdout.strip()
    return full


def cleanup(cid):
    sh(["docker", "exec", cid, "bash", "-c", KILL_ALL], timeout=60)


def parse_perf(text):
    names = {"cpu_core/instructions/": "instructions", "cpu_core/instructions/u": "instructions_u",
             "cpu_core/cycles/": "cycles", "cpu_core/cycles/u": "cycles_u",
             "cpu_core/branch-misses/": "branch_misses", "task-clock": "task_clock_ms"}
    vals = {}
    for line in text.splitlines():
        f = line.split(",")
        if len(f) >= 3 and f[2] in names:
            try:
                vals[names[f[2]]] = float(f[0])
            except ValueError:
                vals[names[f[2]]] = None
    return vals


def phase_native(iid, cid, cmds, out):
    scope = f"system.slice/docker-{cid}.scope"
    for r in cmds:
        rec = {"instance_id": iid, "step": r["step"], "phase": "native"}
        args = ["perf", "stat", "-a", "-x,", "-e", EVENTS, "--for-each-cgroup", scope,
                "--", "docker", "exec", "-w", "/testbed", cid, "bash", "-lc", r["command"]]
        t0 = time.perf_counter()
        try:
            p = sh(args, timeout=NATIVE_TIMEOUT)
            rec["wall_s"] = time.perf_counter() - t0
            rec["returncode"] = p.returncode
            rec.update(parse_perf(p.stderr))
            rec["out_tail"] = p.stdout[-300:]
            rec["timeout"] = False
        except subprocess.TimeoutExpired:
            rec["wall_s"] = time.perf_counter() - t0
            rec["timeout"] = True
        cleanup(cid)
        out.write(json.dumps(rec) + "\n"); out.flush()


AGG = r'''
import glob, json, os, re, sys
d = sys.argv[1]
procs = {}
for f in glob.glob(d + "/cg.out.*"):
    pid = f.rsplit(".", 1)[1]
    ev = None; cmd = ""
    for line in open(f, errors="ignore"):
        if line.startswith("cmd:"): cmd = line[4:].strip()[:200]
        if line.startswith("events:"): ev = line.split()[1:]
        if line.startswith("summary:") and ev:
            procs[pid] = dict(zip(ev, map(int, line.split()[1:]))); procs[pid]["cmd"] = cmd
for f in glob.glob(d + "/vg.log.*"):
    pid = f.rsplit(".", 1)[1]
    for line in open(f, errors="ignore"):
        m = re.search(r"Parent PID:\s*(\d+)", line)
        if m:
            procs.setdefault(pid, {})["ppid"] = m.group(1); break
print("AGGJSON " + json.dumps(procs))
'''


def phase_cachegrind(iid, cid, cmds, out):
    inst = sh(["docker", "exec", cid, "bash", "-lc",
               "command -v valgrind || (apt-get update -y && apt-get install -y valgrind)"],
              timeout=900)
    has = sh(["docker", "exec", cid, "bash", "-lc", "command -v valgrind"]).returncode == 0
    subprocess.run(["docker", "exec", "-i", cid, "bash", "-c", "cat > /tmp/agg.py"],
                   input=AGG, text=True, capture_output=True, timeout=30)
    for r in cmds:
        rec = {"instance_id": iid, "step": r["step"], "phase": "cachegrind", "has_valgrind": has}
        if has:
            d = f"/tmp/cg_{r['step']}"
            vg = (f"rm -rf {d} && mkdir -p {d} && cd /testbed && "
                  f"valgrind --tool=cachegrind --branch-sim=yes --cache-sim=yes "
                  f"--trace-children=yes --cachegrind-out-file={d}/cg.out.%p "
                  f"--log-file={d}/vg.log.%p bash -lc {shlex.quote(r['command'])}")
            t0 = time.perf_counter()
            try:
                q = sh(["docker", "exec", "-w", "/testbed", cid, "bash", "-c", vg],
                       timeout=CG_TIMEOUT)
                rec["returncode"] = q.returncode
                rec["out_tail"] = q.stdout[-300:]
                rec["timeout"] = False
            except subprocess.TimeoutExpired:
                rec["timeout"] = True
            rec["cg_wall_s"] = time.perf_counter() - t0
            cleanup(cid)
            a = sh(["docker", "exec", cid, "python3", "/tmp/agg.py", d], timeout=120)
            m = re.search(r"AGGJSON (.*)", a.stdout)
            rec["procs"] = json.loads(m.group(1)) if m else {}
            sh(["docker", "exec", cid, "rm", "-rf", d], timeout=60)
        out.write(json.dumps(rec) + "\n"); out.flush()


def run_phase(iid, img, cmds, phase, out):
    cid = start_container(img)
    if not cid:
        log(f"  {iid} {phase}: container start failed"); return False
    try:
        (phase_native if phase == "native" else phase_cachegrind)(iid, cid, cmds, out)
    finally:
        sh(["docker", "kill", cid])
    out.write(json.dumps({"instance_id": iid, "phase": phase, "phase_done": True}) + "\n")
    out.flush()
    return True


def main():
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
    by = load_cmds()
    insts = list(by)[start:start + count]
    if LONG_FIRST:
        nlong = defaultdict(int)
        for l in open(DATA / "swe_verified_durations.jsonl"):
            r = json.loads(l)
            if 1.0 <= r["duration_s"] < 119.0:
                nlong[r["instance_id"]] += 1
        longs = sorted([i for i in insts if nlong[i]], key=lambda i: -nlong[i])
        rest = [i for i in insts if not nlong[i]]
        if PART == "even":      # P-core worker: even long tasks, then odd ones (native only by then), then rest
            insts = longs[0::2] + longs[1::2] + rest
        elif PART == "odd":     # E-core Cachegrind worker: odd long tasks, then the rest from the end
            insts = longs[1::2] + rest[::-1]
        else:
            insts = longs + rest
    if REVERSE:
        insts = insts[::-1]
    out = open(OUT, "a")
    for i, iid in enumerate(insts):
        done = done_phases()          # re-read: another worker may have finished it
        todo = [p for p in PHASES if (iid, p) not in done]
        if not todo:
            continue
        img = image(iid)
        log(f"[{i+1}/{len(insts)}] {iid}: {len(by[iid])} cmds, phases {todo}")
        if sh(["docker", "image", "inspect", img]).returncode != 0:
            p = sh(["docker", "pull", img], timeout=3600)
            if p.returncode != 0:
                log(f"  pull failed: {p.stderr.strip()[-200:]}"); continue
        try:
            for ph in todo:
                t0 = time.time()
                run_phase(iid, img, by[iid], ph, out)
                log(f"  {ph} done in {time.time()-t0:.0f}s")
        finally:
            sh(["docker", "rmi", "-f", img])
    out.close()


if __name__ == "__main__":
    main()
