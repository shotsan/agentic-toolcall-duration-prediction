"""
Parallel driver for measure_v2.

Lanes:
  puller      : pulls images ahead, at most MAX_IMAGES on disk at once
  native lane : one worker, P-cores 0-15, runs the native perf pass (timing-sensitive)
  cg lanes    : CG_WORKERS workers, each pinned to two E-cores, run the Cachegrind pass.
                Cachegrind counts are simulated, so the core type does not change them.
An image is deleted once both passes for its instance are written.
Resumable: instances already present in both output files are skipped.
"""
from __future__ import annotations
import json, queue, sys, threading, time
from collections import defaultdict
sys.path.insert(0, __import__("os").path.dirname(__file__))
import measure_v2 as m

MAX_IMAGES = 4
CG_CPUS = ["16-17", "18-19", "20-21", "22-23"]

by = defaultdict(list)
for l in open(m.DATA / "trajs_commands.jsonl"):
    r = json.loads(l); by[r["instance_id"]].append(r)
dn, dc = m.done(m.NATIVE_OUT, by), m.done(m.CG_OUT, by)
todo = [i for i in by if not (i in dn and i in dc)]

fn = open(m.NATIVE_OUT, "a"); fc = open(m.CG_OUT, "a")
wlock = threading.Lock()
slots = threading.Semaphore(MAX_IMAGES)
quiet = m.QUIET   # held by pulls, image deletes, and native timing: native timing runs alone
native_q, cg_q = queue.Queue(), queue.Queue()
pending = {}           # iid -> set of passes still to run
plock = threading.Lock()
t_start = time.time(); finished = [0]


class LockedFile:
    def __init__(self, f): self.f = f
    def write(self, s):
        with wlock: self.f.write(s)
    def flush(self):
        with wlock: self.f.flush()


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def release(iid, which):
    with plock:
        pending[iid].discard(which)
        last = not pending[iid]
    if last:
        time.sleep(2)
        with quiet:
            m.sh(["docker", "rmi", "-f", m.image(iid)])
        slots.release()
        finished[0] += 1
        el = time.time() - t_start
        log(f"done {iid} ({finished[0]}/{len(todo)}, {el/3600:.1f} h elapsed)")


def puller():
    for iid in todo:
        slots.acquire()
        img = m.image(iid)
        ok = m.sh(["docker", "image", "inspect", img]).returncode == 0
        tries = 0
        while not ok and tries < 3:
            with quiet:
                ok = m.sh(["docker", "pull", img], timeout=3600).returncode == 0
            tries += 1
            if not ok: time.sleep(60)
        if not ok:
            log(f"pull failed {iid}"); slots.release(); continue
        with plock:
            pending[iid] = set()
            if iid not in dn: pending[iid].add("n")
            if iid not in dc: pending[iid].add("c")
        if iid not in dn: native_q.put(iid)
        if iid not in dc: cg_q.put(iid)
    native_q.put(None)
    for _ in CG_CPUS: cg_q.put(None)


def native_worker():
    while (iid := native_q.get()) is not None:
        with quiet:
            paused = list(m.ACTIVE_CG)
            for c in paused: m.sh(["docker", "pause", c])
            time.sleep(1)
            try: m.native_pass(iid, m.image(iid), by[iid], LockedFile(fn))
            except Exception as e: log(f"native error {iid}: {e!r}")
            finally:
                for c in paused: m.sh(["docker", "unpause", c])
        release(iid, "n")


def cg_worker(cpus):
    while (iid := cg_q.get()) is not None:
        try: m.cachegrind_pass(iid, m.image(iid), by[iid], LockedFile(fc), cpus)
        except Exception as e: log(f"cachegrind error {iid}: {e!r}")
        release(iid, "c")


log(f"{len(todo)} instances to do")
ts = [threading.Thread(target=puller), threading.Thread(target=native_worker)]
ts += [threading.Thread(target=cg_worker, args=(c,)) for c in CG_CPUS]
for t in ts: t.start()
for t in ts: t.join()
log("all done")
