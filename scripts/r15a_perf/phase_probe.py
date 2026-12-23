"""Read-only phase timing probe for the frozen R15A package (diagnostic only, not an official timer).

Never modifies R15A.zip. Measures: python startup, module import, and per-phase wall time inside main()
(weight/input upload, device allocation, each kernel launch, sync, d2h, output write, free).
"""
import argparse, json, os, shutil, subprocess, sys, tempfile, time, zipfile, hashlib
from pathlib import Path

R15A = "05cf78064c448c427de66c318100ba714992849e9046288b2466f9262b3f9f2d"
DATA = "acc169d7bbea351262eeb3d5d804a1b65aac2072d6425e72fb7318450a3b8233"
MEMBERS = ("requirements.txt", "submission/BUILD.md", "submission/build_kernel.py",
           "submission/device.bin", "submission/main.py", "submission/weights/model.pt")
SEED = 20261222

def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def extract(r15a, target):
    with open(r15a, "rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != R15A:
            raise ValueError("R15A.zip sha mismatch")
        src.seek(0)
        with zipfile.ZipFile(src) as z:
            if sorted(z.namelist()) != sorted(MEMBERS):
                raise ValueError("unexpected members")
            for name in MEMBERS:
                dst = target / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as inf, open(dst, "xb") as outf:
                    shutil.copyfileobj(inf, outf)

WORKER = r'''
import sys, time, json
from importlib.util import spec_from_file_location, module_from_spec

REC = {"sums": {}, "counts": {}}

def add(k, ns):
    REC["sums"][k] = REC["sums"].get(k, 0) + int(ns)
    REC["counts"][k] = REC["counts"].get(k, 0) + 1

def wrap(obj, name, key):
    orig = getattr(obj, name)
    def fn(*a, **kw):
        t = time.perf_counter_ns()
        r = orig(*a, **kw)
        add(key, time.perf_counter_ns() - t)
        return r
    setattr(obj, name, fn)

def main():
    src, x, mask, outp = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    t0 = time.perf_counter_ns()
    spec = spec_from_file_location("r15a_phase_target", src)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    REC["import_ms"] = (time.perf_counter_ns() - t0) / 1e6
    D = mod.DirectAccelerator
    orig_init = D.__init__
    def init(self, ds):
        t = time.perf_counter_ns(); orig_init(self, ds); add("dacc_init", time.perf_counter_ns() - t)
    D.__init__ = init
    for meth, key in (("_find_lib", "find_lib_cdll"), ("malloc", "malloc"), ("free", "free"),
                      ("h2d", "h2d"), ("d2h", "d2h"), ("sync", "sync"), ("launch", "launch_host")):
        wrap(D, meth, key)
    for fn, key in (("read_nhw", "read_nhw"), ("write_nhw", "write_nhw"), ("run_buffers", "run_buffers")):
        wrap(mod, fn, key)
    t1 = time.perf_counter_ns()
    mod.main(x, mask, "cuda:0")
    REC["main_ms"] = (time.perf_counter_ns() - t1) / 1e6
    REC["sums_ms"] = {k: v / 1e6 for k, v in REC["sums"].items()}
    with open(outp, "w", encoding="utf8") as f:
        json.dump(REC, f, indent=1)

if __name__ == "__main__":
    main()
'''

def run_case(work, root, inp):
    rec = work / "rec.json"
    out = work / "out.npy"
    if out.exists(): out.unlink()
    t0 = time.perf_counter_ns()
    p = subprocess.run([sys.executable, "-I", "-B", "-c", WORKER, str(root / "submission/main.py"),
                        str(inp), str(out), str(rec)], capture_output=True, text=True, timeout=120)
    wall = (time.perf_counter_ns() - t0) / 1e6
    if p.returncode:
        raise RuntimeError("worker failed %s %s" % (p.returncode, p.stderr[-2000:]))
    r = json.loads(rec.read_text(encoding="utf8"))
    r["wall_ms"] = wall
    r["out_sha"] = sha(out)
    return r

def bench(code, cwd, n=3):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter_ns()
        subprocess.run([sys.executable, "-I", "-B", "-c", code], cwd=cwd, check=True, timeout=60)
        ts.append((time.perf_counter_ns() - t0) / 1e6)
    return ts

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r15a", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    report = Path(a.out).resolve()
    if report.exists():
        raise FileExistsError(report)
    if sha(a.data) != DATA:
        raise ValueError("bad data sha")
    import numpy as np
    x = np.load(a.data, mmap_mode="r", allow_pickle=False)
    idx = np.random.default_rng(SEED).permutation(np.arange(1200, 1600)).tolist()
    with tempfile.TemporaryDirectory(prefix="r15phase-") as tmp:
        work = Path(tmp); root = work / "pkg"; root.mkdir()
        extract(a.r15a, root)
        inp = work / "x.npy"
        np.save(inp, np.ascontiguousarray(x[idx], dtype="<f4"), allow_pickle=False)
        info = dict(purpose="phase timing diagnostic; not official speed or dice", job=os.getenv("SLURM_JOB_ID"),
                    node=os.getenv("SLURMD_NODENAME"), python=sys.version, numpy=np.__version__,
                    r15a_sha256=R15A, data_sha256=DATA, input_sha256=sha(inp),
                    baseline_python_ms=bench("pass", work, 3),
                    baseline_import_ms=bench("import sys; sys.path.insert(0,'submission'); import main", root, 3),
                    runs=[])
        info["baseline_python_ms_min"] = min(info["baseline_python_ms"])
        info["baseline_import_ms_min"] = min(info["baseline_import_ms"])
        for i in range(3):
            info["runs"].append(run_case(work, root, inp))
            with open(report, "w", encoding="utf8") as f:
                json.dump(info, f, indent=1)
        r = info["runs"]
        info["median"] = {k: sorted(rr[k] for rr in r)[1] for k in ("wall_ms", "import_ms", "main_ms")}
        print(json.dumps({k: info[k] for k in ("job", "node", "baseline_python_ms_min", "baseline_import_ms_min")}))
        for rr in r:
            print("RUN wall=%.1f import=%.1f main=%.1f sums=%s" % (rr["wall_ms"], rr["import_ms"], rr["main_ms"],
                  {k: round(v, 2) for k, v in sorted(rr["sums_ms"].items(), key=lambda kv: -kv[1])}))
            print("COUNTS", rr["counts"])

if __name__ == "__main__":
    main()