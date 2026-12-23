"""Phase breakdown diagnostic for hsa_c8 candidate + hs_init env bench. Diagnostic only; not official score."""
import json, os, subprocess, sys, tempfile, time, hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_multi as cm

DATA = cm.DATA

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
    src, x, outp, recp = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    t0 = time.perf_counter_ns()
    spec = spec_from_file_location("probe_target", src)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    REC["import_ms"] = (time.perf_counter_ns() - t0) / 1e6
    F = mod.FastHSA
    import ctypes as _ct
    _orig_cdll = _ct.CDLL
    def _cdll(*a, **kw):
        tt = time.perf_counter_ns(); r = _orig_cdll(*a, **kw); add("cdll_load", time.perf_counter_ns() - tt); return r
    _ct.CDLL = _cdll
    for meth, key in (("__init__", "hsa_init"), ("func", "hs_get_kernel"),
                      ("malloc", "malloc"), ("free", "free"),
                      ("h2d", "h2d"), ("d2h", "d2h"), ("launch", "launch_host"), ("sync", "sync")):
        wrap(F, meth, key)
    _winit = F.__init__
    def _init(self, *a, **kw):
        _winit(self, *a, **kw)
        REC["hs_init_inner_us"] = getattr(self, "init_timings_us", None)
    F.__init__ = _init
    import os as _os
    PERK = _os.environ.get("Q17_PERK") == "1"
    REC["perk_mode"] = PERK
    _names = {}
    _of = F.func
    def _func(self, name):
        k = _of(self, name)
        try: _names[k.value] = name.decode()
        except Exception: pass
        return k
    F.func = _func
    _ol = F.launch
    def _launch(self, fn, grid, block, args):
        t = time.perf_counter_ns()
        r = _ol(self, fn, grid, block, args)
        if PERK:
            self.sync()
            nm = _names.get(fn.value if hasattr(fn, "value") else int(fn), "?")
            d = REC.setdefault("per_kernel", {}); e = d.setdefault(nm, [0, 0])
            e[0] += time.perf_counter_ns() - t; e[1] += 1
            REC.setdefault("grid", {}).setdefault(nm, [list(grid), list(block), len(args)])
        return r
    F.launch = _launch
    for fn, key in (("read_nhw", "read_nhw"), ("write_nhw", "write_nhw"), ("run_buffers", "run_buffers")):
        wrap(mod, fn, key)
    t1 = time.perf_counter_ns()
    mod.main(x, outp, "cuda:0")
    REC["main_ms"] = (time.perf_counter_ns() - t1) / 1e6
    REC["sums_ms"] = {k: v / 1e6 for k, v in REC["sums"].items()}
    with open(recp, "w", encoding="utf8") as f:
        json.dump(REC, f, indent=1)

if __name__ == "__main__":
    main()
'''

# Env-var micro bench: CDLL + hs_init(+timings) + hs_load only, fresh process each time.
INITCHILD = r'''
import ctypes, json, sys, time
lib = sys.argv[1]
t0 = time.perf_counter_ns()
e = ctypes.CDLL(lib)
t1 = time.perf_counter_ns()
e.hs_init.restype = ctypes.c_int
e.hs_init_v.restype = ctypes.c_int
e.hs_init_v.argtypes = [ctypes.c_int]
e.hs_init_timings.restype = ctypes.POINTER(ctypes.c_double)
rc = e.hs_init_v(int(sys.argv[3]))
t2 = time.perf_counter_ns()
inner = None
if rc == 0:
    p = e.hs_init_timings(); inner = [p[i] for i in range(6)]
code = open(sys.argv[2], "rb").read()
buf = ctypes.create_string_buffer(code, len(code))
e.hs_load.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong]; e.hs_load.restype = ctypes.c_int
rc2 = e.hs_load(ctypes.cast(buf, ctypes.c_void_p), len(code))
t3 = time.perf_counter_ns()
print(json.dumps({"cdll_ms": (t1-t0)/1e6, "hs_init_ms": (t2-t1)/1e6, "hs_load_ms": (t3-t2)/1e6, "rc": rc, "rc2": rc2, "inner_us": inner}))
'''

ENVSETS = [
    ("v0_base", {"Q17_V": "0"}),
    ("v1_q64", {"Q17_V": "1"}),
    ("v2_cpuswq", {"Q17_V": "2"}),
    ("v3_mallocring", {"Q17_V": "3"}),
]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def median(v):
    v = sorted(v); return v[len(v)//2]


def main():
    r15a, data, report = sys.argv[1], sys.argv[2], sys.argv[3]
    import numpy as np
    report = Path(report)
    if report.exists():
        raise FileExistsError(report)
    raw = cm.read_arch(r15a)
    x = np.load(data, mmap_mode="r", allow_pickle=False)
    idx = np.random.default_rng(20261222).permutation(np.arange(1200, 1600)).tolist()
    info = dict(job=os.getenv("SLURM_JOB_ID"), node=os.getenv("SLURMD_NODENAME"),
                python=sys.version, purpose="diagnostic hsa_c8 phase breakdown + hs_init env bench")
    with tempfile.TemporaryDirectory(prefix="r15probe-") as tmp:
        work = Path(tmp); root = work / "arm"
        for member, payload in sorted(raw.items()):
            dst = root / member; dst.parent.mkdir(parents=True, exist_ok=True)
            if member == "submission/device.bin":
                continue
            if member in ("submission/main.py", "submission/build_kernel.py"):
                payload = cm.patch_hsa_c8(payload.decode("utf8")).encode("utf8")
            dst.write_bytes(payload)
        sub = root / "submission"
        (sub / "hsa_engine.cpp").write_text(cm.HSA_CPP, encoding="utf8")
        t = time.perf_counter()
        subprocess.run([sys.executable, "-I", "-B", "build_kernel.py", "hip"], cwd=sub, check=True,
                       capture_output=True, text=True, timeout=110)
        dtk = os.environ.get("DTKROOT", "/public/software/compiler/dtk-25.04.2")
        cmd = ["g++", "-O2", "-shared", "-fPIC", "-std=c++17", "-I", dtk + "/.hyhal/include",
               "-L", dtk + "/lib", "-Wl,-rpath," + dtk + "/lib", "-o", "libhsa_engine.so",
               "hsa_engine.cpp", "-lhsa-runtime64"]
        subprocess.run(cmd, cwd=sub, check=True, capture_output=True, text=True, timeout=110)
        info["build_s"] = time.perf_counter() - t
        ip = work / "x.npy"; op = work / "out.npy"; rec = work / "rec.json"
        np.save(ip, np.ascontiguousarray(x[idx], dtype="<f4"), allow_pickle=False)
        runs = []
        for i in range(3):
            if op.exists(): op.unlink()
            t0 = time.perf_counter_ns()
            p = subprocess.run([sys.executable, "-I", "-B", "-c", WORKER, str(sub / "main.py"),
                                str(ip), str(op), str(rec)], cwd=root, capture_output=True, text=True, timeout=60)
            wall = (time.perf_counter_ns() - t0) / 1e6
            if p.returncode:
                info["error"] = p.stderr[-1500:]; break
            r = json.loads(rec.read_text(encoding="utf8")); r["wall_ms"] = wall
            runs.append(r)
        info["runs"] = runs
        # per-kernel timing pass (sync after every launch; timing not comparable to wall)
        if op.exists(): op.unlink()
        e3 = dict(os.environ); e3["Q17_PERK"] = "1"
        pk = subprocess.run([sys.executable, "-I", "-B", "-c", WORKER, str(sub / "main.py"),
                             str(ip), str(op), str(rec)], cwd=root, env=e3, capture_output=True, text=True, timeout=120)
        if pk.returncode == 0:
            rr = json.loads(rec.read_text(encoding="utf8"))
            info["per_kernel_ms"] = {k: [round(v[0] / 1e6, 2), v[1]] for k, v in sorted(rr.get("per_kernel", {}).items(), key=lambda kv: -kv[1][0])}
            info["grid"] = rr.get("grid", {})
        else:
            info["per_kernel_error"] = pk.stderr[-1200:]
        if runs:
            info["median"] = {}
            keys = ["wall_ms", "import_ms", "main_ms"] + list(runs[0]["sums_ms"].keys())
            for k in keys:
                vals = sorted((rr[k] if k in rr else rr["sums_ms"][k]) for rr in runs)
                info["median"][k] = vals[len(vals)//2]
            inn = [rr.get("hs_init_inner_us") for rr in runs if rr.get("hs_init_inner_us")]
            if inn:
                info["median"]["hs_init_inner_us"] = [median([v[i] for v in inn]) for i in range(6)]
        bench = {}
        child = work / "initchild.py"; child.write_text(INITCHILD, encoding="utf8")
        for name, env in ENVSETS:
            e2 = dict(os.environ); e2.update(env)
            samples = []
            p = None
            for _ in range(3):
                p = subprocess.run([sys.executable, "-I", "-B", str(child), str(sub / "libhsa_engine.so"),
                                    str(sub / "device.bin"), env["Q17_V"]], cwd=sub, env=e2, capture_output=True, text=True, timeout=60)
                if p.returncode == 0 and p.stdout.strip():
                    try:
                        samples.append(json.loads(p.stdout.strip().splitlines()[-1]))
                    except Exception:
                        pass
            if samples:
                bench[name] = {k: median([s[k] for s in samples]) for k in ("cdll_ms", "hs_init_ms", "hs_load_ms")}
                bench[name]["rc"] = samples[0]["rc"]; bench[name]["rc2"] = samples[0]["rc2"]
                if samples[0].get("inner_us"):
                    bench[name]["inner_ms"] = [median([s["inner_us"][i] for s in samples]) / 1000.0 for i in range(6)]
                bench[name]["n"] = len(samples)
            else:
                bench[name] = {"error": ((p.stderr if p else "") or "")[-600:]}
        info["env_bench"] = bench
        report.write_text(json.dumps(info, indent=1), encoding="utf8")
        print(json.dumps(info.get("median", info), indent=1))
        print(json.dumps(bench, indent=1))

if __name__ == "__main__":
    main()
