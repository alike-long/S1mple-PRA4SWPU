"""Micro-benchmark: host->device copy variants (pageable / locked / async / file-backed).
Each (size, variant) runs in its own child process so a crash is isolated and reported.
Runs on a DCU node; prints one JSON line. Diagnostic only; never touches model numerics."""
import ctypes, json, mmap, os, statistics, subprocess, sys
import numpy as np

DTK = os.environ.get("DTKROOT", "/public/software/compiler/dtk-25.04.2")
HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.join(HERE, "libhsa_engine.so")
VARIANTS = ("pageable", "lock_copy_unlock", "async_pageable", "lock_async_unlock", "file_mmap_pageable", "lock_once_plain")


def build():
    if os.path.exists(SO):
        return 0
    cmd = ["g++", "-O2", "-shared", "-fPIC", "-std=c++17", "-I", DTK + "/.hyhal/include",
           "-L", DTK + "/lib", "-Wl,-rpath," + DTK + "/lib", "-o", SO, "hsa_engine.cpp", "-lhsa-runtime64"]
    p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=110)
    print("build rc", p.returncode, p.stderr[-1500:], flush=True)
    return p.returncode


def child(mb, vi):
    n = mb << 20
    var = vi if vi < 5 else 0
    lib = ctypes.CDLL(SO)
    u64, vp, i32, dbl = ctypes.c_ulonglong, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_double)
    lib.hs_init.restype = ctypes.c_int
    lib.hs_malloc.argtypes = [u64, ctypes.POINTER(u64)]; lib.hs_malloc.restype = ctypes.c_int
    lib.hs_free.argtypes = [u64]
    lib.hs_h2d_v.argtypes = [u64, vp, u64, i32, dbl]; lib.hs_h2d_v.restype = ctypes.c_int
    lib.hs_lock.argtypes = [vp, u64]; lib.hs_lock.restype = ctypes.c_int
    lib.hs_unlock.argtypes = [vp]; lib.hs_unlock.restype = ctypes.c_int
    lib.hs_d2h.argtypes = [vp, u64, u64]; lib.hs_d2h.restype = ctypes.c_int
    assert lib.hs_init() == 0
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, size=n, dtype=np.uint8)
    back = np.empty_like(arr)
    baddr = ctypes.addressof(ctypes.c_char.from_buffer(back))
    dst = u64(); assert lib.hs_malloc(n, ctypes.byref(dst)) == 0
    tout = (ctypes.c_double * 4)()
    entry = dict(mb=mb, variant=VARIANTS[vi])
    mm = None
    if vi == 4:
        fp = os.path.join(HERE, "h2d_src_%d.bin" % mb)
        with open(fp, "wb") as f:
            f.write(arr.tobytes())
        fm = open(fp, "rb"); mm = mmap.mmap(fm.fileno(), 0, access=mmap.ACCESS_COPY)
        a = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    else:
        a = ctypes.addressof(ctypes.c_char.from_buffer(arr))
    ts, lock_ts, copy_ts, rc = [], [], [], 0
    if vi == 5:
        rc = lib.hs_lock(vp(a), n)
        if rc == 0:
            for _ in range(12):
                lib.hs_h2d_v(dst, a, n, 4, tout); ts.append(tout[3])
            lib.hs_d2h(vp(baddr), dst, n)
            lib.hs_unlock(vp(a))
    else:
        for _ in range(12):
            rc = lib.hs_h2d_v(dst, a, n, var, tout)
            if rc:
                break
            ts.append(tout[3]); lock_ts.append(tout[0]); copy_ts.append(tout[1])
        if ts:
            lib.hs_d2h(vp(baddr), dst, n)
    entry["rc"] = rc
    if ts:
        entry.update(med_ms=round(statistics.median(ts), 3), min_ms=round(min(ts), 3), first_ms=round(ts[0], 3),
                     lock_med=round(statistics.median(lock_ts), 3) if lock_ts else 0.0,
                     copy_med=round(statistics.median(copy_ts), 3) if copy_ts else 0.0,
                     gbps=round(n / statistics.median(ts) / 1e6, 2), ok=bool(np.array_equal(back, arr)))
    lib.hs_free(dst)
    if mm:
        mm.close(); fm.close(); os.unlink(fp)
    print(json.dumps(entry), flush=True)


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "--child":
        child(int(sys.argv[2]), int(sys.argv[3])); return
    info = dict(job=os.getenv("SLURM_JOB_ID"), node=os.getenv("SLURMD_NODENAME"), variants=VARIANTS, sizes={})
    info["build_rc"] = build()
    if info["build_rc"]:
        print(json.dumps(info)); return
    for mb in (1, 4, 29, 64):
        out = {}
        for vi in range(len(VARIANTS)):
            try:
                p = subprocess.run([sys.executable, "-I", "-B", __file__, "--child", str(mb), str(vi)],
                                   capture_output=True, text=True, timeout=120)
                line = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
                try:
                    out[VARIANTS[vi]] = json.loads(line)
                except Exception:
                    out[VARIANTS[vi]] = dict(rc=p.returncode, crashed=True, err=(p.stderr or "")[-300:])
            except subprocess.TimeoutExpired:
                out[VARIANTS[vi]] = dict(crashed=True, err="timeout")
        info["sizes"][str(mb)] = out
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
