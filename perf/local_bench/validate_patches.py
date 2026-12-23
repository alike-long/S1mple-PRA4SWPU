"""End-to-end local (CUDA) validation of host/kernel patches before they go to the BW queue.

For each requested set, this script:
  1. copies the frozen R15A submission dir to a temp dir,
  2. applies the named src->src patch functions to main.py (and inserts new kernel texts
     into build_kernel.py when kernel patches are used),
  3. compiles a local CUDA device.bin with NVRTC (build_cuda.py),
  4. runs main() on the given input several times in fresh processes, and
  5. checks the output mask is BIT-IDENTICAL to a reference mask (diff must be 0).

Patch names (applied in this fixed order):
    s1g, s2g, mhsa40, lin8      -> speed/hperf kernel patches (hperf_patches.py)
    trim                        -> host_trim.py (drop pathlib / ast)
    slim                        -> slim_entry.py (drop 30KB kernel literal + skip acc.free)

Usage:
    python validate_patches.py <orig_submission_dir> <input400.npy> <ref_mask.npy> \
        --sets hperf_all4 trim slim trim+slim s1g ...
    (--sets all runs the default list)
"""
import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "patches"))
import hperf_patches as hp  # noqa: E402
import host_trim  # noqa: E402
import slim_entry  # noqa: E402
import perf2_kernels as p2  # noqa: E402
import perf3_kernels as p3  # noqa: E402
import perf4_kernels as p4  # noqa: E402
import perf5_kernels as p5  # noqa: E402

KERNEL_PATCH = {
    "s1g": hp.patch_s1g,
    "s2g": hp.patch_s2g,
    "mhsa40": hp.patch_mhsa40,
    "lin8": hp.patch_lin8,
    "h8s1": p2.patch_h8s1,
    "dil2t": p2.patch_dil2t,
    "perf2": p2.patch_perf2,
    "s1x2": p3.patch_s1x2,
    "s1x4": p3.patch_s1x4,
    "s1full": p4.patch_s1full,
    "s2w": p5.patch_s2w,
}
KERNEL_TEXT = {
    "s1g": [hp.S1G_KERNEL],
    "s2g": [hp.S2G_KERNEL],
    "mhsa40": [hp.MHSA40_KERNEL],
    "lin8": [hp.LIN8_KERNEL],
    "h8s1": [p2.S1H8_KERNEL],
    "dil2t": [p2.DIL2T_KERNEL],
    "perf2": [p2.S1H8_KERNEL, p2.DIL2T_KERNEL],
    "s1x2": [p3.S1X2_KERNEL],
    "s1x4": [p3.S1X4_KERNEL],
    "s1full": p4.S1FULL_KERNELS,
    "s2w": [p5.S2W_KERNEL],
}
ORDER = ["s1g", "s2g", "mhsa40", "lin8", "h8s1", "dil2t", "perf2", "s1x2", "s1x4", "s1full", "s2w", "trim", "slim"]
DEFAULT_SETS = ["s1g", "s2g", "mhsa40", "lin8", "hperf_all4", "h8s1", "dil2t", "perf2",
                "trim", "slim", "trim+slim", "trim+slim+hperf_all4", "trim+slim+perf2"]


def expand(name):
    out = []
    for tok in name.split("+"):
        if tok == "hperf_all4":
            out += ["s1g", "s2g", "mhsa40", "lin8"]
        elif tok:
            out.append(tok)
    return out


def build_set(orig_sub: Path, tmp: Path, patch_names):
    sub = tmp / "submission"
    shutil.copytree(orig_sub, sub)
    if (sub / "device.bin").exists():
        (sub / "device.bin").unlink()
    mp = sub / "main.py"
    bp = sub / "build_kernel.py"
    s = mp.read_text(encoding="utf8")
    b = bp.read_text(encoding="utf8")
    orig_b = b
    for pn in ORDER:
        if pn not in patch_names:
            continue
        if pn in KERNEL_PATCH:
            # same dual-file contract as compare_multi.build_arm: patcher must accept both
            # main.py (dispatch edits) and build_kernel.py (kernel text for the AOT rebuild)
            f = KERNEL_PATCH[pn]
            t = f(s); assert t != s, pn; s = t
            b = f(b)
            assert b != orig_b, pn
        elif pn == "trim":
            t = host_trim.patch_trim(s); assert t != s, pn; s = t
        elif pn == "slim":
            t = slim_entry.patch_slim(s); assert t != s, pn; s = t
    mp.write_text(s, encoding="utf8")
    bp.write_text(b, encoding="utf8")
    r = subprocess.run([sys.executable, "-B", str(HERE / "build_cuda.py"), str(sub)],
                       capture_output=True, text=True, timeout=300)
    if r.returncode != 0 or "built" not in r.stdout:
        raise RuntimeError("build failed: %s %s" % (r.stdout[-400:], r.stderr[-1200:]))
    return tmp


def run_main(tmp: Path, inp: str, outp: str):
    if os.path.exists(outp):
        os.remove(outp)
    code = ("import sys,time;sys.path.insert(0,'submission');from main import main;t=time.perf_counter();"
            "main(sys.argv[1],sys.argv[2],'cuda:0');print(round((time.perf_counter()-t)*1000,1),flush=True)")
    p = subprocess.run([sys.executable, "-I", "-B", "-c", code, inp, outp], cwd=str(tmp),
                       capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-1500:])
    return float(p.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("submission")
    ap.add_argument("input")
    ap.add_argument("ref_mask")
    ap.add_argument("--sets", nargs="+", default=DEFAULT_SETS)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    import numpy as np
    ref = np.load(a.ref_mask).astype("u1")
    orig_sub = Path(a.submission).resolve()
    for name in a.sets:
        pn = expand(name)
        bad = [p for p in pn if p not in ORDER]
        if bad:
            raise SystemExit("unknown patch names %s in %s" % (bad, name))
        with tempfile.TemporaryDirectory(prefix="r15val-") as td:
            tmp = build_set(orig_sub, Path(td), set(pn))
            outp = str(Path(td) / "out.npy")
            ts = []
            for _ in range(a.repeats):
                ts.append(run_main(tmp, str(Path(a.input).resolve()), outp))
            m = np.load(outp).astype("u1")
            diff = int(np.count_nonzero(m != ref)) if m.shape == ref.shape else "SHAPE %s" % (m.shape,)
            print("%-22s main_ms %s median %.1f | mask_diff %s | sum %d range [%d,%d]"
                  % (name, [round(x, 1) for x in ts], sorted(ts)[len(ts) // 2], diff,
                     int(m.sum()), int(m.min()), int(m.max())), flush=True)
            if diff != 0:
                print("  !! MASK MISMATCH for", name)


if __name__ == "__main__":
    main()