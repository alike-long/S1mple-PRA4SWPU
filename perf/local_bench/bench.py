"""Local CUDA bench helper for R15A submission variants (NOT the official BW timer).

Subcommands:
  make-input <data.npy> <out.npy> [--seed S --count N]
      Build a 400-image input using the official timing order:
      np.random.default_rng(20261222).permutation(arange(1200,1600))[:count]
  slice-labels <label.npy> <out.npy> [--seed S --count N]
      Save labels in the same order as make-input.
  time <submission_dir> <input.npy> <out_mask.npy> [--repeats 3]
      Run main(input, out, 'cuda:0') in fresh child processes, print wall/main ms and Dice.
  dice <mask.npy> <label.npy>
      Print Dice / TP / FP / FN.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

OFFICIAL_SEED = 20261222
OFFICIAL_START = 1200
OFFICIAL_COUNT = 400

CHILD = r"""
import sys, time
sys.path.insert(0, 'submission')
t0 = time.perf_counter()
from main import main
t1 = time.perf_counter()
main(sys.argv[1], sys.argv[2], 'cuda:0')
t2 = time.perf_counter()
print('PHASE', round((t1 - t0) * 1000, 1), round((t2 - t1) * 1000, 1), flush=True)
"""


def _idx(seed, count):
    import numpy as np
    if seed is None:
        return np.arange(OFFICIAL_START, OFFICIAL_START + count)
    return np.asarray(np.random.default_rng(seed).permutation(np.arange(OFFICIAL_START, OFFICIAL_START + 400)).tolist()[:count], dtype=np.int64)


def cmd_make_input(a):
    import numpy as np
    x = np.load(a.data, mmap_mode="r")
    arr = np.ascontiguousarray(x[_idx(a.seed, a.count)], dtype="<f4")
    np.save(a.out, arr, allow_pickle=False)
    print("wrote", a.out, arr.shape)


def cmd_slice_labels(a):
    import numpy as np
    lab = np.load(a.label, mmap_mode="r")
    arr = np.ascontiguousarray(lab[_idx(a.seed, a.count)])
    np.save(a.out, arr, allow_pickle=False)
    print("wrote", a.out, arr.shape)


def cmd_time(a):
    subdir = str(Path(a.submission).resolve())
    inp = str(Path(a.input).resolve())
    outp = str(Path(a.out).resolve())
    for i in range(a.repeats):
        op = outp + ("" if a.repeats == 1 else ".run%d" % i)
        if os.path.exists(op):
            os.remove(op)
        t0 = time.perf_counter()
        p = subprocess.run([sys.executable, "-I", "-B", "-c", CHILD, inp, op], cwd=subdir,
                           capture_output=True, text=True, timeout=300)
        dt = (time.perf_counter() - t0) * 1000
        if p.returncode != 0:
            print("FAIL rc=%s\n%s" % (p.returncode, p.stderr[-1500:]))
            raise SystemExit(1)
        phase = [l for l in p.stdout.splitlines() if l.startswith("PHASE")]
        print("run%d: wall_ms=%.1f %s%s" % (i, dt, phase[0] if phase else "", " out=" + op if a.repeats > 1 else ""))
        if a.repeats > 1:
            os.replace(op, outp)


def cmd_dice(a):
    import numpy as np
    y = np.load(a.mask).astype("u1").ravel()
    gt = np.load(a.label).ravel()
    if y.size != gt.size:
        raise SystemExit("size mismatch %d vs %d" % (y.size, gt.size))
    tp = int(np.count_nonzero((y == 1) & (gt == 1)))
    fp = int(np.count_nonzero((y == 1) & (gt == 0)))
    fn = int(np.count_nonzero((y == 0) & (gt == 1)))
    print("Dice=%.6f TP=%d FP=%d FN=%d" % (2 * tp / max(1, 2 * tp + fp + fn), tp, fp, fn))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("make-input"); p.add_argument("data"); p.add_argument("out")
    p.add_argument("--seed", type=int, default=OFFICIAL_SEED); p.add_argument("--count", type=int, default=OFFICIAL_COUNT)
    p.set_defaults(fn=cmd_make_input)
    p = sp.add_parser("slice-labels"); p.add_argument("label"); p.add_argument("out")
    p.add_argument("--seed", type=int, default=OFFICIAL_SEED); p.add_argument("--count", type=int, default=OFFICIAL_COUNT)
    p.set_defaults(fn=cmd_slice_labels)
    p = sp.add_parser("time"); p.add_argument("submission"); p.add_argument("input"); p.add_argument("out")
    p.add_argument("--repeats", type=int, default=1)
    p.set_defaults(fn=cmd_time)
    p = sp.add_parser("dice"); p.add_argument("mask"); p.add_argument("label")
    p.set_defaults(fn=cmd_dice)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()