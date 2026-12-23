"""Measure `import main` cost (fresh process each time) and byte-compile cost.

Usage: python probe_import.py <submission_dir> [--n 7]
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--n", type=int, default=7)
    a = ap.parse_args()
    sub = str(Path(a.submission).resolve())
    ts = []
    for _ in range(a.n):
        code = ("import sys,time;sys.path.insert(0,%r);t=time.perf_counter_ns();import main;"
                "print((time.perf_counter_ns()-t)/1e6)") % sub
        r = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True)
        ts.append(float(r.stdout.strip().splitlines()[-1]))
    s = sorted(ts)
    print("import main ms: min=%.2f median=%.2f all=%s" % (s[0], s[len(s) // 2], [round(x, 1) for x in ts]))
    src = (Path(sub) / "main.py").read_bytes()
    t = time.perf_counter()
    compile(src, "main.py", "exec")
    print("compile main.py: %.2f ms  (%d bytes)" % ((time.perf_counter() - t) * 1000, len(src)))


if __name__ == "__main__":
    main()