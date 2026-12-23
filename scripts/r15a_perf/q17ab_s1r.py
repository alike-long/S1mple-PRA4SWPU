"""A/B runner for the one kernel candidate still unmeasured on the DCU: perf6 s1r
(4x4 pixel block per thread) stacked on hsa_c8 + host_trim. Thin wrapper over
compare_multi.run; the 5 validation cases must show 0 differing pixels before timing counts."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_multi as cm
import host_trim as _ht
import perf6_kernels as p6


def _trim_s1x2(s):
    return p6.patch_s1r(_ht.patch_trim(cm.patch_hsa_c8(s)))


cm.CANDIDATES = [("hsa_c8_trim", cm.patch_hsa_c8_trim), ("hsa_c8_trim_s1r", _trim_s1x2)]

if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("q17ab_s1r.py R15A.zip official/data.npy new-report.json")
    cm.run(*sys.argv[1:])
