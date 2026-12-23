"""A/B runner for the one kernel candidate still unmeasured on the DCU: perf3 s1x2
(two-channel s1 loop, fewer barriers) stacked on hsa_c8 + host_trim. Thin wrapper over
compare_multi.run; the 5 validation cases must show 0 differing pixels before timing counts."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_multi as cm
import host_trim as _ht
import perf3_kernels as p3


def _trim_s1x2(s):
    return _ht.patch_trim(cm.patch_hsa_c8(p3.patch_s1x2(s)))


cm.CANDIDATES = [("hsa_c8_trim", cm.patch_hsa_c8_trim), ("hsa_c8_trim_s1x2", _trim_s1x2)]

if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("q17ab_s1x2.py R15A.zip official/data.npy new-report.json")
    cm.run(*sys.argv[1:])
