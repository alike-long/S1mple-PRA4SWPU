"""BW A/B runner for the host+kernel candidates produced by the local RTX 4060 validation bench.

Thin wrapper around speed/next/compare_multi.py: every candidate is a source->source patcher
applied by compare_multi.build_arm to BOTH main.py and build_kernel.py, then device.bin is
rebuilt on the BW node with `build_kernel.py hip`. All patchers here are dual-mode:
  - main.py        : dispatch/host edits (+ kernel text)
  - build_kernel.py: kernel text only (slim/trim leave it untouched)

Usage:
    python -I -B run_agent_candidates.py R15A.zip /path/to/data.npy new-report.json
(on BW node, with compare_multi.py reachable via ../next or same dir; R15A_ZIP not needed here)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_ALT = os.path.normpath(os.path.join(HERE, "..", "next"))
if not os.path.exists(os.path.join(HERE, "compare_multi.py")) and os.path.isdir(_ALT):
    sys.path.insert(0, _ALT)

try:
    import compare_multi as cm  # noqa: E402
except ImportError:  # offline dry-run / local compose checks don't need the BW harness
    cm = None
import host_trim  # noqa: E402
import perf2_kernels as p2  # noqa: E402
import perf3_kernels as p3  # noqa: E402
import slim_entry  # noqa: E402
try:  # hperf_patches (sibling session) may live in speed/hperf/ or alongside this file
    import hperf_patches as hp  # noqa: E402
except ImportError:  # pragma: no cover
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "speed", "hperf")))
    import hperf_patches as hp  # noqa: E402


def _trim_slim(s):
    return slim_entry.patch_slim(host_trim.patch_trim(s))


def _hperf_all4(s):
    for f in (hp.patch_s1g, hp.patch_s2g, hp.patch_mhsa40, hp.patch_lin8):
        s = f(s)
    return s


def _trim_slim_hperf4(s):
    # kernel text must be inserted BEFORE slim drops the Q11_KERNEL_SRC literal from main.py
    return _trim_slim(_hperf_all4(s))


def _trim_slim_perf2(s):
    return _trim_slim(p2.patch_perf2(s))


def _s1x2_dil2t(s):
    # best local kernel combo: two-channel s1 loop + tiled dil2 (mutex with s1g/h8s1)
    return p2.patch_dil2t(p3.patch_s1x2(s))


def _trim_slim_s1x2_dil2t(s):
    return _trim_slim(_s1x2_dil2t(s))


# BW-measured on 2026-12-24 (DCU same-card A/B, see perf/budget.md):
#   trim +36 ms (kept by the BW session), slim adds nothing on top of trim,
#   s1g / s2g / mhsa40 / lin8 all slower. Those arms are removed so a job only
#   spends time on kernel changes that are still unmeasured on the DCU.
CANDIDATES = [
    ("s1x2", p3.patch_s1x2),                  # perf3: fewer barriers in every s1 layer
    ("dil2t", p2.patch_dil2t),                 # perf2: LDS-tiled dilated conv
    ("s1x2+dil2t", _s1x2_dil2t),               # both (no shared dispatch point)
]

if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("run_agent_candidates.py R15A.zip official/data.npy new-report.json")
    if cm is None:
        raise SystemExit("compare_multi.py not found (run on the BW node next to speed/next)")
    cm.CANDIDATES = list(CANDIDATES)
    cm.run(*sys.argv[1:])