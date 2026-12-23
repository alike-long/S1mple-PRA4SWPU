"""perf4 kernel candidate: patch_s1full -- per-layer channel grouping for the conv3x3 s1 kernel.

Why: perf3's s1x2 barely helped the 128x128 layers (ci=4/16/24 are the first, biggest layers), because
they still reload the 18x20 halo tile and hit two barriers per channel pair. When ci is small the whole
input tile fits in shared memory, so ALL channels are staged once and the main loop has no barrier or
tile reload at all.

How: same kernel template as perf3 (accumulation chain per output is unchanged -> bit-identical), with
three more instantiations and a host-side choice by ci:
    ci == 4  -> conv3x3_s1_relu_x4_kernel    (one iteration)
    ci == 16 -> conv3x3_s1_relu_x16_kernel   (one iteration, 32 KB shared)
    ci == 24 -> conv3x3_s1_relu_x12_kernel   (two iterations)
    other ci -> conv3x3_s1_relu_x2_kernel    (same as s1x2)
Shared memory: x16 = src 16*18*20 + wt 16*16*9 floats = 32.3 KB (under the 48 KB static limit).

    main.py        -> 4 kernel handles + dispatch by ci in the s1() helper
    build_kernel.py -> kernel text only (AOT rebuild)
Mutex with s1x2 / s1x4 (perf3), s1g (hperf), h8s1 (perf2). Compatible with dil2t, trim, slim.

Local RTX 4060, same-clock sandwich (orig -> s1x2+dil2t -> s1full -> orig, 400 images), kernel totals:
    orig 171.4 / 147.8 ms   s1x2+dil2t 139.6 ms   s1full 150.7 ms (without dil2t, so ~143 equivalent)
    -> NOT BETTER than s1x2: ci=16 h=128 15.9 ms (s1x2 14.9), ci=24 h=128 12.6 ms (s1x2 10.1).
    The big 128x128 layers are not bound by barrier / tile-reload count. NOT ADOPTED; kept as a record.
    mask_diff = 0 for s1full, s1full+dil2t, trim+slim+s1full+dil2t.
"""

import perf3_kernels as p3

WIDTHS = (4, 12, 16)
KERNELS = {w: p3.kernel(w) for w in WIDTHS}

K_S1_OLD = '    k_s1 = acc.func(b"conv3x3_s1_relu_kernel")\n'
K_S1_NEW = (
    '    k_s1 = acc.func(b"conv3x3_s1_relu_x2_kernel")\n'
    '    k_s1_x = {4: acc.func(b"conv3x3_s1_relu_x4_kernel"), '
    '12: acc.func(b"conv3x3_s1_relu_x12_kernel"), '
    '16: acc.func(b"conv3x3_s1_relu_x16_kernel")}\n'
)
LAUNCH_OLD = "\n                k_s1,\n"
LAUNCH_NEW = "\n                k_s1_x.get(ci, k_s1),\n"


def _once(s, a, b):
    n = s.count(a)
    if n != 1:
        raise ValueError("anchor count %d: %r" % (n, a[:80]))
    return s.replace(a, b)


def _insert(s, text):
    if text in s:
        return s
    s = _once(s, p3.ANCHOR, text + "\n" + p3.ANCHOR)
    return s


def patch_s1full(src):
    if "conv3x3_s1_relu_x16_kernel" in src:
        return src
    for w in WIDTHS + (2,):
        src = _insert(src, KERNELS.get(w) or p3.S1X2_KERNEL)
    compile(src, "perf4_patched", "exec")
    if "def run_buffers(" not in src:
        # build_kernel.py copy: kernel text only (AOT rebuild)
        return src
    src = _once(src, K_S1_OLD, K_S1_NEW)
    src = _once(src, LAUNCH_OLD, LAUNCH_NEW)
    compile(src, "perf4_patched", "exec")
    return src


S1FULL_KERNELS = [KERNELS[w] for w in WIDTHS] + [p3.S1X2_KERNEL]
