"""Single-BW A/B runner for R15A low-risk candidates. Diagnostic only; never modifies R15A.zip.

Candidates are source patches applied to the frozen R15A package in private temp dirs.
Validation: exact masks vs original on 5 cases (320 val / 400 / 399 / 401 / unaligned 17).
Timing: 8 balanced new-process AB/BA pairs per candidate, same job, same node.
"""
import hashlib, json, os, random, statistics, subprocess, sys, tempfile, time, zipfile, io
from pathlib import Path

SHA = "05cf78064c448c427de66c318100ba714992849e9046288b2466f9262b3f9f2d"
DATA = "acc169d7bbea351262eeb3d5d804a1b65aac2072d6425e72fb7318450a3b8233"
NAMES = {"requirements.txt", "submission/BUILD.md", "submission/main.py", "submission/build_kernel.py",
         "submission/weights/model.pt", "submission/device.bin"}
CHILD = """import sys,time
sys.path.insert(0,'submission')
from main import main
main(sys.argv[1],sys.argv[2],'cuda:0')
print('RETURN',int('torch' in sys.modules),flush=True)
"""
FAST8 = '((acc.backend == "hip" or acc.backend == "hsa") and dims == (4,16,32,64,96,160) and not dual_view and mode == 1 and previous == 0 and h_orig == 128 and w_orig == 128)'
HSA_CPP = Path(__file__).with_name("hsa_engine.cpp").read_text(encoding="utf8")

FASTHSA = r'''
class FastHSA:
    """Direct libhsa-runtime64 engine (no libamdhip64 load)."""

    def __init__(self, device_str: str):
        self.backend = "hsa"
        self._dir = os.path.dirname(os.path.abspath(__file__))
        e = ctypes.CDLL(os.path.join(self._dir, "libhsa_engine.so"))
        self._eng = e
        e.hs_init.restype = ctypes.c_int
        e.hs_load.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong]
        e.hs_load.restype = ctypes.c_int
        e.hs_symbol_names.argtypes = [ctypes.c_char_p, ctypes.c_int]
        e.hs_symbol_names.restype = ctypes.c_int
        e.hs_get_kernel.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
        e.hs_get_kernel.restype = ctypes.c_int
        e.hs_malloc.argtypes = [ctypes.c_ulonglong, ctypes.POINTER(ctypes.c_uint64)]
        e.hs_malloc.restype = ctypes.c_int
        e.hs_free.argtypes = [ctypes.c_ulonglong]
        e.hs_h2d.argtypes = [ctypes.c_ulonglong, ctypes.c_void_p, ctypes.c_ulonglong]
        e.hs_h2d.restype = ctypes.c_int
        e.hs_d2h.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_ulonglong]
        e.hs_d2h.restype = ctypes.c_int
        e.hs_sync.restype = ctypes.c_int
        e.hs_launch.argtypes = [ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32]
        e.hs_launch.restype = ctypes.c_int
        rc = e.hs_init()
        if rc != 0:
            raise RuntimeError("hs_init failed %d" % rc)
        try:
            e.hs_init_timings.restype = ctypes.POINTER(ctypes.c_double)
            _t = e.hs_init_timings()
            self.init_timings_us = [_t[i] for i in range(6)]
        except Exception:
            self.init_timings_us = None
        with open(os.path.join(self._dir, "device.bin"), "rb") as _fh:
            code = _fh.read()
        buf = ctypes.create_string_buffer(code, len(code))
        rc = e.hs_load(ctypes.cast(buf, ctypes.c_void_p), len(code))
        if rc != 0:
            raise RuntimeError("hs_load failed %d" % rc)
        self._meta = {}
        self._kbuf = (ctypes.c_ubyte * 512)()
        self._kaddr = ctypes.addressof(self._kbuf)

    def _symnames(self):
        out = ctypes.create_string_buffer(8192)
        self._eng.hs_symbol_names(out, 8192)
        return out.value.decode("utf8", "replace")

    def func(self, name: bytes):
        kobj = ctypes.c_uint64(); ksz = ctypes.c_uint32(); gsz = ctypes.c_uint32(); psz = ctypes.c_uint32()
        rc = self._eng.hs_get_kernel(name, ctypes.byref(kobj), ctypes.byref(ksz), ctypes.byref(gsz), ctypes.byref(psz))
        if rc != 0:
            raise RuntimeError("hs_get_kernel failed %d %r syms=%r" % (rc, name, self._symnames()[:600]))
        self._meta[kobj.value] = (ksz.value, gsz.value, psz.value)
        return ctypes.c_void_p(kobj.value)

    def malloc(self, nbytes: int) -> int:
        ptr = ctypes.c_uint64()
        rc = self._eng.hs_malloc(max(16, nbytes), ctypes.byref(ptr))
        if rc != 0:
            raise RuntimeError("hs_malloc failed %d" % rc)
        return ptr.value

    def free(self, ptr: int):
        if ptr:
            self._eng.hs_free(ptr)

    def h2d(self, dst: int, arr):
        addr = ctypes.addressof(ctypes.c_char.from_buffer(arr))
        rc = self._eng.hs_h2d(dst, ctypes.c_void_p(addr), arr.nbytes)
        if rc != 0:
            raise RuntimeError("hs_h2d failed %d" % rc)

    def d2h(self, arr, src: int):
        addr = ctypes.addressof(ctypes.c_char.from_buffer(arr))
        rc = self._eng.hs_d2h(ctypes.c_void_p(addr), src, arr.nbytes)
        if rc != 0:
            raise RuntimeError("hs_d2h failed %d" % rc)

    def zero_i32(self, dst: int):
        self.h2d(dst, memoryview(bytearray(4)))

    def sync(self):
        rc = self._eng.hs_sync()
        if rc != 0:
            raise RuntimeError("hs_sync failed %d" % rc)

    def launch(self, fn, grid, block, args):
        kobj = fn.value if hasattr(fn, "value") else int(fn)
        ksz, gsz, psz = self._meta[kobj]
        off = 0
        base = self._kaddr
        for a in args:
            if isinstance(a, ctypes.c_uint64):
                off = (off + 7) & ~7
                ctypes.memmove(base + off, ctypes.byref(a), 8)
                off += 8
            elif isinstance(a, (ctypes.c_int, ctypes.c_float)):
                off = (off + 3) & ~3
                ctypes.memmove(base + off, ctypes.byref(a), 4)
                off += 4
            else:
                raise RuntimeError("unsupported arg type " + str(type(a)))
        gx, gy, gz = grid
        bx, by, bz = block
        rc = self._eng.hs_launch(kobj, gx, gy, gz, bx, by, bz, gsz, psz, ctypes.c_void_p(base), off)
        if rc != 0:
            raise RuntimeError("hs_launch failed %d" % rc)


'''

K8 = r"""
// 8x8 specializations: all 256 threads active, 4 OC per wavefront-thread, exact FP order preserved.
__global__ void conv3x3_s1_8x8_relu_kernel(const float* __restrict__ input,
                                           const float* __restrict__ weight,
                                           const float* __restrict__ bias,
                                           float* __restrict__ output,
                                           int ci, int co) {
    __shared__ float src[10][10];
    __shared__ float wt[16][9];
    const int tx = threadIdx.x, ty = threadIdx.y, group = threadIdx.z;
    const int tid = group * 64 + ty * 8 + tx;
    const int ocbase = blockIdx.y * 16;
    const int oc = ocbase + group * 4;
    const int b = blockIdx.z;
    float acc[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] = (oc + k < co) ? bias[oc + k] : 0.0f;
    for (int ic = 0; ic < ci; ++ic) {
        const float* plane = input + ((long long)b * ci + ic) * 64;
        for (int i = tid; i < 100; i += 256) {
            int r = i / 10, c = i - r * 10;
            int y = r - 1, x = c - 1;
            src[r][c] = ((unsigned)y < 8u && (unsigned)x < 8u) ? plane[y * 8 + x] : 0.0f;
        }
        if (tid < 144) {
            int ch_off = tid / 9, rem = tid - ch_off * 9;
            int ch = ocbase + ch_off;
            wt[ch_off][rem] = (ch < co) ? weight[((long long)ch * ci + ic) * 9 + rem] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float* wk = wt[group * 4 + k];
            acc[k] += src[ty][tx] * wk[0] + src[ty][tx + 1] * wk[1] + src[ty][tx + 2] * wk[2]
                    + src[ty + 1][tx] * wk[3] + src[ty + 1][tx + 1] * wk[4] + src[ty + 1][tx + 2] * wk[5]
                    + src[ty + 2][tx] * wk[6] + src[ty + 2][tx + 1] * wk[7] + src[ty + 2][tx + 2] * wk[8];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (oc + k < co)
            output[((long long)b * co + oc + k) * 64 + ty * 8 + tx] = fmaxf(acc[k], 0.0f);
    }
}

__global__ void conv3x3_dil2_8x8_relu_kernel(const float* __restrict__ input,
                                             const float* __restrict__ weight,
                                             const float* __restrict__ bias,
                                             float* __restrict__ output,
                                             int ci, int co) {
    __shared__ float src[12][12];
    __shared__ float wt[16][9];
    const int tx = threadIdx.x, ty = threadIdx.y, group = threadIdx.z;
    const int tid = group * 64 + ty * 8 + tx;
    const int ocbase = blockIdx.y * 16;
    const int oc = ocbase + group * 4;
    const int b = blockIdx.z;
    float acc[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] = (oc + k < co) ? bias[oc + k] : 0.0f;
    for (int ic = 0; ic < ci; ++ic) {
        const float* plane = input + ((long long)b * ci + ic) * 64;
        for (int i = tid; i < 144; i += 256) {
            int r = i / 12, c = i - r * 12;
            int y = r - 2, x = c - 2;
            src[r][c] = ((unsigned)y < 8u && (unsigned)x < 8u) ? plane[y * 8 + x] : 0.0f;
        }
        if (tid < 144) {
            int ch_off = tid / 9, rem = tid - ch_off * 9;
            int ch = ocbase + ch_off;
            wt[ch_off][rem] = (ch < co) ? weight[((long long)ch * ci + ic) * 9 + rem] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float* wk = wt[group * 4 + k];
            acc[k] += src[ty][tx] * wk[0];
            acc[k] += src[ty][tx + 2] * wk[1];
            acc[k] += src[ty][tx + 4] * wk[2];
            acc[k] += src[ty + 2][tx] * wk[3];
            acc[k] += src[ty + 2][tx + 2] * wk[4];
            acc[k] += src[ty + 2][tx + 4] * wk[5];
            acc[k] += src[ty + 4][tx] * wk[6];
            acc[k] += src[ty + 4][tx + 2] * wk[7];
            acc[k] += src[ty + 4][tx + 4] * wk[8];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (oc + k < co)
            output[((long long)b * co + oc + k) * 64 + ty * 8 + tx] = acc[k] > 0.0f ? acc[k] : 0.0f;
    }
}

__global__ void conv3x3_s2_8x8_relu_kernel(const float* __restrict__ input,
                                           const float* __restrict__ weight,
                                           const float* __restrict__ bias,
                                           float* __restrict__ output,
                                           int ci, int co) {
    __shared__ float src[18][18];
    __shared__ float wt[16][9];
    const int tx = threadIdx.x, ty = threadIdx.y, group = threadIdx.z;
    const int tid = group * 64 + ty * 8 + tx;
    const int ocbase = blockIdx.y * 16;
    const int oc = ocbase + group * 4;
    const int b = blockIdx.z;
    float acc[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] = (oc + k < co) ? bias[oc + k] : 0.0f;
    for (int ic = 0; ic < ci; ++ic) {
        const float* plane = input + ((long long)b * ci + ic) * 256;
        for (int i = tid; i < 324; i += 256) {
            int r = i / 18, c = i - r * 18;
            src[r][c] = ((unsigned)(r - 1) < 16u && (unsigned)(c - 1) < 16u) ? plane[(r - 1) * 16 + (c - 1)] : 0.0f;
        }
        if (tid < 144) {
            int ch_off = tid / 9, rem = tid - ch_off * 9;
            int ch = ocbase + ch_off;
            wt[ch_off][rem] = (ch < co) ? weight[((long long)ch * ci + ic) * 9 + rem] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float* wk = wt[group * 4 + k];
            int sy = 2 * ty, sx = 2 * tx;
            acc[k] += src[sy][sx] * wk[0] + src[sy][sx + 1] * wk[1] + src[sy][sx + 2] * wk[2]
                    + src[sy + 1][sx] * wk[3] + src[sy + 1][sx + 1] * wk[4] + src[sy + 1][sx + 2] * wk[5]
                    + src[sy + 2][sx] * wk[6] + src[sy + 2][sx + 1] * wk[7] + src[sy + 2][sx + 2] * wk[8];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (oc + k < co)
            output[((long long)b * co + oc + k) * 64 + ty * 8 + tx] = fmaxf(acc[k], 0.0f);
    }
}
"""

def digest(data):
    return hashlib.sha256(data).hexdigest()

def read_arch(p):
    raw = Path(p).read_bytes()
    if digest(raw) != SHA:
        raise ValueError("wrong frozen R15A.zip")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if sorted(z.namelist()) != sorted(NAMES):
            raise ValueError("unexpected members")
        return {n: z.read(n) for n in NAMES}

def once(s, a, b):
    if s.count(a) != 1:
        raise ValueError("source anchor mismatch: " + a[:80])
    return s.replace(a, b)

def patch_c8(src):
    s = once(src, "// Global 8x8 Multi-Head", K8 + "\n// Global 8x8 Multi-Head")
    if "def run_buffers" not in s:
        compile(s, "patched", "exec")
        return s
    s = once(s, '    k_head = acc.func(b"head1x1_logit_mask_kernel")',
             '    k_head = acc.func(b"head1x1_logit_mask_kernel")\n'
             '    k_s1_8 = acc.func(b"conv3x3_s1_8x8_relu_kernel")\n'
             '    k_dil2_8 = acc.func(b"conv3x3_dil2_8x8_relu_kernel")\n'
             '    k_s2_8 = acc.func(b"conv3x3_s2_8x8_relu_kernel")')
    s = once(s, '    k_head = acc.func(b"head1x1_logit_mask_kernel")\n',
             '    k_head = acc.func(b"head1x1_logit_mask_kernel")\n    fast8 = ' + FAST8 + '\n')
    s = once(s, '        def s1(x_ptr, name, nv, ci, h, w, co, out_ptr, skip=0, up=None):\n            tx, ty = (w + 15) // 16, (h + 15) // 16\n',
             '        def s1(x_ptr, name, nv, ci, h, w, co, out_ptr, skip=0, up=None):\n'
             '            if fast8 and h == 8 and w == 8 and ci == 160 and co == 160:\n'
             '                acc.launch(k_s1_8, (1, 10, nv), (8, 8, 4), [\n'
             '                    ctypes.c_uint64(x_ptr), ctypes.c_uint64(w_ptrs[name + ".w"]),\n'
             '                    ctypes.c_uint64(w_ptrs[name + ".b"]), ctypes.c_uint64(out_ptr),\n'
             '                    ctypes.c_int(ci), ctypes.c_int(co)])\n'
             '                return\n'
             '            tx, ty = (w + 15) // 16, (h + 15) // 16\n')
    s = once(s, '        def s2(x_ptr, name, nv, ci, ih, iw, co, oh, ow, out_ptr):\n            tx, ty = (ow + 15) // 16, (oh + 15) // 16\n',
             '        def s2(x_ptr, name, nv, ci, ih, iw, co, oh, ow, out_ptr):\n'
             '            if fast8 and ih == 16 and iw == 16 and oh == 8 and ow == 8 and ci == 96 and co == 160:\n'
             '                acc.launch(k_s2_8, (1, 10, nv), (8, 8, 4), [\n'
             '                    ctypes.c_uint64(x_ptr), ctypes.c_uint64(w_ptrs[name + ".w"]),\n'
             '                    ctypes.c_uint64(w_ptrs[name + ".b"]), ctypes.c_uint64(out_ptr),\n'
             '                    ctypes.c_int(ci), ctypes.c_int(co)])\n'
             '                return\n'
             '            tx, ty = (ow + 15) // 16, (oh + 15) // 16\n')
    old_dil = '''            acc.launch(
                k_dil2,
                ((tot_b + 255) // 256, 1, 1),
                (256, 1, 1),
                [
                    ctypes.c_uint64(d_tmp1),
                    ctypes.c_uint64(w_ptrs["br_dil.w"]),
                    ctypes.c_uint64(w_ptrs["br_dil.b"]),
                    ctypes.c_uint64(d_tmp2),
                    ctypes.c_int(nv),
                    ctypes.c_int(c5),
                    ctypes.c_int(bh),
                    ctypes.c_int(bw),
                    ctypes.c_int(c5),
                ],
            )'''
    new_dil = '''            if fast8 and bh == 8 and bw == 8 and c5 == 160:
                acc.launch(k_dil2_8, (1, 10, nv), (8, 8, 4), [
                    ctypes.c_uint64(d_tmp1), ctypes.c_uint64(w_ptrs["br_dil.w"]),
                    ctypes.c_uint64(w_ptrs["br_dil.b"]), ctypes.c_uint64(d_tmp2),
                    ctypes.c_int(c5), ctypes.c_int(c5)])
            else:
                acc.launch(
                    k_dil2,
                    ((tot_b + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        ctypes.c_uint64(d_tmp1),
                        ctypes.c_uint64(w_ptrs["br_dil.w"]),
                        ctypes.c_uint64(w_ptrs["br_dil.b"]),
                        ctypes.c_uint64(d_tmp2),
                        ctypes.c_int(nv),
                        ctypes.c_int(c5),
                        ctypes.c_int(bh),
                        ctypes.c_int(bw),
                        ctypes.c_int(c5),
                    ],
                )'''
    s = once(s, old_dil, new_dil)
    compile(s, "patched", "exec")
    return s

def patch_b32(src):
    if "BATCH_SIZE = 80" not in src:
        compile(src, "patched", "exec")
        return src
    s = once(src, "BATCH_SIZE = 80", "BATCH_SIZE = 32")
    compile(s, "patched", "exec")
    return s

def patch_hsa(src):
    if "def main(input_path" not in src:
        compile(src, "patched", "exec")
        return src
    s = once(src, "\ndef run_buffers(", FASTHSA + "\ndef run_buffers(")
    s = once(s, "        gpu = DirectAccelerator(str(device))", "        gpu = FastHSA(str(device))")
    compile(s, "patched", "exec")
    return s

def patch_hsa_c8(src):
    return patch_c8(patch_hsa(src))

def patch_drop_kernel_literal(src):
    if "def run_buffers(" not in src or "Q11_KERNEL_SRC" not in src:
        return src
    anchor = 'Q11_KERNEL_SRC = r"""'
    i = src.index(anchor)
    close = src.index('\n"""\n', i) + len('\n"""\n')
    head, rest = src[:i], src[close:]
    line = 'KERNEL_SRC = Q11_KERNEL_SRC\n'
    k = rest.index(line)
    rest = rest[:k] + 'KERNEL_SRC = ""\n' + rest[k + len(line):]
    out = head + rest
    compile(out, "slim_main", "exec")
    return out

def patch_nofree(src):
    old = "    finally:\n        acc.free(slab)\n"
    new = "    finally:\n        pass\n"
    if old not in src:
        return src
    return once(src, old, new)

def patch_hsa_c8_slim(src):
    return patch_drop_kernel_literal(patch_hsa_c8(src))

def patch_hsa_c8_nofree(src):
    return patch_nofree(patch_hsa_c8(src))

def patch_hsa_c8_slim_nofree(src):
    return patch_nofree(patch_drop_kernel_literal(patch_hsa_c8(src)))

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
import host_trim as _ht

def patch_hsa_c8_trim(src):
    return _ht.patch_trim(patch_hsa_c8(src))

def patch_hsa_c8_trim_slim(src):
    return patch_drop_kernel_literal(_ht.patch_trim(patch_hsa_c8(src)))

CANDIDATES = [("hsa_c8", patch_hsa_c8), ("hsa_c8_trim", patch_hsa_c8_trim)]

def run(archive, data, report):
    import numpy as np
    report = Path(report); report.parent.mkdir(parents=False, exist_ok=True)
    if report.exists():
        raise FileExistsError(report)
    raw = read_arch(archive)
    info = dict(status="INCOMPLETE", purpose="R15A low-risk candidate A/B; not an official E00 speedup score",
                slurm_job=os.getenv("SLURM_JOB_ID"), node=os.getenv("SLURMD_NODENAME"),
                python=sys.version, numpy=np.__version__, r15a_sha256=SHA, data_sha256=DATA,
                source_sha={n: digest(Path(__file__).read_bytes()) for n in ("compare_multi.py", "run_bw.slurm")},
                candidates={}, runs=[])
    def put():
        tmp = report.with_suffix(".partial")
        tmp.write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
        tmp.replace(report)
    put()
    try:
        if digest(Path(data).read_bytes()) != DATA:
            raise ValueError("wrong official data.npy")
        x = np.load(data, mmap_mode="r", allow_pickle=False)
        if x.ndim != 3 or x.shape[0] < 1600 or x.shape[1:] != (128, 128):
            raise ValueError("unexpected public shape")
        idx = np.random.default_rng(20261222).permutation(np.arange(1200, 1600)).tolist()
        info["indices400"] = idx
        with tempfile.TemporaryDirectory(prefix="r15-ab-") as tmp:
            work = Path(tmp)
            def build_arm(name, patcher):
                needs_hsa = patcher is not None
                root = work / name
                for member, payload in sorted(raw.items()):
                    dst = root / member; dst.parent.mkdir(parents=True, exist_ok=True)
                    if member == "submission/device.bin":
                        continue
                    if member in ("submission/main.py", "submission/build_kernel.py") and patcher is not None:
                        payload = patcher(payload.decode("utf8")).encode("utf8")
                    dst.write_bytes(payload)
                if needs_hsa:
                    (root / "submission/hsa_engine.cpp").write_text(HSA_CPP, encoding="utf8")
                subprocess.run([sys.executable, "-I", "-B", "build_kernel.py", "hip"],
                               cwd=root / "submission", check=True, timeout=110,
                               capture_output=True, text=True)
                if needs_hsa:
                    dtk = os.environ.get("DTKROOT", "/public/software/compiler/dtk-25.04.2")
                    cmd = ["g++", "-O2", "-shared", "-fPIC", "-std=c++17",
                           "-I", dtk + "/.hyhal/include", "-L", dtk + "/lib",
                           "-Wl,-rpath," + dtk + "/lib", "-o", "libhsa_engine.so",
                           "hsa_engine.cpp", "-lhsa-runtime64"]
                    try:
                        subprocess.run(cmd, cwd=root / "submission", check=True, timeout=110,
                                       capture_output=True, text=True)
                    except subprocess.CalledProcessError as exc:
                        raise ValueError("g++ failed: " + (exc.stderr or exc.stdout or "")[-1200:])
                    if not (root / "submission/libhsa_engine.so").exists():
                        raise ValueError("libhsa_engine.so missing")
                code = digest((root / "submission/device.bin").read_bytes())
                return root, code
            orig_root, orig_code = build_arm("original", None)
            if orig_code != digest(raw["submission/device.bin"]):
                raise ValueError("original rebuild mismatch")
            info["original_binary"] = orig_code
            arms = {"original": orig_root}
            for name, patcher in CANDIDATES:
                try:
                    root, code = build_arm(name, patcher)
                    arms[name] = root
                    info["candidates"][name] = dict(status="BUILT", binary=code, binary_changed=(code != orig_code))
                except Exception as exc:
                    info["candidates"][name] = dict(status="FAILED_BUILD", error=str(exc)[-1200:])
                put()
            def execute(arm, ip, case, round_id):
                out = work / (arm + ".npy")
                if out.exists():
                    out.unlink()
                now = time.perf_counter_ns()
                proc = subprocess.run([sys.executable, "-I", "-B", "-c", CHILD, str(ip), str(out)],
                                      cwd=arms[arm], capture_output=True, text=True, timeout=30)
                ns = time.perf_counter_ns() - now
                if proc.returncode or proc.stdout.splitlines().count("RETURN 0") != 1:
                    raise RuntimeError(arm + " worker failed: " + str(proc.returncode) + " " + proc.stderr[-800:])
                y = np.load(out, allow_pickle=False)
                if y.dtype != np.uint8 or y.shape != np.load(ip, mmap_mode="r", allow_pickle=False).shape or np.any(y > 1):
                    raise ValueError("wrong mask")
                info["runs"].append(dict(candidate=case[0] if isinstance(case, tuple) else None,
                                         arm=arm, case=case[1] if isinstance(case, tuple) else case,
                                         round=round_id, ns=ns,
                                         mask_sha=digest(memoryview(np.ascontiguousarray(y)).cast("B"))))
                return y, ns
            ip = work / "input.npy"
            cases = (("val320", list(range(1280, 1600))), ("speed400", idx), ("tail399", idx[:399]),
                     ("tail401", idx + [1199]), ("unaligned17", None))
            for name, _ in CANDIDATES:
                if name not in arms:
                    continue
                c = info["candidates"][name]
                try:
                    diffs = {}
                    for tag, ids in cases:
                        if tag == "unaligned17":
                            a = np.ascontiguousarray(x[idx[:17]], dtype="<f4")[:, :125, :127]
                            a = np.ascontiguousarray(a)
                        else:
                            a = np.ascontiguousarray(x[ids], dtype="<f4")
                        np.save(ip, a, allow_pickle=False)
                        left, _ = execute("original", ip, (name, tag), None)
                        right, _ = execute(name, ip, (name, tag), None)
                        d = int(np.count_nonzero(left != right))
                        diffs[tag] = d; c["validation_differing_pixels"] = diffs; put()
                        if d:
                            raise ValueError("mask differs: " + tag)
                    np.save(ip, np.ascontiguousarray(x[idx], dtype="<f4"), allow_pickle=False)
                    rng = random.Random(1507812)
                    orders = [["original", name], [name, "original"]] * 8
                    rng.shuffle(orders)
                    notes = []
                    for i, order in enumerate(orders):
                        timing = {}
                        for arm in order:
                            _, timing[arm] = execute(arm, ip, (name, "timing400"), i + 1)
                        notes.append(timing)
                    c["summary"] = dict(
                        original_mean_ms=statistics.mean(p["original"] for p in notes) / 1e6,
                        candidate_mean_ms=statistics.mean(p[name] for p in notes) / 1e6,
                        paired_saved_ms=[(p["original"] - p[name]) / 1e6 for p in notes],
                        median_paired_saved_ms=statistics.median((p["original"] - p[name]) / 1e6 for p in notes),
                        pairs_faster=sum(p[name] < p["original"] for p in notes))
                    c["status"] = "PASS"
                except Exception as exc:
                    c["status"] = "FAILED_RUN"; c["error"] = str(exc)[-800:]
                put()
        info["status"] = "DONE"
    except Exception as exc:
        info.update(status="FAILED", error=str(exc)[-1500:]); put(); raise
    print("=== SUMMARY ===")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("binary",)} for k, v in info["candidates"].items()}))
    print(info["status"], "report_sha256", digest(report.read_bytes()))

if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("compare_multi.py R15A.zip official/data.npy new-report.json")
    run(*sys.argv[1:])