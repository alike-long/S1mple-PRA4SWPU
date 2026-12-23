"""perf3 kernel candidate: conv3x3_s1_relu_x{W}_kernel (W input channels per loop iteration).

Why: the frozen conv3x3_s1_relu_kernel does TWO __syncthreads per input channel and reloads the
324-value halo tile for every channel. The heavy layers have small channel counts (ci=16/24/32),
so the block spends a large share of its life in barriers and tile reloads. Processing W input
channels per iteration cuts the barrier count and tile-reload count by W while the per-iteration
compute grows by W.

Bit-exactness: every output still accumulates bias -> dot(ic) -> dot(ic+1) -> ... in exactly the
frozen order (ic ascending, same 9-term left-associative product chain, one add per channel).
Only the barrier placement changes, so outputs are bit-identical.

patch_s1x2(src): W=2, patch_s1x4(src): W=4
    main.py        -> k_s1 loads conv3x3_s1_relu_x{W}_kernel (ALL s1 layers use it; no dispatch
                      edit); kernel text inserted into the embedded RTC source
    build_kernel.py -> kernel text only (AOT rebuild)
Mutex with s1g (hperf) and h8s1 (perf2): all replace the same k_s1 dispatch point.
Compatible with dil2t (perf2), trim, slim.

Local RTX 4060, same-clock sandwich (orig -> variant -> orig, 400 images):
    orig kernel total 165.4 / 148.0 ms   s1 total 110.7 / 97.6 ms
    s1x2 kernel total 142.5 ms           s1 total  94.3 ms        (~9% of kernel time)
    s1x2 + dil2t      138.8 ms           s1 total  93.4 ms
    s1x4 (W=4)        147.6 ms           s1 total  98.6 ms   -> WORSE than W=2, not used
    s1x2 re-run       141.6 ms           s1 total  93.5 ms   (orig in the same sandwich 175.1 / 147.6)
    (direction only; DCU/BW must be measured)
"""

TEMPLATE = r'''
// perf3: @W@ input channels per loop iteration (fewer barriers / tile reloads than
// conv3x3_s1_relu_kernel). Per-output accumulation chain is unchanged -> bit-identical.
__global__ void conv3x3_s1_relu_x@W@_kernel(const float* __restrict__ input,
                                           const float* __restrict__ weight,
                                           const float* __restrict__ bias,
                                           float* __restrict__ output,
                                           int ci, int h, int w, int co, int tiles_x,
                                           const float* __restrict__ skip, int up) {
    __shared__ float src[@W@][18][20];
    __shared__ float wt[@W@][16][9];
    int tx = threadIdx.x, ty = threadIdx.y, group = threadIdx.z;
    int tid = group * 64 + ty * 8 + tx;
    int block_y = (blockIdx.x / tiles_x) * 16;
    int block_x = (blockIdx.x % tiles_x) * 16;
    int oc = blockIdx.y * 16 + group * 4;
    int ox = block_x + 2 * tx, oy = block_y + 2 * ty;
    long long area = (long long)h * w;
    int b = blockIdx.z;
    float sum[4][4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float init = (oc + k < co) ? bias[oc + k] : 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) sum[k][j] = init;
    }
    for (int ic = 0; ic < ci; ic += @W@) {
        int nparts = (ci - ic) < @W@ ? (ci - ic) : @W@;
        for (int part = 0; part < nparts; ++part) {
            int iic = ic + part;
            const float* plane = iic < up ? input + ((long long)b * up + iic) * area
                                         : skip + ((long long)b * (ci - up) + iic - up) * area;
            for (int i = tid; i < 324; i += 256) {
                int r = i / 18, c = i - r * 18;
                int y = block_y + r - 1, x = block_x + c - 1;
                src[part][r][c] = ((unsigned)y < (unsigned)h && (unsigned)x < (unsigned)w) ? plane[y * w + x] : 0.0f;
            }
        }
        for (int i = tid; i < 144 * @W@; i += 256) {
            int part = i / 144, t = i - part * 144;
            int ch_off = t / 9, rem = t - ch_off * 9;
            int ch = blockIdx.y * 16 + ch_off;
            wt[part][ch_off][rem] = (part < nparts && ch < co) ? weight[((long long)ch * ci + ic + part) * 9 + rem] : 0.0f;
        }
        __syncthreads();
        if (oy < h && ox < w && oc < co) {
            #pragma unroll
            for (int part = 0; part < @W@; ++part) {
                if (part < nparts) {
                    float p[4][4];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) p[r][c] = src[part][2 * ty + r][2 * tx + c];
                    }
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float* wk = wt[part][group * 4 + k];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int jr = j >> 1, jc = j & 1;
                            sum[k][j] += p[jr][jc] * wk[0] + p[jr][jc + 1] * wk[1] + p[jr][jc + 2] * wk[2]
                                       + p[jr + 1][jc] * wk[3] + p[jr + 1][jc + 1] * wk[4] + p[jr + 1][jc + 2] * wk[5]
                                       + p[jr + 2][jc] * wk[6] + p[jr + 2][jc + 1] * wk[7] + p[jr + 2][jc + 2] * wk[8];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if (oy < h && ox < w) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (oc + k < co) {
                float* out = output + ((long long)b * co + oc + k) * area + oy * w + ox;
                out[0] = fmaxf(sum[k][0], 0.0f);
                if (ox + 1 < w) out[1] = fmaxf(sum[k][1], 0.0f);
                if (oy + 1 < h) {
                    out[w] = fmaxf(sum[k][2], 0.0f);
                    if (ox + 1 < w) out[w + 1] = fmaxf(sum[k][3], 0.0f);
                }
            }
        }
    }
}
'''

K_S1_OLD = '    k_s1 = acc.func(b"conv3x3_s1_relu_kernel")\n'
ANCHOR = "// Global 8x8 Multi-Head"


def kernel(w):
    return TEMPLATE.replace("@W@", str(w))


S1X2_KERNEL = kernel(2)
S1X4_KERNEL = kernel(4)


def _once(s, a, b):
    n = s.count(a)
    if n != 1:
        raise ValueError("anchor count %d: %r" % (n, a[:80]))
    return s.replace(a, b)


def _insert(s, text):
    if text in s:
        return s
    s = _once(s, ANCHOR, text + "\n" + ANCHOR)
    compile(s, "perf3_patched", "exec")
    return s


def _make(w, text):
    name = "conv3x3_s1_relu_x%d_kernel" % w
    new = '    k_s1 = acc.func(b"%s")\n' % name

    def patch(src):
        if name in src:
            return src
        if "def run_buffers(" not in src:
            # build_kernel.py copy: kernel text only (AOT rebuild)
            return _insert(src, text)
        return _insert(_once(src, K_S1_OLD, new), text)
    patch.__name__ = "patch_s1x%d" % w
    return patch


patch_s1x2 = _make(2, S1X2_KERNEL)
patch_s1x4 = _make(4, S1X4_KERNEL)
