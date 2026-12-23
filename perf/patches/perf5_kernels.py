"""perf5 kernel candidate: patch_s2w (conv3x3_s2_relu_w32_kernel).

Why: the frozen stride-2 kernel computes a 16x16 output tile per block but has to stage a
33x34 input halo tile for every input channel. That is 1089 staged values for 256 output
pixels, about 3.4x the staging of the stride-1 kernel per unit of work. On DCU the s2 stack
runs at 3.9 TFLOPS while s1 runs at 7.4 TFLOPS (perf/local_bench/roofline.py). Doubling the
output tile to 16x32 (33x66 halo, 512 threads) stages 2178 values for 512 output pixels, so
half as many global loads per output.

Bit-exactness: the per-output accumulation is untouched (bias, then ic ascending, same 9-term
expression, same operand order). Only the block shape / thread mapping changes.

Mutex with s2g (hperf): both replace the k_s2 dispatch point.
Compatible with s1x2, dil2t, trim, slim.

RESULT: REJECTED. Local RTX 4060, same-clock sandwich (orig -> s2w -> orig, 400 images):
mask_diff 0 for s2w and s2w+s1x2, but the s2 layers got about TWICE as slow
(orig 18.7 / 21.7 ms -> 39-40 ms): halving the number of blocks per layer costs more
than the halved staging saves. Not added to the BW package; kept for the record only.
"""

TEMPLATE = r'''
// perf5: stride-2 conv on a 16x32 output tile (half the halo staging per output).
// Per-output accumulation chain is unchanged -> bit-identical.
__global__ void conv3x3_s2_relu_w32_kernel(const float* __restrict__ input,
                                          const float* __restrict__ weight,
                                          const float* __restrict__ bias,
                                          float* __restrict__ output,
                                          int ci, int ih, int iw, int co, int oh, int ow, int tiles_x) {
    __shared__ float src[33][66];
    __shared__ float wt[16][9];
    int tx = threadIdx.x, ty = threadIdx.y, group = threadIdx.z;
    int tid = group * 128 + ty * 16 + tx;
    int block_y = (blockIdx.x / tiles_x) * 16;
    int block_x = (blockIdx.x % tiles_x) * 32;
    int oc = blockIdx.y * 16 + group * 4;
    int ox = block_x + 2 * tx, oy = block_y + 2 * ty;
    long long iarea = (long long)ih * iw;
    long long oarea = (long long)oh * ow;
    int b = blockIdx.z;
    float sum[4][4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float init = (oc + k < co) ? bias[oc + k] : 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) sum[k][j] = init;
    }
    int in_y0 = 2 * block_y - 1;
    int in_x0 = 2 * block_x - 1;
    for (int ic = 0; ic < ci; ++ic) {
        const float* plane = input + ((long long)b * ci + ic) * iarea;
        for (int i = tid; i < 33 * 66; i += 512) {
            int r = i / 66, c = i - r * 66;
            int y = in_y0 + r, x = in_x0 + c;
            src[r][c] = ((unsigned)y < (unsigned)ih && (unsigned)x < (unsigned)iw) ? plane[y * iw + x] : 0.0f;
        }
        if (tid < 144) {
            int ch_off = tid / 9, rem = tid - ch_off * 9;
            int ch = blockIdx.y * 16 + ch_off;
            wt[ch_off][rem] = (ch < co) ? weight[((long long)ch * ci + ic) * 9 + rem] : 0.0f;
        }
        __syncthreads();
        if (oy < oh && ox < ow && oc < co) {
            int sy = 4 * ty, sx = 4 * tx;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float* wk = wt[group * 4 + k];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int ry = sy + (j >> 1) * 2;
                    int rx = sx + (j & 1) * 2;
                    sum[k][j] += src[ry][rx] * wk[0] + src[ry][rx + 1] * wk[1] + src[ry][rx + 2] * wk[2]
                               + src[ry + 1][rx] * wk[3] + src[ry + 1][rx + 1] * wk[4] + src[ry + 1][rx + 2] * wk[5]
                               + src[ry + 2][rx] * wk[6] + src[ry + 2][rx + 1] * wk[7] + src[ry + 2][rx + 2] * wk[8];
                }
            }
        }
        __syncthreads();
    }
    if (oy < oh && ox < ow) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (oc + k < co) {
                float* out = output + ((long long)b * co + oc + k) * oarea + oy * ow + ox;
                out[0] = fmaxf(sum[k][0], 0.0f);
                if (ox + 1 < ow) out[1] = fmaxf(sum[k][1], 0.0f);
                if (oy + 1 < oh) {
                    out[ow] = fmaxf(sum[k][2], 0.0f);
                    if (ox + 1 < ow) out[ow + 1] = fmaxf(sum[k][3], 0.0f);
                }
            }
        }
    }
}
'''

S2W_KERNEL = TEMPLATE

K_S2_OLD = '    k_s2 = acc.func(b"conv3x3_s2_relu_kernel")\n'
K_S2_NEW = '    k_s2 = acc.func(b"conv3x3_s2_relu_w32_kernel")\n'
TILE_OLD = "tx, ty = (ow + 15) // 16, (oh + 15) // 16"
TILE_NEW = "tx, ty = (ow + 31) // 32, (oh + 15) // 16"
S2_HEAD = "        def s2("
S2_TAIL = "        def upsample("
ANCHOR = "// Global 8x8 Multi-Head"


def _once(s, a, b):
    n = s.count(a)
    if n != 1:
        raise ValueError("anchor count %d: %r" % (n, a[:80]))
    return s.replace(a, b)


def _insert(s, text):
    if text in s:
        return s
    s = _once(s, ANCHOR, text + "\n" + ANCHOR)
    compile(s, "perf5_patched", "exec")
    return s


def patch_s2w(src):
    if "conv3x3_s2_relu_w32_kernel" in src:
        return src
    s = _insert(src, S2W_KERNEL)
    if "def run_buffers(" not in src:
        # build_kernel.py copy: kernel text only (AOT rebuild)
        return s
    s = _once(s, K_S2_OLD, K_S2_NEW)
    s = _once(s, TILE_OLD, TILE_NEW)
    a, b = s.index(S2_HEAD), s.index(S2_TAIL)
    region = _once(s[a:b], "(8, 8, 4),", "(16, 8, 4),")
    s = s[:a] + region + s[b:]
    compile(s, "perf5_patched", "exec")
    return s
