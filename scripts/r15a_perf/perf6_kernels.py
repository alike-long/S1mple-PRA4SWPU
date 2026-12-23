"""perf6 kernel candidate: conv3x3_s1_relu_r4_kernel (4x4 pixel block per thread, 32x32 tile).

Why: the frozen conv3x3_s1_relu_kernel gives each thread a 2x2 pixel block x 4 output channels.
Per input channel that thread issues 16 scalar LDS reads for its 4x4 input patch and up to 36
for the 9 weights x 4 channels, against 144 multiply-adds. The kernel is therefore limited by
instruction issue (LDS + address arithmetic), not by the ALUs. r4 gives each thread a 4x4 pixel
block (still 4 output channels) on a 32x32 shared tile: 576 multiply-adds against 24 vector LDS
reads per channel, i.e. about half as many instructions per multiply-add.

Bit-exactness: every output still accumulates bias, then for each input channel (ascending) the
same 9-term left-associative product chain with the same operand order, added once. The vector
loads only change how the shared-memory values reach registers; the values are the same floats.
So outputs are bit-identical to the frozen kernel.

patch_s1r(src)
    main.py        -> loads k_s1r as well as k_s1; layers with w >= 32 launch k_s1r with a 32-wide
                      tile, smaller layers keep the frozen kernel and 16-wide tile
    build_kernel.py -> kernel text only (AOT rebuild)
Mutex with s1g / h8s1 / s1x2 (they replace the same k_s1 line). Compatible with hsa_c8 + trim.
Local RTX 4060 timings do not predict DCU gains (see s1x2), so this must be A/B'd on the DCU.
"""

TEMPLATE = r'''
// perf6: 4x4 pixel block per thread on a 32x32 tile, 4 output channels per thread.
// Per-output accumulation chain is unchanged -> bit-identical to conv3x3_s1_relu_kernel.
__global__ void conv3x3_s1_relu_r4_kernel(const float* __restrict__ input,
                                         const float* __restrict__ weight,
                                         const float* __restrict__ bias,
                                         float* __restrict__ output,
                                         int ci, int h, int w, int co, int tiles_x,
                                         const float* __restrict__ skip, int up) {
    __shared__ float src[34][36];
    __shared__ float wt[16][12];
    int tx = threadIdx.x, ty = threadIdx.y, group = threadIdx.z;
    int tid = group * 64 + ty * 8 + tx;
    int block_y = (blockIdx.x / tiles_x) * 32;
    int block_x = (blockIdx.x % tiles_x) * 32;
    int oc = blockIdx.y * 16 + group * 4;
    int ox = block_x + 4 * tx, oy = block_y + 4 * ty;
    int sx = 4 * tx, sy = 4 * ty;
    long long area = (long long)h * w;
    int b = blockIdx.z;
    float sum[4][16];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float init = (oc + k < co) ? bias[oc + k] : 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) sum[k][j] = init;
    }
    for (int ic = 0; ic < ci; ++ic) {
        const float* plane = ic < up ? input + ((long long)b * up + ic) * area
                                     : skip + ((long long)b * (ci-up) + ic-up) * area;
        for (int i = tid; i < 34 * 36; i += 256) {
            int r = i / 36, c = i - r * 36;
            int y = block_y + r - 1, x = block_x + c - 1;
            src[r][c] = ((unsigned)y < (unsigned)h && (unsigned)x < (unsigned)w) ? plane[y * w + x] : 0.0f;
        }
        for (int i = tid; i < 16 * 12; i += 256) {
            int ch_off = i / 12, rem = i - ch_off * 12;
            int ch = blockIdx.y * 16 + ch_off;
            wt[ch_off][rem] = (ch < co && rem < 9) ? weight[((long long)ch * ci + ic) * 9 + rem] : 0.0f;
        }
        __syncthreads();
        if (oy < h && ox < w && oc < co) {
            float p[6][6];
            #pragma unroll
            for (int r = 0; r < 6; ++r) {
                float4 a = *(const float4*)&src[sy + r][sx];
                float2 b = *(const float2*)&src[sy + r][sx + 4];
                p[r][0] = a.x; p[r][1] = a.y; p[r][2] = a.z; p[r][3] = a.w;
                p[r][4] = b.x; p[r][5] = b.y;
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float* wk = wt[group * 4 + k];
                float4 w0 = *(const float4*)&wk[0];
                float4 w1 = *(const float4*)&wk[4];
                float w8 = wk[8];
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    int jr = j >> 2, jc = j & 3;
                    sum[k][j] += p[jr][jc] * w0.x + p[jr][jc + 1] * w0.y + p[jr][jc + 2] * w0.z
                               + p[jr + 1][jc] * w0.w + p[jr + 1][jc + 1] * w1.x + p[jr + 1][jc + 2] * w1.y
                               + p[jr + 2][jc] * w1.z + p[jr + 2][jc + 1] * w1.w + p[jr + 2][jc + 2] * w8;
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
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (oy + r < h) {
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (ox + c < w) out[r * w + c] = fmaxf(sum[k][r * 4 + c], 0.0f);
                        }
                    }
                }
            }
        }
    }
}
'''

K_S1_OLD = '    k_s1 = acc.func(b"conv3x3_s1_relu_kernel")\n'
K_S1_NEW = K_S1_OLD + '    k_s1r = acc.func(b"conv3x3_s1_relu_r4_kernel")\n'
LAUNCH_OLD = (
    "            tx, ty = (w + 15) // 16, (h + 15) // 16\n"
    "            acc.launch(\n"
    "                k_s1,\n"
)
LAUNCH_NEW = (
    "            if w >= 32:\n"
    "                tx, ty = (w + 31) // 32, (h + 31) // 32\n"
    "            else:\n"
    "                tx, ty = (w + 15) // 16, (h + 15) // 16\n"
    "            acc.launch(\n"
    "                k_s1r if w >= 32 else k_s1,\n"
)
ANCHOR = "// Global 8x8 Multi-Head"


def _once(s, a, b):
    n = s.count(a)
    if n != 1:
        raise ValueError("anchor count %d: %r" % (n, a[:80]))
    return s.replace(a, b)


def patch_s1r(src):
    if "conv3x3_s1_relu_r4_kernel" in src:
        return src
    if "def run_buffers(" not in src:
        # build_kernel.py copy: kernel text only (AOT rebuild)
        return _once(src, ANCHOR, TEMPLATE + "\n" + ANCHOR)
    src = _once(src, K_S1_OLD, K_S1_NEW)
    src = _once(src, LAUNCH_OLD, LAUNCH_NEW)
    src = _once(src, ANCHOR, TEMPLATE + "\n" + ANCHOR)
    compile(src, "perf6_patched", "exec")
    return src
