"""perf2 kernel candidates: specialise the two 8x8 layers (br_dil, br_post).

Why: the frozen conv3x3_s1_relu_kernel maps a 16x16 spatial tile to a 256-thread block.
For the 8x8 bottleneck layer (br_post) only 1/4 of the threads do useful work.
conv3x3_dil2_relu_kernel is a naive 1-output-per-thread kernel: every input pixel is
re-loaded from global memory 9*co times and there is no LDS reuse at all.

Both new kernels keep the EXACT accumulation order of the frozen kernels
(ic ascending; for dil2: ky then kx, only in-range taps added; for s1: the same
9-term left-associative product chain added to sum), so outputs are bit-identical.

patch_h8s1(src):   swap conv3x3_s1_relu_kernel -> conv3x3_s1_relu_h8_kernel when h==8 and w==8
patch_dil2t(src):  swap conv3x3_dil2_relu_kernel -> conv3x3_dil2_relu_tiled_kernel
                   when bh==8 and bw==8 and co%16==0
patch_perf2(src):  both above.  (applies cleanly on top of host_trim / slim / hperf_patches)
"""
S1H8_KERNEL = r'''
// perf2: 8x8 spatial tile, 16 OC per block, one pixel per thread (4 OCs per thread).
// Same per-output accumulation chain as conv3x3_s1_relu_kernel -> bit-identical.
__global__ void conv3x3_s1_relu_h8_kernel(const float* __restrict__ input,
                                          const float* __restrict__ weight,
                                          const float* __restrict__ bias,
                                          float* __restrict__ output,
                                          int ci, int h, int w, int co, int tiles_x,
                                          const float* __restrict__ skip, int up) {
    __shared__ float src[10][10];
    __shared__ float wt[16][9];
    int tx = threadIdx.x, ty = threadIdx.y, group = threadIdx.z;
    int tid = group * 64 + ty * 8 + tx;
    int oc = blockIdx.y * 16 + group * 4;
    long long area = (long long)h * w;
    int b = blockIdx.z;
    float sum[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) sum[k] = (oc + k < co) ? bias[oc + k] : 0.0f;
    for (int ic = 0; ic < ci; ++ic) {
        const float* plane = ic < up ? input + ((long long)b * up + ic) * area
                                     : skip + ((long long)b * (ci - up) + ic - up) * area;
        if (tid < 100) {
            int r = tid / 10, c = tid - r * 10;
            int y = r - 1, x = c - 1;
            src[r][c] = ((unsigned)y < (unsigned)h && (unsigned)x < (unsigned)w) ? plane[y * w + x] : 0.0f;
        }
        if (tid < 144) {
            int ch_off = tid / 9, rem = tid - ch_off * 9;
            int ch = blockIdx.y * 16 + ch_off;
            wt[ch_off][rem] = (ch < co) ? weight[((long long)ch * ci + ic) * 9 + rem] : 0.0f;
        }
        __syncthreads();
        if (oc < co) {
            float p[3][3];
            #pragma unroll
            for (int r = 0; r < 3; ++r)
                #pragma unroll
                for (int c = 0; c < 3; ++c) p[r][c] = src[ty + r][tx + c];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (oc + k < co) {
                    const float* wk = wt[group * 4 + k];
                    sum[k] += p[0][0] * wk[0] + p[0][1] * wk[1] + p[0][2] * wk[2]
                            + p[1][0] * wk[3] + p[1][1] * wk[4] + p[1][2] * wk[5]
                            + p[2][0] * wk[6] + p[2][1] * wk[7] + p[2][2] * wk[8];
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (oc + k < co) {
            output[(((long long)b * co + oc + k) * area) + ty * w + tx] = fmaxf(sum[k], 0.0f);
        }
    }
}
'''

DIL2T_KERNEL = r'''
// perf2: tiled dilation-2 3x3 ReLU for 8x8 layers; input tile in LDS, 16 OC per block,
// 4 OCs per thread. Same ic->ky->kx sequential accumulation (in-range taps only) -> bit-identical.
__global__ void conv3x3_dil2_relu_tiled_kernel(const float* __restrict__ input,
                                               const float* __restrict__ weight,
                                               const float* __restrict__ bias,
                                               float* __restrict__ output,
                                               int n, int ci, int h, int w, int co) {
    __shared__ float src[64];
    __shared__ float wt[16][9];
    int tx = threadIdx.x, ty = threadIdx.y, group = threadIdx.z;
    int tid = group * 64 + ty * 8 + tx;
    int oc = blockIdx.y * 16 + group * 4;
    int b = blockIdx.z;
    long long area = (long long)h * w;
    const float* in_b = input + (long long)b * ci * area;
    float acc[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] = (oc + k < co) ? bias[oc + k] : 0.0f;
    for (int ic = 0; ic < ci; ++ic) {
        if (tid < 64) {
            int y = tid >> 3, xx = tid & 7;
            src[tid] = in_b[(long long)ic * area + y * w + xx];
        }
        if (tid < 144) {
            int ch_off = tid / 9, rem = tid - ch_off * 9;
            int ch = blockIdx.y * 16 + ch_off;
            wt[ch_off][rem] = (ch < co) ? weight[((long long)ch * ci + ic) * 9 + rem] : 0.0f;
        }
        __syncthreads();
        if (oc < co) {
            #pragma unroll
            for (int ky = 0; ky < 3; ++ky) {
                int iy = ty + (ky - 1) * 2;
                if ((unsigned)iy < (unsigned)h) {
                    #pragma unroll
                    for (int kx = 0; kx < 3; ++kx) {
                        int ix = tx + (kx - 1) * 2;
                        if ((unsigned)ix < (unsigned)w) {
                            float v = src[iy * 8 + ix];
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                if (oc + k < co) acc[k] += v * wt[group * 4 + k][ky * 3 + kx];
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if (oc < co) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (oc + k < co) {
                float v = acc[k];
                output[(((long long)b * co + oc + k) * area) + ty * w + tx] = v > 0.0f ? v : 0.0f;
            }
        }
    }
}
'''


def _once(s, a, b):
    n = s.count(a)
    if n != 1:
        raise ValueError("anchor count %d: %r" % (n, a[:80]))
    return s.replace(a, b)


def _insert(s, text):
    if text in s:
        return s
    s = _once(s, "// Global 8x8 Multi-Head", text + "\n// Global 8x8 Multi-Head")
    compile(s, "perf2_patched", "exec")
    return s


S1_FUNC_OLD = '''        def s1(x_ptr, name, nv, ci, h, w, co, out_ptr, skip=0, up=None):
            tx, ty = (w + 15) // 16, (h + 15) // 16
            acc.launch(
                k_s1,
                (tx * ty, (co + 15) // 16, nv),
                (8, 8, 4),
                [
                    ctypes.c_uint64(x_ptr),
                    ctypes.c_uint64(w_ptrs[name + ".w"]),
                    ctypes.c_uint64(w_ptrs[name + ".b"]),
                    ctypes.c_uint64(out_ptr),
                    ctypes.c_int(ci),
                    ctypes.c_int(h),
                    ctypes.c_int(w),
                    ctypes.c_int(co),
                    ctypes.c_int(tx),
                    ctypes.c_uint64(skip),
                    ctypes.c_int(ci if up is None else up),
                ],
            )
'''

S1_FUNC_NEW = '''        def s1(x_ptr, name, nv, ci, h, w, co, out_ptr, skip=0, up=None):
            tx, ty = (w + 15) // 16, (h + 15) // 16
            acc.launch(
                k_s1h8 if (h == 8 and w == 8) else k_s1,
                (tx * ty, (co + 15) // 16, nv),
                (8, 8, 4),
                [
                    ctypes.c_uint64(x_ptr),
                    ctypes.c_uint64(w_ptrs[name + ".w"]),
                    ctypes.c_uint64(w_ptrs[name + ".b"]),
                    ctypes.c_uint64(out_ptr),
                    ctypes.c_int(ci),
                    ctypes.c_int(h),
                    ctypes.c_int(w),
                    ctypes.c_int(co),
                    ctypes.c_int(tx),
                    ctypes.c_uint64(skip),
                    ctypes.c_int(ci if up is None else up),
                ],
            )
'''

DIL_LAUNCH_OLD = '''            acc.launch(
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
            )
'''

DIL_LAUNCH_NEW = '''            if bh == 8 and bw == 8 and c5 % 16 == 0:
                acc.launch(
                    k_dil2t,
                    (1, (c5 + 15) // 16, nv),
                    (8, 8, 4),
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
                )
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
                )
'''


def patch_h8s1(src):
    if "conv3x3_s1_relu_h8_kernel" in src:
        return src
    # build_kernel.py copy (no run_buffers): only insert the kernel text for the AOT rebuild
    if "def run_buffers(" not in src:
        return _insert(src, S1H8_KERNEL)
    s = _once(src, '    k_s1 = acc.func(b"conv3x3_s1_relu_kernel")\n',
              '    k_s1 = acc.func(b"conv3x3_s1_relu_kernel")\n'
              '    k_s1h8 = acc.func(b"conv3x3_s1_relu_h8_kernel")\n')
    s = _once(s, S1_FUNC_OLD, S1_FUNC_NEW)
    return _insert(s, S1H8_KERNEL)


def patch_dil2t(src):
    if "conv3x3_dil2_relu_tiled_kernel" in src:
        return src
    # build_kernel.py copy (no run_buffers): only insert the kernel text for the AOT rebuild
    if "def run_buffers(" not in src:
        return _insert(src, DIL2T_KERNEL)
    s = _once(src, '    k_dil2 = acc.func(b"conv3x3_dil2_relu_kernel")\n',
              '    k_dil2 = acc.func(b"conv3x3_dil2_relu_kernel")\n'
              '    k_dil2t = acc.func(b"conv3x3_dil2_relu_tiled_kernel")\n')
    s = _once(s, DIL_LAUNCH_OLD, DIL_LAUNCH_NEW)
    return _insert(s, DIL2T_KERNEL)


def patch_perf2(src):
    s = patch_h8s1(src)
    return patch_dil2t(s)