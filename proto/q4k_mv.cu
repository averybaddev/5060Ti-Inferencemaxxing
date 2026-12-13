// Prototype: Q4_K matrix-vector (decode) on the RTX 5060 Ti, int8 activations + dp4a, GGUF block layout unchanged.
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_fp16.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

struct Q4K { __half d, dmin; uint8_t sc[12]; uint8_t qs[128]; };  // 144 bytes

__device__ __forceinline__ void scmin(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// activations: x8[K] int8, xd[K/32] scale, xs[K/16] sum of the dequantized values of each 16
__global__ void quant_x(const float* x, int8_t* x8, float* xd, float* xs, int K) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // one thread per 32 values
    if (i * 32 >= K) return;
    float mx = 0; for (int k = 0; k < 32; k++) mx = fmaxf(mx, fabsf(x[i * 32 + k]));
    float d = mx / 127.f, id = d ? 1.f / d : 0.f; xd[i] = d;
    int s0 = 0, s1 = 0;
    for (int k = 0; k < 32; k++) { int q = __float2int_rn(x[i * 32 + k] * id); x8[i * 32 + k] = q; (k < 16 ? s0 : s1) += q; }
    xs[2 * i] = s0 * d; xs[2 * i + 1] = s1 * d;
}

// Each warp does R rows; a task = 16 bytes of qs = 16 values of sub-block 2g (low nibbles) + 16 of 2g+1 (high).
template <int K, int R, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) mv(const Q4K* __restrict__ W, const int8_t* __restrict__ x8, const float* __restrict__ xd,
                                                 const float* __restrict__ xs, float* __restrict__ y, int M) {
    constexpr int NB = K / 256, T = NB * 8, IT = (R * T + 31) / 32;
    const int lane = threadIdx.x & 31, row0 = (blockIdx.x * WARPS + threadIdx.x / 32) * R;
    cudaTriggerProgrammaticLaunchCompletion();
    if (row0 >= M) return;
    float acc[R] = {};
    uint4 hd[IT], q[IT];
#pragma unroll
    for (int i = 0; i < IT; i++) {  // all loads first: many 16-byte loads in flight
        int t = lane + 32 * i; if (t >= R * T) continue;
        int r = t / T, u = t % T, b = u / 8, h = u % 8;
        const Q4K* blk = W + (size_t)(row0 + r) * NB + b;
        hd[i] = __ldg((const uint4*)blk);
        q[i] = __ldcs((const uint4*)(blk->qs) + h);  // weights are read once: streaming
    }
    cudaGridDependencySynchronize();  // activations come from the previous kernel
#pragma unroll
    for (int i = 0; i < IT; i++) {
        int t = lane + 32 * i; if (t >= R * T) continue;
        int r = t / T, u = t % T, b = u / 8, h = u % 8, g = h / 2, half = h % 2;
        const uint8_t* hb = (const uint8_t*)&hd[i];
        float d = __half2float(*(const __half*)hb), dm = __half2float(*(const __half*)(hb + 2));
        int s0, m0, s1, m1; scmin(2 * g, hb + 4, s0, m0); scmin(2 * g + 1, hb + 4, s1, m1);
        int base = b * 256 + 64 * g + 16 * half;
        const int4 xl = __ldg((const int4*)(x8 + base)), xh = __ldg((const int4*)(x8 + base + 32));
        const int* qq = (const int*)&q[i]; const int* xa = (const int*)&xl; const int* xb = (const int*)&xh;
        int dl = 0, dh = 0;
#pragma unroll
        for (int k = 0; k < 4; k++) { dl = __dp4a(qq[k] & 0x0F0F0F0F, xa[k], dl); dh = __dp4a((qq[k] >> 4) & 0x0F0F0F0F, xb[k], dh); }
        float v = d * (s0 * xd[base / 32] * dl + s1 * xd[(base + 32) / 32] * dh) - dm * (m0 * xs[base / 16] + m1 * xs[(base + 32) / 16]);
#pragma unroll
        for (int rr = 0; rr < R; rr++) if (rr == r) acc[rr] += v;
    }
#pragma unroll
    for (int rr = 0; rr < R; rr++) {
        float a = acc[rr];
        for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(~0u, a, o);
        if (lane == 0 && row0 + rr < M) y[row0 + rr] = a;
    }
}

static float h2f(uint16_t h) { __half x; memcpy(&x, &h, 2); return __half2float(x); }

template <int K, int R, int WARPS>
void run(int M, const char* name, int pdl) {
    constexpr int NB = K / 256;
    size_t mbytes = (size_t)M * NB * sizeof(Q4K);
    int copies = (int)std::max<size_t>(1, (1200ull << 20) / mbytes);  // > 32 MB L2, like separate layers
    std::vector<Q4K> h((size_t)M * NB);
    srand(1);
    for (auto& b : h) {
        b.d = __float2half(0.001f + (rand() % 1000) * 1e-5f); b.dmin = __float2half((rand() % 1000) * 1e-5f);
        for (auto& c : b.sc) c = rand(); for (auto& c : b.qs) c = rand();
    }
    std::vector<float> x(K); for (auto& v : x) v = (rand() % 2001 - 1000) / 1000.f;
    Q4K* dW; CK(cudaMalloc(&dW, mbytes * copies));
    for (int c = 0; c < copies; c++) CK(cudaMemcpy((char*)dW + c * mbytes, h.data(), mbytes, cudaMemcpyHostToDevice));
    float *dx, *dxd, *dxs, *dy; int8_t* dx8;
    CK(cudaMalloc(&dx, K * 4)); CK(cudaMalloc(&dx8, K)); CK(cudaMalloc(&dxd, K / 32 * 4)); CK(cudaMalloc(&dxs, K / 16 * 4)); CK(cudaMalloc(&dy, M * 4));
    CK(cudaMemcpy(dx, x.data(), K * 4, cudaMemcpyHostToDevice));
    quant_x<<<(K / 32 + 63) / 64, 64>>>(dx, dx8, dxd, dxs, K);
    int grid = (M + R * WARPS - 1) / (R * WARPS);
    mv<K, R, WARPS><<<grid, WARPS * 32>>>(dW, dx8, dxd, dxs, dy, M);
    CK(cudaDeviceSynchronize());
    // check against a float reference (int8 activations: expect ~1e-2 relative)
    std::vector<float> y(M); CK(cudaMemcpy(y.data(), dy, M * 4, cudaMemcpyDeviceToHost));
    double maxrel = 0;
    for (int r = 0; r < std::min(M, 64); r++) {
        double ref = 0, nrm = 0;
        for (int b = 0; b < NB; b++) {
            const Q4K& q = h[(size_t)r * NB + b]; uint16_t hd, hm; memcpy(&hd, &q.d, 2); memcpy(&hm, &q.dmin, 2);
            float d = h2f(hd), dm = h2f(hm);
            for (int j = 0; j < 8; j++) {
                int sc, m; const uint8_t* s = q.sc;
                if (j < 4) { sc = s[j] & 63; m = s[j + 4] & 63; } else { sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4); m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
                for (int k = 0; k < 32; k++) {
                    int byte = q.qs[(j / 2) * 32 + k]; int n = (j & 1) ? byte >> 4 : byte & 15;
                    double w = d * sc * n - dm * m; double xv = x[b * 256 + j * 32 + k];
                    ref += w * xv; nrm += fabs(w * xv);
                }
            }
        }
        maxrel = std::max(maxrel, fabs(ref - y[r]) / nrm);
    }
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    int iters = copies * 20;
    cudaEventRecord(e0);
    cudaLaunchConfig_t cfg = {}; cfg.gridDim = grid; cfg.blockDim = WARPS * 32;
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = pdl;
    cfg.attrs = at; cfg.numAttrs = 1;
    for (int i = 0; i < iters; i++) CK(cudaLaunchKernelEx(&cfg, mv<K, R, WARPS>, (const Q4K*)((char*)dW + (i % copies) * mbytes), (const int8_t*)dx8, (const float*)dxd, (const float*)dxs, dy, M));
    cudaEventRecord(e1); CK(cudaEventSynchronize(e1));
    float ms; cudaEventElapsedTime(&ms, e0, e1);
    double us = ms * 1000 / iters;
    printf("%-10s pdl=%d %5d x %5d  R=%d W=%d  %7.2f us  %6.1f GB/s  err %.1e\n", name, pdl, M, K, R, WARPS, us, mbytes / us / 1e3, maxrel);
    cudaFree(dW); cudaFree(dx); cudaFree(dx8); cudaFree(dxd); cudaFree(dxs); cudaFree(dy);
}

int main() {
    for (int p = 0; p < 2; p++) {
        run<2560, 1, 4>(4096, "q", p); run<2560, 1, 4>(1024, "k", p); run<2560, 1, 4>(6144, "qkv", p); run<2560, 2, 4>(19456, "gate+up", p);
        run<4096, 1, 4>(2560, "o", p); run<9728, 1, 4>(2560, "down", p);
    }
}
