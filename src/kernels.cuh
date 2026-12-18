// Kernels for the RTX 5060 Ti (sm_120, 32-wide warps). Every kernel takes the same PC struct (the RX 6400 engine's push
// constants): a0..a8 device addresses (a7 = state: [0] token, [1] pos, [2 + p] token at position p), u0..u3, f0 (RMS eps), f1.
// PDL: each kernel lets the next one launch at once (trigger), and waits for the previous one (wait) before it touches
// anything the previous kernels write or read. Matvecs issue their weight loads before the wait.
#pragma once
#include <cstdint>
#include <cuda_fp16.h>

struct PC { uint64_t a[9]; uint32_t u0, u1, u2, u3; float f0, f1; };
constexpr uint32_t GGML_F32 = 0, GGML_F16 = 1, GGML_Q4_0 = 2, GGML_Q8_0 = 8, GGML_Q3_K = 11, GGML_Q4_K = 12, GGML_Q6_K = 14, GGML_Q1_0 = 41, GGML_Q2_0 = 42;

template <class T> __device__ __forceinline__ T* ptr(uint64_t a) { return reinterpret_cast<T*>(a); }
__device__ __forceinline__ void pdl_trigger() { cudaTriggerProgrammaticLaunchCompletion(); }
__device__ __forceinline__ void pdl_wait() { cudaGridDependencySynchronize(); }
// ---- KV pages (server --parallel): the cache is a pool of 256-position pages; slot s's position p lives in cell
// (pt[s][p >> 8] << 8) | (p & 255) of the pool. Page tables / multi-pass row table: set by engine.cu (static: per TU).
static __constant__ const uint32_t* c_pt;    // [slot][c_npmax] page ids
static __constant__ uint32_t c_npmax;
static __constant__ const uint32_t* c_rt;    // multi pass rows: token, pos, slot
__device__ __forceinline__ uint32_t kvcell(uint32_t s, uint32_t p) { return (c_pt[s * c_npmax + (p >> 8)] << 8) | (p & 255); }
__device__ __forceinline__ float warp_sum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); return v; }
__device__ __forceinline__ float warp_max(float v) { for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o)); return v; }
__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
// word k / byte k of a uint4 held in registers (never take its address: that moves the array to local memory)
__device__ __forceinline__ uint32_t wd(const uint4& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }
__device__ __forceinline__ uint32_t bt(const uint4& v, int k) { return (wd(v, k >> 2) >> (8 * (k & 3))) & 0xFF; }
__device__ __forceinline__ int i4(const int4& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }
__device__ __forceinline__ int q3scale(const uint4& h, int s) {  // GGUF Q3_K 6-bit scale s (header bytes 4..15), minus 32
  const int lo = (bt(h, 4 + (s & 7)) >> (4 * (s >> 3))) & 0xF, hi = (bt(h, 12 + (s & 3)) >> (2 * (s >> 2))) & 3;
  return (lo | (hi << 4)) - 32;
}

// Q4_K 6-bit scale and min j of the 12 packed bytes at header bytes 4..15 (ggml get_scale_min_k4)
__device__ __forceinline__ void scale_min_r(const uint4& h, int j, int& d, int& m) {
  if (j < 4) { d = bt(h, 4 + j) & 63; m = bt(h, 8 + j) & 63; }
  else { d = (bt(h, 8 + j) & 0xF) | ((bt(h, j) >> 6) << 4); m = (bt(h, 8 + j) >> 4) | ((bt(h, 4 + j) >> 6) << 4); }
}
__device__ __forceinline__ void scale_min(const uint8_t* q, int j, int& d, int& m) {
  if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
  else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// ---- embed: dequantize row state[0] (u0 = 1: rows state[2 + state[1] + y]) of token_embd into x (a3). TY: Q4_K / Q6_K ----
// Q4_K: a0 qs [blk][128], a1 headers [blk][16]. Q6_K: a0 units [blk][4][48], a1 int8 scales [blk][16], a2 f16 d [blk].
template <int TY>
__global__ void __launch_bounds__(256) k_embed(PC pc) {
  pdl_trigger(); pdl_wait();
  const uint32_t D = pc.u2, y = blockIdx.x;
  const uint32_t* st = ptr<uint32_t>(pc.a[7]);
  const uint32_t row = pc.u0 == 3 ? ptr<const uint32_t>(pc.a[4])[0] : pc.u0 == 2 ? c_rt[3 * y] : pc.u0 == 1 ? st[2 + st[1] + y] : st[0];  // 2: multi-pass row table, 3: the token at a4
  float* X = ptr<float>(pc.a[3]) + (size_t)D * y;
  const uint8_t* Q = ptr<uint8_t>(pc.a[0]); const uint8_t* S = ptr<uint8_t>(pc.a[1]);
  const float SC = pc.f1 != 0.f ? pc.f1 : 1.f;  // f1: scale (Gemma: sqrt(d))
  for (uint32_t e = threadIdx.x; e < D; e += 256) {
    uint32_t b = e >> 8, yy = e & 255; size_t blk = (size_t)row * (D / 256) + b;
    if constexpr (TY == GGML_Q3_K) {
      const uint32_t n = yy >> 7, j = (yy >> 5) & 3, l = yy & 31, u = l >> 4, t = l & 15;
      const uint8_t* q = Q + (blk * 2 + u) * 48; const uint4 h = ptr<const uint4>(pc.a[1])[blk];
      const int q3 = ((q[16 + 16 * n + t] >> (2 * j)) & 3) | (((q[t] >> (4 * n + j)) & 1) << 2);
      X[e] = h2f(h.x & 0xFFFF) * q3scale(h, 8 * n + 2 * j + u) * (q3 - 4);
    } else if constexpr (TY == GGML_Q1_0) {
      const size_t bl = (size_t)row * (D / 128) + e / 128; const uint32_t p = e & 127;
      const uint32_t r = p & 31, bit = (ptr<const uint32_t>(pc.a[0])[bl * 4 + p / 32] >> (8 * (r % 4) + r / 4)) & 1;  // byte i, bit k = position 4k + i
      X[e] = h2f(ptr<const uint16_t>(pc.a[1])[bl]) * (bit ? 1.f : -1.f);
    } else if constexpr (TY == GGML_Q2_0) {
      const size_t bl = (size_t)row * (D / 64) + e / 64; const uint32_t p = e & 63, c = p / 16, r = p % 16;
      const uint32_t q = (Q[bl * 16 + 4 * c + r % 4] >> (2 * (r / 4))) & 3;
      X[e] = h2f(ptr<const uint16_t>(pc.a[1])[bl]) * ((int)q - 1);
    } else if (TY == GGML_Q6_K) {
      uint32_t n = yy >> 7, rem = yy & 127, g = rem >> 5, l = rem & 31, lh = l >> 4, t = l & 15;
      size_t qi = (blk * 4 + 2 * n + lh) * 3;
      uint32_t src = Q[(qi + (g & 1)) * 16 + t], qh = Q[(qi + 2) * 16 + t];
      uint32_t q = ((g < 2 ? src : src >> 4) & 0xF) | (((qh >> (2 * g)) & 3) << 4);
      int s = (int8_t)S[blk * 16 + 8 * n + lh + 2 * g];
      X[e] = h2f(ptr<uint16_t>(pc.a[2])[blk]) * s * ((int)q - 32) * SC;
    } else {
      uint32_t j = yy >> 6, r = yy & 63, l = r & 31, t = l & 15;
      uint32_t byte = Q[(blk * 8 + 2 * j + (l >> 4)) * 16 + t], q = (r < 32 ? byte : byte >> 4) & 0xF;
      const uint8_t* h = S + blk * 16; int sc, mn; scale_min(h + 4, 2 * j + (r >> 5), sc, mn);
      X[e] = h2f(*(const uint16_t*)h) * sc * q - h2f(*(const uint16_t*)(h + 2)) * mn;
    }
  }
}

// ---- int8 activations: x8 = round(v / d) per 32 values, d = absmax / 127, xs = d * sum per 16 (llama.cpp's q8_1, plus
// the per-16 sums the Q4_K mins need). NORM: v = rmsnorm(x) * w. a4 in [rows][K], a5 norm weight, a0 x8, a1 d, a2 xs16,
// u0 = K, f0 eps. One block per row (block y).
// x32 (optional): d * sum per 32 as k_quant_rows writes it (xs[2j] + xs[2j + 1]), for the Q4_K / Q4_0 GEMMs
__device__ __forceinline__ void quant32(float v, int lane, int8_t* x8, float* xd, float* xs, uint32_t i, float* x32 = nullptr) {  // lane = value i % 32
  float d = warp_max(fabsf(v)) / 127.f;
  int q = __float2int_rn(v * (d > 0 ? 1.f / d : 0.f));
  x8[i] = (int8_t)q;
  float s = (float)q; for (int o = 8; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if ((lane & 15) == 0) xs[i / 16] = d * s;
  if (x32) { const float hi = __shfl_xor_sync(~0u, d * s, 16); if (lane == 0) x32[i / 32] = d * s + hi; }
  if (lane == 0) xd[i / 32] = d;
}
constexpr int QW = 32, QMAXG = 576 / QW;  // (old single-block layout: K <= 32 * QW * QMAXG = 18432)
// Decode quantizer, many blocks: warp w of block b quantizes group 8 b + w (32 values) of row y = blockIdx.y. With a norm
// (a5 != 0), every block first takes the sum of squares of the whole row itself (K floats from L2, loaded together with
// its own group), so no block waits for another. a4 in, a5 norm weight, a0 x8, a1 d, a2 xs16; u0 K, f0 eps.
static __global__ void __launch_bounds__(256) k_quant(PC pc) {
  pdl_trigger(); pdl_wait();
  __shared__ float red[8];
  const uint32_t K = pc.u0, y = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = blockIdx.x * 8 + warp;
  const float* X = ptr<const float>(pc.a[4]) + (size_t)y * K; const float* G = ptr<const float>(pc.a[5]);
  float v = g < K / 32 ? X[g * 32 + lane] : 0.f;
  if (G) {
    float ss = 0;
    for (uint32_t i = threadIdx.x * 4; i < K; i += 1024) { const float4 a = *(const float4*)(X + i); ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w; }
    ss = warp_sum(ss); if (lane == 0) red[warp] = ss;
    __syncthreads();
    float t = 0;
#pragma unroll
    for (int w = 0; w < 8; w++) t += red[w];
    if (g < K / 32) v *= rsqrtf(t / K + pc.f0) * G[g * 32 + lane];
  }
  if (g >= K / 32) return;
  if (pc.a[6]) {  // a6: second input, v = silu(v) * u (u3 bit 0: gelu; u3 >> 1: u's row stride, 0: K), as k_quant_rows
    const uint32_t us = pc.u3 >> 1 ? pc.u3 >> 1 : K; const float u = ptr<const float>(pc.a[6])[(size_t)y * us + g * 32 + lane];
    v = ((pc.u3 & 1) ? 0.5f * v * (1.f + tanhf(fminf(fmaxf(0.7978845608028654f * (v + 0.044715f * v * v * v), -15.f), 15.f))) : v / (1.f + expf(-v))) * u;
  }
  if (pc.a[8]) ptr<float>(pc.a[8])[(size_t)y * K + g * 32 + lane] = v;  // a8: also the float rows
  quant32(v, lane, ptr<int8_t>(pc.a[0]) + (size_t)y * K, ptr<float>(pc.a[1]) + (size_t)y * (K / 32), ptr<float>(pc.a[2]) + (size_t)y * (K / 16), g * 32 + lane,
          pc.a[3] ? ptr<float>(pc.a[3]) + (size_t)y * (K / 32) : nullptr);  // a3: x32 too
}

// Prefill rows: one 256-thread block per row, same output as k_quant. a4 in [T][K], a5 norm weight (0: none),
// a6 second input [T][K] (v = silu(x) * u), a0 x8, a1 d, a2 xs16; u0 K, u1 T, f0 eps. Loads are unrolled 8 deep (latency).
static __global__ void __launch_bounds__(256) k_quant_rows(PC pc) {
  pdl_trigger(); pdl_wait();
  const uint32_t K = pc.u0, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, y = blockIdx.x;
  float* X = ptr<float>(pc.a[4]) + (size_t)y * K; const float* G = ptr<float>(pc.a[5]);
  if (pc.u2) {  // u2 split-K partials of the GEMM that wrote X (at a8, [u2][T][K]): X += them first
    for (uint32_t i = threadIdx.x * 4; i < K; i += 1024) {
      float4 v = *(float4*)(X + i);
      for (uint32_t z = 0; z < pc.u2; z++) { float4 p = *(const float4*)(ptr<float>(pc.a[8]) + ((size_t)z * pc.u1 + y) * K + i); v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w; }
      *(float4*)(X + i) = v;
    }
    __syncthreads();
  }
  // u3 bit 0: gelu(x) * u (tanh form, as ggml) instead of silu; u3 >> 1: u's row stride in floats (0: K; Gemma's per-layer input slices)
  const bool gelu = pc.u3 & 1; const uint32_t us = pc.u3 >> 1 ? pc.u3 >> 1 : K;
  const float* U = pc.a[6] ? ptr<float>(pc.a[6]) + (size_t)y * us : nullptr;
  __shared__ float red[8];
  float sc = 1.f;
  if (G) {
    float ss = 0;
    for (uint32_t i = threadIdx.x * 4; i < K; i += 1024) { float4 v = *(const float4*)(X + i); ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }
    ss = warp_sum(ss); if (lane == 0) red[warp] = ss;
    __syncthreads();
    float t = 0; for (int w = 0; w < 8; w++) t += red[w];
    sc = rsqrtf(t / K + pc.f0);
  }
  int8_t* x8 = ptr<int8_t>(pc.a[0]) + (size_t)y * K; float* xd = ptr<float>(pc.a[1]) + (size_t)y * (K / 32); float* xs = ptr<float>(pc.a[2]) + (size_t)y * (K / 16);
  for (uint32_t g0 = warp; g0 < K / 32; g0 += 8 * 8) {
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      uint32_t g = g0 + 8 * j, i = g * 32 + lane; v[j] = 0;
      if (g < K / 32) {
        v[j] = X[i]; if (G) v[j] *= sc * G[i];
        if (U) v[j] = (gelu ? 0.5f * v[j] * (1.f + tanhf(fminf(fmaxf(0.7978845608028654f * (v[j] + 0.044715f * v[j] * v[j] * v[j]), -15.f), 15.f))) : v[j] / (1.f + expf(-v[j]))) * U[i];
      }
    }
    if (!pc.u2 && pc.a[8])  // a8 (no split-K partials): also the float rows (the final norm's output: the MTP drafter's input)
#pragma unroll
      for (int j = 0; j < 8; j++) { uint32_t g = g0 + 8 * j; if (g < K / 32) ptr<float>(pc.a[8])[(size_t)y * K + g * 32 + lane] = v[j]; }
#pragma unroll
    for (int j = 0; j < 8; j++) { uint32_t g = g0 + 8 * j; if (g < K / 32) quant32(v[j], lane, x8, xd, xs, g * 32 + lane); }
  }
  if (pc.a[3]) {  // scale * sum per 32 (the GEMM's Q4_K min term) from the per-16 sums just written
    __syncthreads();
    float* x32 = ptr<float>(pc.a[3]) + (size_t)y * (K / 32);
    for (uint32_t j = threadIdx.x; j < K / 32; j += 256) x32[j] = xs[2 * j] + xs[2 * j + 1];
  }
}

// ---- decode matvec: out = W x for one token, int8 x (k_quant) + dp4a ----
// MODE 0: out = W x; 1: out += W x; 2: out = silu(W x) * (W2 x). a4 x8, a5 xd, a8 xs16, a6 out, u0 rows.
// Q4_K: a0 qs, a1 headers; second matrix a2 / a3. Q6_K: a0 units, a1 scales, a2 d; second matrix at byte offset u1 of each.
// Each warp does R rows: a "unit" is 16 B of Q4_K qs (32 weights) or one 48 B Q6_K unit (64 weights); lane = unit. All of
// a lane's weight loads go out before the PDL wait, the activations are read after it, with plain loads:
// never __ldg (ld.global.nc): that path is only valid for data that does not change while the kernel exists, and with PDL
// this kernel exists while k_quant writes x8 (seen as wrong logits). griddepcontrol.wait makes plain loads see the writes.
// Q3_K: unit = 48 B (hmask, qs of half 0, qs of half 1: 128 weights) + 16 B header; Q1_0: unit = one block (16 B of bits,
// 128 weights) + f16 d; Q2_0: unit = one block (16 B, 64 weights) + f16 d.
__host__ __device__ constexpr int mv_units(int ty) { return ty == GGML_Q4_K || ty == GGML_Q4_0 || ty == GGML_Q8_0 ? 8 : ty == GGML_Q6_K ? 4 : ty == GGML_Q3_K ? 2 : ty == GGML_Q1_0 ? 2 : 4; }  // units per 256 weights
__host__ __device__ constexpr int mv_loads(int ty) { return ty == GGML_Q4_K || ty == GGML_Q8_0 ? 2 : ty == GGML_Q6_K || ty == GGML_Q3_K ? 4 : 1; }   // uint4 loads per unit
// Weight loads of one unit (u-th unit of a row; blk = 256-block index of row, U units per 256).
template <int TY>
__device__ __forceinline__ void lowbit_load(uint4* w, uint16_t& dd, uint64_t q, uint64_t h, size_t row, uint32_t NB, int u, bool ca = false) {
  if constexpr (TY == GGML_Q3_K) {
    const size_t blk = row * NB + u / 2; const uint4* Q = ptr<const uint4>(q) + (blk * 2 + u % 2) * 3;
    w[0] = __ldcs(Q); w[1] = __ldcs(Q + 1); w[2] = __ldcs(Q + 2); w[3] = __ldg(ptr<const uint4>(h) + blk);
  } else if constexpr (TY == GGML_Q8_0) {  // a block = 32 int8 (two uint4) + f16 d
    const size_t b = row * NB * mv_units(TY) + u; w[0] = __ldcs(ptr<const uint4>(q) + 2 * b); w[1] = __ldcs(ptr<const uint4>(q) + 2 * b + 1); dd = __ldg(ptr<const uint16_t>(h) + b);
  } else {
    const size_t b = row * NB * mv_units(TY) + u; w[0] = ca ? __ldca(ptr<const uint4>(q) + b) : __ldcs(ptr<const uint4>(q) + b); dd = __ldg(ptr<const uint16_t>(h) + b);
  }
}
// sum over the unit's weights of w * x (x: int8 x8 + per-32 scale xd + per-16 d*sum xs, indexed by absolute position)
template <int TY>
__device__ __forceinline__ float lowbit_dot(const uint4* w, uint16_t dd, int b, int ui, const int8_t* x8, const float* xd, const float* xs) {
  if constexpr (TY == GGML_Q3_K) {  // w = d (sc - 32) (q3 - 4), q3 = 2 low bits | hmask bit << 2; group (n, j) = 16 positions
    const uint4 A = w[0], B = w[1], C = w[2], h = w[3]; float tot = 0;
#pragma unroll
    for (int n = 0; n < 2; n++)
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int p = b * 256 + 128 * n + 32 * j + 16 * ui; const int4 xv = *(const int4*)(x8 + p); int iq = 0;
#pragma unroll
        for (int c = 0; c < 4; c++) iq = __dp4a((int)(((wd(n ? C : B, c) >> (2 * j)) & 0x03030303) | (((wd(A, c) >> (4 * n + j)) & 0x01010101) << 2)), i4(xv, c), iq);
        tot += q3scale(h, 8 * n + 2 * j + ui) * (xd[p / 32] * iq - 4.f * xs[p / 16]);
      }
    return h2f(h.x & 0xFFFF) * tot;
  } else if constexpr (TY == GGML_Q1_0) {  // w = d (2 bit - 1), 128 positions; repacked: byte i, bit k of word c = position 32c + 4k + i
    const uint4 q = w[0]; float t = 0;
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const int p = b * 256 + 128 * ui + 32 * c; const int4 x0 = *(const int4*)(x8 + p), x1 = *(const int4*)(x8 + p + 16); int s1 = 0;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        s1 = __dp4a((int)((wd(q, c) >> k) & 0x01010101u), i4(x0, k), s1);
        s1 = __dp4a((int)((wd(q, c) >> (k + 4)) & 0x01010101u), i4(x1, k), s1);
      }
      t += 2.f * xd[p / 32] * s1 - (xs[p / 16] + xs[p / 16 + 1]);
    }
    return h2f(dd) * t;
  } else if constexpr (TY == GGML_Q8_0) {  // w = d q, 32 positions
    const int p = b * 256 + 32 * ui; const int4 x0 = *(const int4*)(x8 + p), x1 = *(const int4*)(x8 + p + 16); int s1 = 0;
#pragma unroll
    for (int c = 0; c < 4; c++) { s1 = __dp4a((int)wd(w[0], c), i4(x0, c), s1); s1 = __dp4a((int)wd(w[1], c), i4(x1, c), s1); }
    return h2f(dd) * xd[p / 32] * s1;
  } else if constexpr (TY == GGML_Q4_0) {  // w = d (q - 8), 32 positions (GGUF layout: byte j = positions j (low), j + 16 (high))
    const uint4 q = w[0]; const int p = b * 256 + 32 * ui;
    const int4 x0 = *(const int4*)(x8 + p), x1 = *(const int4*)(x8 + p + 16); int s1 = 0;
#pragma unroll
    for (int c = 0; c < 4; c++) { s1 = __dp4a((int)(wd(q, c) & 0x0F0F0F0Fu), i4(x0, c), s1); s1 = __dp4a((int)((wd(q, c) >> 4) & 0x0F0F0F0Fu), i4(x1, c), s1); }
    return h2f(dd) * (xd[p / 32] * s1 - 8.f * (xs[p / 16] + xs[p / 16 + 1]));
  } else {  // Q2_0: w = d (q - 1), 64 positions; repacked: byte i, pair k of word c = position 16c + 4k + i
    const uint4 q = w[0]; float t = 0;
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const int p = b * 256 + 64 * ui + 16 * c; const int4 xv = *(const int4*)(x8 + p); int s1 = 0;
#pragma unroll
      for (int k = 0; k < 4; k++) s1 = __dp4a((int)((wd(q, c) >> (2 * k)) & 0x03030303), i4(xv, k), s1);
      t += xd[p / 32] * s1 - xs[p / 16];
    }
    return h2f(dd) * t;
  }
}
__host__ __device__ constexpr int mv_rows(int ty, int K, int nm) {  // rows per warp: >= 64 units per warp, <= 24 loads per lane
  // low-bit rows are short: more rows per warp, so the block's copy of x (K bytes + scales) serves more weight bytes
  const bool low = ty == GGML_Q1_0 || ty == GGML_Q2_0;
  int tu = (ty == GGML_Q1_0 ? (K / 256 * mv_units(ty) + 31) / 32 * 32 : K / 256 * mv_units(ty)) * nm, r = 1;  // Q1_0: padded as in k_mv
  // low: >= 256 units per warp; Q1_0 also >= 4 row-matrices (the block's copy of x then serves >= ~3x its bytes in weights; measured)
  if (low) while (r < 8 && (r * tu < 256 || (ty == GGML_Q1_0 && r * nm < 4))) r *= 2;
  else while (r < 4 && r * tu < 64) r *= 2;
  while (r > 1 && (r * tu + 31) / 32 * mv_loads(ty) > 24) r /= 2;
  return r;
}

// MC: the multi-column form (Q1_0 exact / multi passes, u2 columns); MC false compiles to the plain decode kernel. Without
// FMA contraction (mvk is built with -fmad=false) both forms round every column alike.
template <int TY, int MODE, int K, int MV_WARPS, bool MC = false>
__global__ void __launch_bounds__(32 * MV_WARPS) k_mv(PC pc) {
  constexpr int NB = K / 256, U = mv_units(TY), TU = NB * U, NM = MODE >= 2 ? 2 : 1, LD = mv_loads(TY);
  // TP (Q1_0): a row's units padded to whole warps, so a lane holds the same units of every row and its x loads are
  // shared by all of them (at K = 5120 / 6144 / 17408 lanes straddled rows: x re-read per row, half speed)
  constexpr bool PAD = TY == GGML_Q1_0;  // Q2_0 measured slower this way (Ternary-Bonsai-8B -1.3%)
  // MC (Q1_0 only): the decode kernel itself, once per column; columns after the first reload the block's weights
  // (cached: L1 / L2 hits), so registers stay as in decode (kept across columns they spilled) and so does the rounding.
  // (Was one row per warp, the weights kept in registers: slower per column than separate decode steps.)
  constexpr int TP = PAD ? (TU + 31) / 32 * 32 : TU, R = mv_rows(TY, K, NM), NT = NM * R * TP, IT = (NT + 31) / 32;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const uint32_t rows = pc.u0, rg = blockIdx.x * MV_WARPS + warp;
  pdl_trigger();
  const bool active = rg * R < rows;
  uint4 w[IT][LD]; uint16_t dd[IT];
#pragma unroll
  for (int i = 0; i < IT; i++) {
    int t = lane + 32 * i, m = t / (R * TP), r = (t / TP) % R, u = t % TP; if (t >= NT || u >= TU || !active) continue;
    size_t blk = (size_t)min(rg * R + r, rows - 1) * NB + u / U;
    if constexpr (TY == GGML_Q3_K || TY == GGML_Q1_0 || TY == GGML_Q2_0 || TY == GGML_Q4_0 || TY == GGML_Q8_0) { lowbit_load<TY>(w[i], dd[i], m ? pc.a[2] : pc.a[0], m ? pc.a[3] : pc.a[1], min(rg * R + r, rows - 1), NB, u, MC); continue; }
    if (TY == GGML_Q4_K) {
      const uint4* Q = ptr<const uint4>(m ? pc.a[2] : pc.a[0]); const uint4* H = ptr<const uint4>(m ? pc.a[3] : pc.a[1]);
      w[i][0] = __ldcs(Q + blk * 8 + u % U); w[i][1] = __ldg(H + blk);
    } else {
      uint64_t off = m ? pc.u1 : 0; const uint4* Q = ptr<const uint4>(pc.a[0] + off) + (blk * 4 + u % U) * 3;
      w[i][0] = __ldcs(Q); w[i][1] = __ldcs(Q + 1); w[i][2] = __ldcs(Q + 2);
      w[i][3] = __ldg(ptr<const uint4>(pc.a[1] + off) + blk); dd[i] = __ldg(ptr<const uint16_t>(pc.a[2] + off) + blk);
    }
  }
  pdl_wait();
  // the block's copy of x (int8 + scales): coalesced plain loads once, then shared-memory reads in the math
  __shared__ __align__(16) int8_t x8[K]; __shared__ float xd[K / 32], xs[K / 16];
  // u2 columns (exact / multi passes; 0 or 1: decode): x of column c at a4 + c K, a5 + c K/32 floats, a8 + c K/16 floats,
  // out at a6 + c u3 floats. The weights stay in registers; each column runs the decode math, so it rounds the same.
  const uint32_t ncol = MC && pc.u2 > 1 ? pc.u2 : 1;
#pragma unroll 1  // kept rolled: unrolled, the compiler mixed up the columns' x (Q2_0: wrong columns 1..)
  for (uint32_t col = 0; col < ncol; col++) {
  if (col) __syncthreads();  // the previous column's reads of x are done
  if constexpr (MC) if (col && active) {  // the weights again (L1 / L2), so they need not stay in registers across columns
#pragma unroll
    for (int i = 0; i < IT; i++) {
      int t = lane + 32 * i, m = t / (R * TP), r = (t / TP) % R, u = t % TP; if (t >= NT || u >= TU) continue;
      lowbit_load<TY>(w[i], dd[i], m ? pc.a[2] : pc.a[0], m ? pc.a[3] : pc.a[1], min(rg * R + r, rows - 1), NB, u, true);
    }
  }
  {
    const int4* g8 = ptr<const int4>(pc.a[4] + (uint64_t)col * K); const float* gd = ptr<const float>(pc.a[5]) + (size_t)col * (K / 32);
    const float* gs = ptr<const float>(pc.a[8]) + (size_t)col * (K / 16);
    for (int i = threadIdx.x; i < K / 16; i += 32 * MV_WARPS) ((int4*)x8)[i] = g8[i];
    for (int i = threadIdx.x; i < K / 32; i += 32 * MV_WARPS) xd[i] = gd[i];
    for (int i = threadIdx.x; i < K / 16; i += 32 * MV_WARPS) xs[i] = gs[i];
  }
  __syncthreads();
  if (!active) continue;
  float acc[NM * R];
#pragma unroll
  for (int a = 0; a < NM * R; a++) acc[a] = 0;
  if constexpr (PAD) {  // unit slot j outside, rows inside: the x loads of a slot are shared by all NM * R rows
#pragma unroll
    for (int j = 0; j < TP / 32; j++) {
      const int u = lane + 32 * j; if (u >= TU) continue;
#pragma unroll
      for (int a = 0; a < NM * R; a++) acc[a] += lowbit_dot<TY>(w[a * (TP / 32) + j], dd[a * (TP / 32) + j], u / U, u % U, x8, xd, xs);
    }
  } else
#pragma unroll
  for (int i = 0; i < IT; i++) {
    int t = lane + 32 * i, m = t / (R * TP), r = (t / TP) % R, u = t % TP, b = u / U, ui = u % U; if (t >= NT || u >= TU) continue;
    float v;
    if constexpr (TY == GGML_Q3_K || TY == GGML_Q1_0 || TY == GGML_Q2_0 || TY == GGML_Q4_0 || TY == GGML_Q8_0) v = lowbit_dot<TY>(w[i], dd[i], b, ui, x8, xd, xs);
    else if (TY == GGML_Q4_K) {
      int j = ui >> 1, base = b * 256 + 64 * j + 16 * (ui & 1);
      const uint4 h = w[i][1], q = w[i][0];
      int s0, m0, s1, m1; scale_min_r(h, 2 * j, s0, m0); scale_min_r(h, 2 * j + 1, s1, m1);
      const int4 xl = *(const int4*)(x8 + base), xh = *(const int4*)(x8 + base + 32);
      int dl = 0, dh = 0;
#pragma unroll
      for (int k = 0; k < 4; k++) { dl = __dp4a((int)(wd(q, k) & 0x0F0F0F0F), i4(xl, k), dl); dh = __dp4a((int)((wd(q, k) >> 4) & 0x0F0F0F0F), i4(xh, k), dh); }
      float d = h2f(h.x & 0xFFFF), dm = h2f(h.x >> 16);
      v = d * (s0 * xd[base / 32] * dl + s1 * xd[base / 32 + 1] * dh) - dm * (m0 * xs[base / 16] + m1 * xs[base / 16 + 2]);
    } else {
      int n = ui >> 1, lh = ui & 1, base = b * 256 + 128 * n + 16 * lh;
      const uint4 A = w[i][0], B = w[i][1], C = w[i][2], S = w[i][3];
      float tot = 0;
#pragma unroll
      for (int g = 0; g < 4; g++) {
        const uint4 src = (g & 1) ? B : A; int p = base + 32 * g;
        const int4 xv = *(const int4*)(x8 + p);
        int iq = 0;
#pragma unroll
        for (int k = 0; k < 4; k++) iq = __dp4a((int)(((g < 2 ? wd(src, k) : wd(src, k) >> 4) & 0x0F0F0F0F) | (((wd(C, k) >> (2 * g)) & 0x03030303) << 4)), i4(xv, k), iq);
        tot += (int8_t)bt(S, 8 * n + lh + 2 * g) * (xd[p / 32] * iq - 32.f * xs[p / 16]);
      }
      v = h2f(dd[i]) * tot;
    }
#pragma unroll
    for (int a = 0; a < NM * R; a++) if (a == m * R + r) acc[a] += v;
  }
  float* O = ptr<float>(pc.a[6]) + (size_t)col * pc.u3;
#pragma unroll
  for (int r = 0; r < R; r++) {
    float v = warp_sum(acc[r]);
    if (MODE == 2) { float u2 = warp_sum(acc[R + r]); v = v / (1.f + expf(-v)) * u2; }
    if (MODE == 3) { float u2 = warp_sum(acc[R + r]); v = 0.5f * v * (1.f + tanhf(fminf(fmaxf(0.7978845608028654f * (v + 0.044715f * v * v * v), -15.f), 15.f))) * u2; }  // Gemma: gelu(W x) * (W2 x)
    uint32_t row = rg * R + r;
    if (lane == 0 && row < rows) O[row] = MODE == 1 ? O[row] + v : v;
  }
  }
}

// ---- batched matvec (verify passes): up to MVB_NC token columns per weight read ----
// Same weights / modes / prefetch as k_mv, one row per warp; x read from global (L1/L2) per column: a4 x8 [nc][K],
// a5 xd [nc][K/32], a8 xs16 [nc][K/16] (k_quant_rows output); out a6 [nc][u3]; u2 = nc (1..MVB_NC).
constexpr int MVB_NC = 8;
// XM (exact passes): a lane takes the same units of a row as in k_mv (whose warps hold R rows: row r of matrix m starts at
// lane ((m R + r) TP) % 32), in the same order, so each column rounds exactly as the decode matvec. Otherwise units start
// at lane 0 of each matrix's row (faster where rows straddle lanes in k_mv).
template <int TY, int MODE, int K, int MV_WARPS, bool XM = true>
__global__ void __launch_bounds__(32 * MV_WARPS) k_mvb(PC pc) {
  constexpr int NB = K / 256, U = mv_units(TY), TU = NB * U, NM = MODE >= 2 ? 2 : 1, LD = mv_loads(TY);
  constexpr int TP = TY == GGML_Q1_0 ? (TU + 31) / 32 * 32 : TU, R = mv_rows(TY, K, NM), IU = (TU + 31) / 32, IT = XM ? NM * IU : (NM * TU + 31) / 32;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const uint32_t rows = pc.u0, row = blockIdx.x * MV_WARPS + warp, nc = pc.u2, ldo = pc.u3;
  pdl_trigger();
  const bool active = row < rows;
  uint4 w[IT][LD]; uint16_t dd[IT];
  auto mat = [&](int i) { return XM ? i / IU : (lane + 32 * i) / TU; };  // matrix of a lane's i-th unit, and the unit
  auto unit = [&](int i) { return XM ? ((lane - (int)(((i / IU * R + row % R) * TP) & 31)) & 31) + 32 * (i % IU) : (lane + 32 * i) % TU + (lane + 32 * i >= NM * TU ? TU : 0); };
#pragma unroll
  for (int i = 0; i < IT; i++) {
    const int m = mat(i), u = unit(i); if (u >= TU || !active) continue;
    size_t blk = (size_t)row * NB + u / U;
    if constexpr (TY == GGML_Q3_K || TY == GGML_Q1_0 || TY == GGML_Q2_0 || TY == GGML_Q4_0 || TY == GGML_Q8_0) { lowbit_load<TY>(w[i], dd[i], m ? pc.a[2] : pc.a[0], m ? pc.a[3] : pc.a[1], row, NB, u); continue; }
    if (TY == GGML_Q4_K) {
      const uint4* Q = ptr<const uint4>(m ? pc.a[2] : pc.a[0]); const uint4* H = ptr<const uint4>(m ? pc.a[3] : pc.a[1]);
      w[i][0] = __ldcs(Q + blk * 8 + u % U); w[i][1] = __ldg(H + blk);
    } else {
      uint64_t off = m ? pc.u1 : 0; const uint4* Q = ptr<const uint4>(pc.a[0] + off) + (blk * 4 + u % U) * 3;
      w[i][0] = __ldcs(Q); w[i][1] = __ldcs(Q + 1); w[i][2] = __ldcs(Q + 2);
      w[i][3] = __ldg(ptr<const uint4>(pc.a[1] + off) + blk); dd[i] = __ldg(ptr<const uint16_t>(pc.a[2] + off) + blk);
    }
  }
  pdl_wait();
  if (!active) return;
  const int8_t* X8 = ptr<const int8_t>(pc.a[4]); const float* XD = ptr<const float>(pc.a[5]); const float* XS = ptr<const float>(pc.a[8]);
  float acc[MVB_NC][NM];
#pragma unroll
  for (int c = 0; c < MVB_NC; c++) for (int a = 0; a < NM; a++) acc[c][a] = 0;
#pragma unroll
  for (int i = 0; i < IT; i++) {
    const int m = mat(i), u = unit(i); if (u >= TU) continue;
    const int b = u / U, ui = u % U;
    if constexpr (TY == GGML_Q3_K || TY == GGML_Q1_0 || TY == GGML_Q2_0 || TY == GGML_Q4_0 || TY == GGML_Q8_0) {
#pragma unroll
      for (int c = 0; c < MVB_NC; c++) {
        if (c >= nc) break;
        const float v = lowbit_dot<TY>(w[i], dd[i], b, ui, X8 + (size_t)c * K, XD + (size_t)c * (K / 32), XS + (size_t)c * (K / 16));
        if (m) acc[c][NM - 1] += v; else acc[c][0] += v;
      }
    } else if (TY == GGML_Q4_K) {
      int j = ui >> 1, base = b * 256 + 64 * j + 16 * (ui & 1);
      const uint4 h = w[i][1], q = w[i][0];
      int s0, m0, s1, m1; scale_min_r(h, 2 * j, s0, m0); scale_min_r(h, 2 * j + 1, s1, m1);
      const float d = h2f(h.x & 0xFFFF), dm = h2f(h.x >> 16);
#pragma unroll
      for (int c = 0; c < MVB_NC; c++) {
        if (c >= nc) break;
        const int4 xl = *(const int4*)(X8 + (size_t)c * K + base), xh = *(const int4*)(X8 + (size_t)c * K + base + 32);
        int dl = 0, dh = 0;
#pragma unroll
        for (int k = 0; k < 4; k++) { dl = __dp4a((int)(wd(q, k) & 0x0F0F0F0F), i4(xl, k), dl); dh = __dp4a((int)((wd(q, k) >> 4) & 0x0F0F0F0F), i4(xh, k), dh); }
        const float* xd = XD + (size_t)c * (K / 32); const float* xs = XS + (size_t)c * (K / 16);
        const float v = d * (s0 * xd[base / 32] * dl + s1 * xd[base / 32 + 1] * dh) - dm * (m0 * xs[base / 16] + m1 * xs[base / 16 + 2]);
        if (m) acc[c][NM - 1] += v; else acc[c][0] += v;
      }
    } else {
      int n = ui >> 1, lh = ui & 1, base = b * 256 + 128 * n + 16 * lh;
      const uint4 A = w[i][0], B = w[i][1], C = w[i][2], S = w[i][3];
      uint32_t wq[4][4]; int sc[4];  // weights of the 4 groups as int8 lanes (q - 32 folded into the x-sum term below)
#pragma unroll
      for (int g = 0; g < 4; g++) {
        const uint4 src = (g & 1) ? B : A;
#pragma unroll
        for (int k = 0; k < 4; k++) wq[g][k] = ((g < 2 ? wd(src, k) : wd(src, k) >> 4) & 0x0F0F0F0F) | (((wd(C, k) >> (2 * g)) & 0x03030303) << 4);
        sc[g] = (int8_t)bt(S, 8 * n + lh + 2 * g);
      }
      const float dv = h2f(dd[i]);
#pragma unroll
      for (int c = 0; c < MVB_NC; c++) {
        if (c >= nc) break;
        const float* xd = XD + (size_t)c * (K / 32); const float* xs = XS + (size_t)c * (K / 16);
        float tot = 0;
#pragma unroll
        for (int g = 0; g < 4; g++) {
          const int p = base + 32 * g; const int4 xv = *(const int4*)(X8 + (size_t)c * K + p);
          int iq = 0;
#pragma unroll
          for (int k = 0; k < 4; k++) iq = __dp4a((int)wq[g][k], i4(xv, k), iq);
          tot += sc[g] * (xd[p / 32] * iq - 32.f * xs[p / 16]);
        }
        if (m) acc[c][NM - 1] += dv * tot; else acc[c][0] += dv * tot;
      }
    }
  }
  float* O = ptr<float>(pc.a[6]);
#pragma unroll
  for (int c = 0; c < MVB_NC; c++) {
    if (c >= nc) break;
    float v = warp_sum(acc[c][0]);
    if (MODE == 2) { float u2 = warp_sum(acc[c][NM - 1]); v = v / (1.f + expf(-v)) * u2; }
    if (MODE == 3) { float u2 = warp_sum(acc[c][NM - 1]); v = 0.5f * v * (1.f + tanhf(fminf(fmaxf(0.7978845608028654f * (v + 0.044715f * v * v * v), -15.f), 15.f))) * u2; }
    if (lane == 0) { float* o = O + (size_t)c * ldo + row; *o = MODE == 1 ? *o + v : v; }
  }
}

// ---- Q1_0 batched matvec (verify passes, several sequences): up to MVB_NC columns per weight read ----
// k_mvb re-reads a unit's 128 x bytes per column from L1 for 16 weight bytes (and lanes at a 128-byte stride conflict on
// banks): ~20 ms per column on Bonsai-27B. Here, as in k_mv, a lane holds the same units of R rows (x loads shared by
// them), and x comes from shared memory one slot of 32 units (4096 positions) at a time, for all columns: 16-byte groups
// rotated by unit (conflict-free), xd and the pair sums of xs as one float4 per unit. Same inputs / outputs as k_mvb.
constexpr int MVB1_R = 2;
template <int MODE, int K>
__global__ void __launch_bounds__(256) k_mvb_q1(PC pc) {
  constexpr int TU = K / 128, J = (TU + 31) / 32, NM = MODE == 2 ? 2 : 1, R = MVB1_R, A = NM * R;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const uint32_t rows = pc.u0, rg = blockIdx.x * 8 + warp, nc = pc.u2, ldo = pc.u3;
  pdl_trigger();
  uint4 w[A][J]; uint16_t dd[A][J];
#pragma unroll
  for (int a = 0; a < A; a++)
#pragma unroll
    for (int j = 0; j < J; j++) {
      const int u = lane + 32 * j; const uint32_t row = min(rg * R + a % R, rows - 1);
      if (u >= TU) continue;
      const size_t b = (size_t)row * TU + u;
      w[a][j] = __ldcs(ptr<const uint4>(a >= R ? pc.a[2] : pc.a[0]) + b); dd[a][j] = __ldg(ptr<const uint16_t>(a >= R ? pc.a[3] : pc.a[1]) + b);
    }
  pdl_wait();
  __shared__ int4 sx[MVB_NC][32 * 8]; __shared__ float4 sd[MVB_NC][32], ss[MVB_NC][32];
  const int8_t* X8 = ptr<const int8_t>(pc.a[4]); const float* XD = ptr<const float>(pc.a[5]); const float* XS = ptr<const float>(pc.a[8]);
  float acc[MVB_NC][A];
#pragma unroll
  for (int c = 0; c < MVB_NC; c++)
#pragma unroll
    for (int a = 0; a < A; a++) acc[c][a] = 0;
#pragma unroll
  for (int j = 0; j < J; j++) {
    const int units = min(32, TU - 32 * j);
    if (j) __syncthreads();
    for (int i = threadIdx.x; i < (int)nc * units * 8; i += 256) {  // x8: column c, unit ul, group g -> slot ul * 8 + (g + ul) % 8
      const int c = i / (units * 8), ul = (i / 8) % units, g = i % 8;
      sx[c][ul * 8 + ((g + ul) & 7)] = *(const int4*)(X8 + (size_t)c * K + (size_t)(32 * j + ul) * 128 + 16 * g);
    }
    for (int i = threadIdx.x; i < (int)nc * units; i += 256) {
      const int c = i / units, ul = i % units, u = 32 * j + ul;
      sd[c][ul] = *(const float4*)(XD + (size_t)c * (K / 32) + 4 * u);
      const float4 s0 = *(const float4*)(XS + (size_t)c * (K / 16) + 8 * u), s1 = *(const float4*)(XS + (size_t)c * (K / 16) + 8 * u + 4);
      ss[c][ul] = make_float4(s0.x + s0.y, s0.z + s0.w, s1.x + s1.y, s1.z + s1.w);
    }
    __syncthreads();
    if (lane >= units) continue;
#pragma unroll
    for (int c = 0; c < MVB_NC; c++) {
      if (c >= (int)nc) break;
      int4 x[8];
#pragma unroll
      for (int g = 0; g < 8; g++) x[g] = sx[c][lane * 8 + ((g + lane) & 7)];
      const float4 xd = sd[c][lane], xs = ss[c][lane];
      const float xdv[4] = {xd.x, xd.y, xd.z, xd.w}, xsv[4] = {xs.x, xs.y, xs.z, xs.w};
#pragma unroll
      for (int a = 0; a < A; a++) {
        const uint4 q = w[a][j]; float t = 0;
#pragma unroll
        for (int cc = 0; cc < 4; cc++) {
          int s1 = 0;
#pragma unroll
          for (int k = 0; k < 4; k++) {
            s1 = __dp4a((int)((wd(q, cc) >> k) & 0x01010101u), i4(x[2 * cc], k), s1);
            s1 = __dp4a((int)((wd(q, cc) >> (k + 4)) & 0x01010101u), i4(x[2 * cc + 1], k), s1);
          }
          t += 2.f * xdv[cc] * s1 - xsv[cc];
        }
        acc[c][a] += h2f(dd[a][j]) * t;
      }
    }
  }
  float* O = ptr<float>(pc.a[6]);
#pragma unroll
  for (int c = 0; c < MVB_NC; c++) {
    if (c >= (int)nc) break;
#pragma unroll
    for (int r = 0; r < R; r++) {
      float v = warp_sum(acc[c][r]);
      if (MODE == 2) { float u2 = warp_sum(acc[c][R + r]); v = v / (1.f + expf(-v)) * u2; }
      const uint32_t row = rg * R + r;
      if (lane == 0 && row < rows) { float* o = O + (size_t)c * ldo + row; *o = MODE == 1 ? *o + v : v; }
    }
  }
}

// ---- QK norm + RoPE + KV store (f16 KV) ----
// Block h: [0, NH) query heads, [NH, NH+NKV) key heads (optional RMSNorm, then RoPE), [NH+NKV, NH+2NKV) value heads (copied).
// a0 q, a1 k, a2 v, a3 q_norm w, a4 k_norm w, a5 K cache, a6 V cache (this layer: [kvh][ctx][HD] halves), a8 rope freq per pair.
// u0 max ctx, u1 NH, u2 NKV, u3 flags (1 NEOX, 2 QK norm); f0 eps, f1 rope magnitude. Block y = row (position state[1] + y).
// KV8: int8 [kvh][ctx][HD], then f16 scales [kvh][ctx][HD / 32] (absmax / 127 per 32 dims) right after the int8 block.
// All 32 lanes of a warp hold the 32 dims of one scale group (lane = dim % 32).
template <int HD, bool KV8>
__device__ __forceinline__ void kvstore(uint64_t base, uint32_t ctx, uint32_t nkvh, size_t row, uint32_t d, float y) {
  if (!KV8) { ptr<__half>(base)[row * HD + d] = __float2half(y); return; }
  float sc = warp_max(fabsf(y)) / 127.f;
  int q = __float2int_rn(y * (sc > 0 ? 1.f / sc : 0.f));
  uint32_t w = (uint32_t)(q & 0xFF) << (8 * (d & 3));
  w |= __shfl_xor_sync(~0u, w, 1); w |= __shfl_xor_sync(~0u, w, 2);
  if ((d & 3) == 0) ptr<uint32_t>(base)[row * (HD / 4) + d / 4] = w;
  if ((d & 31) == 0) ptr<__half>(base + (uint64_t)nkvh * ctx * HD)[row * (HD / 32) + d / 32] = __float2half(sc);
}

// k_qk_rope for few rows (decode, small multi / verify passes): one block per head and row (lower latency); rounds
// exactly as k_qk_rope
template <int HD, int NROT, int QS, bool KV8>
__global__ void __launch_bounds__(HD) k_qk_rope1(PC pc) {
  pdl_trigger(); pdl_wait();
  __shared__ float t[HD], red[HD / 32];
  const uint32_t h = blockIdx.x, d = threadIdx.x, tr = blockIdx.y, NH = pc.u1, NKV = pc.u2, ctx = pc.u0;  // ctx: pool cells
  const bool multi = pc.u3 & 4;  // u3 bit 2: rows of different sequences (row table); else slot u3 >> 8, positions state[1] + row
  const uint32_t pos = multi ? c_rt[3 * tr + 1] : ptr<uint32_t>(pc.a[7])[1] + tr, cl = kvcell(multi ? c_rt[3 * tr + 2] : (pc.u3 >> 8) & 0xFF, pos);
  if (h >= NH + NKV) {
    uint32_t kv = h - NH - NKV; float y = ptr<float>(pc.a[2])[(tr * NKV + kv) * HD + d];
    if (pc.u3 & 8) {  // u3 bit 3: RMS norm of V without weight (Gemma 4)
      float ss = warp_sum(y * y); if ((d & 31) == 0) red[d >> 5] = ss;
      __syncthreads();
      float tot = 0; for (int w = 0; w < HD / 32; w++) tot += red[w];
      y *= rsqrtf(tot / HD + pc.f0);
    }
    kvstore<HD, KV8>(pc.a[6], ctx, NKV, (size_t)kv * ctx + cl, d, y);
    return;
  }
  const bool isq = h < NH;
  float* src = ptr<float>(isq ? pc.a[0] : pc.a[1]);
  const size_t idx = isq ? ((size_t)tr * NH + h) * QS + d : ((size_t)tr * NKV + h - NH) * HD + d;
  float x = src[idx];
  if (pc.u3 & 2) {
    float ss = warp_sum(x * x); if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    float tot = 0; for (int w = 0; w < HD / 32; w++) tot += red[w];
    x *= rsqrtf(tot / HD + pc.f0) * ptr<float>(isq ? pc.a[3] : pc.a[4])[d];
  }
  t[d] = x;
  __syncthreads();
  const bool neox = pc.u3 & 1; constexpr uint32_t HR = NROT / 2;
  const uint32_t i = neox ? (d & (HR - 1)) : (d >> 1), partner = d < NROT ? (neox ? (d ^ HR) : (d ^ 1)) : d;
  const bool lo = neox ? (d & HR) == 0 : (d & 1) == 0;
  float theta = (float)pos * ptr<float>(pc.a[8])[min(i, HR - 1)];
  float f = theta * 0.15915494309189535f; float ang = (f - floorf(f)) * 6.283185307179586f;  // range-reduce first
  float c = cosf(ang) * pc.f1, s = sinf(ang) * pc.f1, o = t[partner];
  float y = d >= NROT ? x : lo ? __fsub_rn(__fmul_rn(x, c), __fmul_rn(o, s)) : __fadd_rn(__fmul_rn(o, s), __fmul_rn(x, c));  // no contraction: k_qk_rope rounds alike
  if (isq) src[idx] = y;
  else kvstore<HD, KV8>(pc.a[5], ctx, NKV, (size_t)(h - NH) * ctx + cl, d, y);
}

// q / k RMS norm (u3 bit 1) + RoPE (bit 0: neox) of one head per warp (8 per block: block x = heads 8x .. 8x + 7 of the
// u3 >> 16 heads: q heads, then k, then v), row blockIdx.y; k and v go to the cache (v: RMS norm without weight if
// bit 3, Gemma 4). Lane holds dims lane + 32 j. (Was one block per head and row, with a block barrier per norm.)
template <int HD, int NROT, int QS, bool KV8>
__global__ void __launch_bounds__(256) k_qk_rope(PC pc) {
  pdl_trigger(); pdl_wait();
  constexpr int E = HD / 32; constexpr uint32_t HR = NROT / 2;
  const uint32_t lane = threadIdx.x & 31, h = blockIdx.x * 8 + (threadIdx.x >> 5), tr = blockIdx.y, NH = pc.u1, NKV = pc.u2, ctx = pc.u0;  // ctx: pool cells
  if (h >= (pc.u3 >> 16 & 0xFF)) return;
  const bool multi = pc.u3 & 4;  // u3 bit 2: rows of different sequences (row table); else slot (u3 >> 8) & 0xFF, positions state[1] + row
  const uint32_t pos = multi ? c_rt[3 * tr + 1] : ptr<uint32_t>(pc.a[7])[1] + tr, cl = kvcell(multi ? c_rt[3 * tr + 2] : (pc.u3 >> 8) & 0xFF, pos);
  float x[E];
  if (h >= NH + NKV) {
    const uint32_t kv = h - NH - NKV; const float* V = ptr<const float>(pc.a[2]) + (size_t)(tr * NKV + kv) * HD;
  #pragma unroll
    for (int j = 0; j < E; j++) x[j] = V[lane + 32 * j];
    if (pc.u3 & 8) { float ss = 0;
#pragma unroll
      for (int j = 0; j < E; j++) ss += warp_sum(x[j] * x[j]);  // per 32 dims, then in order: as k_qk_rope1's block sum
      const float r = rsqrtf(ss / HD + pc.f0);
#pragma unroll
      for (int j = 0; j < E; j++) x[j] *= r; }
#pragma unroll
    for (int j = 0; j < E; j++) kvstore<HD, KV8>(pc.a[6], ctx, NKV, (size_t)kv * ctx + cl, lane + 32 * j, x[j]);
    return;
  }
  const bool isq = h < NH;
  float* src = ptr<float>(isq ? pc.a[0] : pc.a[1]) + (isq ? ((size_t)tr * NH + h) * QS : ((size_t)tr * NKV + h - NH) * HD);
#pragma unroll
  for (int j = 0; j < E; j++) x[j] = src[lane + 32 * j];
  if (pc.u3 & 2) {
    float ss = 0;
#pragma unroll
    for (int j = 0; j < E; j++) ss += warp_sum(x[j] * x[j]);  // per 32 dims, then in order: as k_qk_rope1's block sum
    const float r = rsqrtf(ss / HD + pc.f0); const float* w = ptr<const float>(isq ? pc.a[3] : pc.a[4]);
#pragma unroll
    for (int j = 0; j < E; j++) x[j] *= r * w[lane + 32 * j];
  }
  const bool neox = pc.u3 & 1;
  float o[E];  // the rotation partner of each dim (neox: d ^ HR, else d ^ 1)
#pragma unroll
  for (int j = 0; j < E; j++) {
    const float s1 = __shfl_xor_sync(~0u, x[j], 1);
    float sh = s1;
    if constexpr (HR < 32) sh = __shfl_xor_sync(~0u, x[j], HR);
    else sh = x[(j ^ (HR / 32)) % E];
    o[j] = neox ? sh : s1;
  }
#pragma unroll
  for (int j = 0; j < E; j++) {
    const uint32_t d = lane + 32 * j; float y = x[j];
    if (d < NROT) {
      const uint32_t i = neox ? (d & (HR - 1)) : (d >> 1); const bool lo = neox ? (d & HR) == 0 : (d & 1) == 0;
      const float theta = (float)pos * ptr<float>(pc.a[8])[min(i, HR - 1)];
      const float f = theta * 0.15915494309189535f, ang = (f - floorf(f)) * 6.283185307179586f;  // range-reduce first
      const float c = cosf(ang) * pc.f1, sn = sinf(ang) * pc.f1;
      y = lo ? __fsub_rn(__fmul_rn(x[j], c), __fmul_rn(o[j], sn)) : __fadd_rn(__fmul_rn(o[j], sn), __fmul_rn(x[j], c));  // as k_qk_rope1
    }
    if (isq) src[d] = y;
    else kvstore<HD, KV8>(pc.a[5], ctx, NKV, (size_t)(h - NH) * ctx + cl, d, y);
  }
}

// ---- flash-decoding attention, part 1 (head dim 128, f16 KV) ----
// Block = (split, KV head), serving its G query heads. a0 q [rows][NH][128], a1 K cache, a2 V cache, a3 partial O [rows][S][NH][128],
// a4 partial (max, sum) [rows][S][NH], u0 max ctx, u1 NH, u2 NKV, u3 max chunk (shared scores stride). Block y = row t, at
// position state[1] + a8 + t (a8: first row of this chunk of a prefill).
constexpr uint32_t SPLITS = 16, MINCH = 96;
// 8 dims (lane's slice i of a 128-dim row) as floats; KV8: int8 values, scale returned separately (applied per 8-dim piece)
template <bool KV8, int HD = 128>
__device__ __forceinline__ void kv8dims(uint64_t base, uint32_t ctx, uint32_t nkvh, size_t row, uint32_t i, float* f, float& sc) {
  if (!KV8) {
    uint4 k = ptr<const uint4>(base)[row * (HD / 8) + i]; const __half2* kh = (const __half2*)&k;
#pragma unroll
    for (int e = 0; e < 4; e++) { float2 t = __half22float2(kh[e]); f[2 * e] = t.x; f[2 * e + 1] = t.y; }
    sc = 1.f; return;
  }
  uint2 k = ptr<const uint2>(base)[row * (HD / 8) + i];
#pragma unroll
  for (int e = 0; e < 4; e++) { f[e] = (float)(int8_t)(k.x >> (8 * e)); f[4 + e] = (float)(int8_t)(k.y >> (8 * e)); }
  sc = __half2float(ptr<const __half>(base + (uint64_t)nkvh * ctx * HD)[row * (HD / 32) + i / 4]);
}

// HD 256 (Qwen3.5): 32 lanes per position; QS = q floats per head (2 HD: gated attention, [q | gate] per head). HD 512
// (Gemma 4 full layers): 32 lanes per position, two 8-dim pieces each. GEM (Gemma 4): no score scale (q and k are
// RMS-normed), f0 (bits) = sliding window (0: none), u3 bit 30: keys before the row's own position only (MTP drafter).
template <int G, bool KV8, int HD = 128, int QS = HD, bool GEM = false>
__global__ void __launch_bounds__(256) k_attn_split(PC pc) {
  pdl_trigger(); pdl_wait();
  constexpr int LP = HD / 8 > 32 ? 32 : HD / 8, NPC = HD / 8 / LP, PP = 256 / LP;  // lanes per position, 8-dim pieces per lane, positions in flight
  extern __shared__ float sc[];  // [G][u3]
  __shared__ float4 qv[G][HD / 4];
  // u3: max chunk (low 16 bits), slot (bits 16..23), bit 31: rows of different sequences (row table: position, slot)
  const uint32_t NH = pc.u1, NKV = pc.u2, ctx = pc.u0, MC = pc.u3 & 0xFFFF, tid = threadIdx.x;
  const uint32_t kvh = blockIdx.x % NKV, split = blockIdx.x / NKV, t = blockIdx.y; const bool multi = pc.u3 >> 31;
  const uint32_t sl = multi ? c_rt[3 * t + 2] : (pc.u3 >> 16) & 0xFF;
  const uint32_t nq = (multi ? c_rt[3 * t + 1] : ptr<uint32_t>(pc.a[7])[1] + (uint32_t)pc.a[8] + t) + 1;
  const uint32_t WIN = GEM ? __float_as_uint(pc.f0) : 0u, ps = WIN && nq > WIN ? nq - WIN : 0u, n = GEM && (pc.u3 >> 30 & 1) ? nq - 1 : nq;
  // Gemma: smaller chunks (a 512-position window spreads over all 16 splits instead of 6)
  const uint32_t chunk = min(max((n - ps + SPLITS - 1) / SPLITS, GEM ? 32u : MINCH), MC), p0 = ps + split * chunk, p1 = min(n, p0 + chunk);
  float* O = ptr<float>(pc.a[3]); float* ML = ptr<float>(pc.a[4]);
  const uint32_t S = gridDim.x / NKV, hbase = (t * S + split) * NH + kvh * G;  // S splits (16, more for long sequences)
  if (p0 >= p1) { if (tid < G) { ML[(hbase + tid) * 2] = -1e30f; ML[(hbase + tid) * 2 + 1] = 0; } return; }
  for (uint32_t i = tid; i < G * HD / 4; i += 256) qv[i / (HD / 4)][i % (HD / 4)] = ptr<const float4>(pc.a[0])[((size_t)t * NH + kvh * G + i / (HD / 4)) * (QS / 4) + i % (HD / 4)];
  __shared__ uint32_t ptl[34];  // this chunk's KV pages (chunk <= 8192 positions), as cell bases
  const uint32_t pg0 = p0 >> 8;
  for (uint32_t i = tid; i <= ((p1 - 1) >> 8) - pg0; i += 256) ptl[i] = c_pt[sl * c_npmax + pg0 + i] << 8;
  __syncthreads();
  const uint32_t g = tid / LP, l = tid % LP;
  for (uint32_t pb = p0; pb < p1; pb += PP) {  // LP lanes per position, 8 dims per piece; whole warps iterate (shuffles below)
    const uint32_t p = pb + g; const bool ok = p < p1;
    float s[G];
#pragma unroll
    for (int j = 0; j < NPC; j++) {
      const uint32_t pi = l + j * LP;
      float kf[8], ks = 0; if (ok) kv8dims<KV8, HD>(pc.a[1], ctx, NKV, (size_t)kvh * ctx + (ptl[(p >> 8) - pg0] | (p & 255)), pi, kf, ks); else for (int e = 0; e < 8; e++) kf[e] = 0;
#pragma unroll
      for (int hh = 0; hh < G; hh++) {
        float4 a = qv[hh][2 * pi], b = qv[hh][2 * pi + 1];
        const float v = (kf[0] * a.x + kf[1] * a.y + kf[2] * a.z + kf[3] * a.w + kf[4] * b.x + kf[5] * b.y + kf[6] * b.z + kf[7] * b.w) * ks;
        if (j == 0) s[hh] = v; else s[hh] += v;
      }
    }
#pragma unroll
    for (int hh = 0; hh < G; hh++) {
      float v = s[hh]; for (int o = LP / 2; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
      if (l == 0 && ok) sc[hh * MC + p - p0] = GEM ? v : v * rsqrtf((float)HD);
    }
  }
  __syncthreads();
  const uint32_t w = tid / 32, lane = tid % 32, cnt = p1 - p0;
  if (w < G) {  // softmax pieces: warp w = query head w
    float m = -1e30f; for (uint32_t i = lane; i < cnt; i += 32) m = fmaxf(m, sc[w * MC + i]);
    m = warp_max(m);
    float sum = 0; for (uint32_t i = lane; i < cnt; i += 32) { float e = expf(sc[w * MC + i] - m); sc[w * MC + i] = e; sum += e; }
    sum = warp_sum(sum);
    if (lane == 0) { ML[(hbase + w) * 2] = m; ML[(hbase + w) * 2 + 1] = sum; }
  }
  __syncthreads();
  const uint32_t c = tid / PP, r = tid % PP;  // pieces c (+ LP) of rows p0 + r, p0 + r + PP, ...
  float o[G][8 * NPC];
#pragma unroll
  for (int hh = 0; hh < G; hh++) for (int e = 0; e < 8 * NPC; e++) o[hh][e] = 0;
  for (uint32_t p = p0 + r; p < p1; p += PP) {
#pragma unroll
    for (int j = 0; j < NPC; j++) {
      float vf[8], vs; kv8dims<KV8, HD>(pc.a[2], ctx, NKV, (size_t)kvh * ctx + (ptl[(p >> 8) - pg0] | (p & 255)), c + j * LP, vf, vs);
#pragma unroll
      for (int hh = 0; hh < G; hh++) { float wgt = sc[hh * MC + p - p0] * vs; for (int e = 0; e < 8; e++) o[hh][8 * j + e] += wgt * vf[e]; }
    }
  }
#pragma unroll
  for (int hh = 0; hh < G; hh++) {
    for (int e = 0; e < 8 * NPC; e++) for (int of = PP / 2; of; of >>= 1) o[hh][e] += __shfl_xor_sync(~0u, o[hh][e], of);
    if (r == 0)
#pragma unroll
      for (int j = 0; j < NPC; j++) {
        float4* dst = ptr<float4>(pc.a[3]) + (size_t)(hbase + hh) * (HD / 4) + 2 * (c + j * LP);
        dst[0] = make_float4(o[hh][8 * j], o[hh][8 * j + 1], o[hh][8 * j + 2], o[hh][8 * j + 3]); dst[1] = make_float4(o[hh][8 * j + 4], o[hh][8 * j + 5], o[hh][8 * j + 6], o[hh][8 * j + 7]);
      }
  }
}

// ---- flash-decoding part 2: combine the splits. a3 partial O, a4 (max, sum), a5 out [rows][NH][HD], u1 NH ----
template <int HD>
__global__ void __launch_bounds__(HD) k_attn_merge(PC pc) {
  pdl_trigger(); pdl_wait();
  const uint32_t t = blockIdx.y, h = blockIdx.x, d = threadIdx.x, NH = pc.u1;
  const float* O = ptr<float>(pc.a[3]); const float* ML = ptr<float>(pc.a[4]);
  const uint32_t S = pc.u3;  // splits
  float gm = -1e30f; for (uint32_t s = 0; s < S; s++) gm = fmaxf(gm, ML[((t * S + s) * NH + h) * 2]);
  float num = 0, den = 0;
  for (uint32_t s = 0; s < S; s++) {
    float m = ML[((t * S + s) * NH + h) * 2]; if (m <= -1e29f) continue;
    float wgt = expf(m - gm); num += wgt * O[((size_t)(t * S + s) * NH + h) * HD + d]; den += wgt * ML[((t * S + s) * NH + h) * 2 + 1];
  }
  float y = num / den; const size_t i = ((size_t)t * NH + h) * HD + d;
  if (pc.a[6]) y /= 1.f + expf(-ptr<const float>(pc.a[6])[((size_t)t * NH + h) * 2 * HD + HD + d]);  // gated (Qwen3.5): q buffer [q | gate]
  ptr<float>(pc.a[5])[i] = y;
  if (pc.a[0]) quant32(y, d & 31, ptr<int8_t>(pc.a[0]), ptr<float>(pc.a[1]), ptr<float>(pc.a[2]), i, ptr<float>(pc.a[8]));  // o-proj input, no k_quant (a8: x32 too)
}

// ---- Gated DeltaNet (Qwen3.5 linear attention) ----
// Step 1: causal depthwise conv (4 taps) + SiLU per channel over T tokens. a0 in [T][C], a1 taps [C][4] (tap 0 = oldest),
// a2 state [C][3] (last 3 inputs, oldest first), a3 out [T][C]; u0 C, u1 T, u2 = 1: leave the state (verify pass).
// Multi pass (a4 != 0, bytes per slot): block y = row y of its own sequence (one token), state of slot rt[y]. One code
// path for both forms (runtime switch), so a multi row rounds exactly as its decode step.
static __global__ void __launch_bounds__(256) k_gdn_conv(PC pc) {
  pdl_trigger(); pdl_wait();
  const uint32_t c = blockIdx.x * 256 + threadIdx.x, C = pc.u0; if (c >= C) return;
  const float* X = ptr<const float>(pc.a[0]); const float4 w = ptr<const float4>(pc.a[1])[c]; float* S = ptr<float>(pc.a[2]); float* O = ptr<float>(pc.a[3]);
  if (pc.a[4]) {
    const uint32_t y = blockIdx.y; X += (size_t)y * C; O += (size_t)y * C; S = ptr<float>(pc.a[2] + (uint64_t)c_rt[3 * y + 2] * pc.a[4]);
  }
  float s0 = S[c * 3], s1 = S[c * 3 + 1], s2 = S[c * 3 + 2];
  for (uint32_t t = 0; t < pc.u1; t++) {
    const float x = X[(size_t)t * C + c], y = w.x * s0 + w.y * s1 + w.z * s2 + w.w * x;
    O[(size_t)t * C + c] = y / (1.f + expf(-y)); s0 = s1; s1 = s2; s2 = x;
  }
  if (!pc.u2) { S[c * 3] = s0; S[c * 3 + 1] = s1; S[c * 3 + 2] = s2; }
}
// Step 2: the delta rule per value head (block h, 256 threads) over T tokens, then the gated RMS norm. Head size 128.
// State S[i][j] (key dim i, value dim j) f32 at a4 + ((h * 128 + i) * 128 + j) * 4; thread (j, half) keeps rows
// 64 half .. +63 of column j in registers. Per token: q, k L2-normalized; S *= exp(g); delta = (v - S^T k) beta;
// S += k delta^T; o = S^T q / sqrt(128); out = rmsnorm(o) w silu(z), g = softplus(alpha + dt_bias) A, beta = sigmoid(b).
// a0 conv out [T][C] (q of key head kh at kh*128, k at 128 NKH + kh*128, v at 256 NKH + h*128), a1 beta_raw [T][NVH]
// (alpha_raw at a1 + u2 floats), a2 [dt_bias NVH | A NVH | norm w 128], a3 z [T][128 NVH], a4 state, a5 out [T][128 NVH].
// u0 T, u1 NKH, u3 = 1: leave the state (verify pass), f0 eps. Value head h reads key head h % NKH (as ggml does).
static __global__ void __launch_bounds__(256) k_gdn_step(PC pc) {  // multi pass: a6 != 0 (as k_gdn_conv)
  pdl_trigger(); pdl_wait();
  __shared__ float qs[128], ks[128], red[8], part[2][128];
  const uint32_t NVH = gridDim.x, NKH = pc.u1, KD = 128 * NKH, VD = 128 * NVH, C = 2 * KD + VD;
  const uint32_t h = blockIdx.x, tid = threadIdx.x, j = tid & 127, hf = tid >> 7, kh = h % NKH, w = tid >> 5, lane = tid & 31;
  const float* X = ptr<const float>(pc.a[0]); const float* BA = ptr<const float>(pc.a[1]); const float* P = ptr<const float>(pc.a[2]);
  const float* Z = ptr<const float>(pc.a[3]); float* St = ptr<float>(pc.a[4]); float* O = ptr<float>(pc.a[5]);
  uint32_t t0 = 0, t1 = pc.u0;
  if (pc.a[6]) { t0 = blockIdx.y; t1 = t0 + 1; St = ptr<float>(pc.a[4] + (uint64_t)c_rt[3 * t0 + 2] * pc.a[6]); }  // multi pass: row y, its slot's state (a6: bytes per slot)
  float s[64];
  const size_t sb = ((size_t)h * 128 + hf * 64) * 128 + j;
#pragma unroll
  for (int m = 0; m < 64; m++) s[m] = St[sb + m * 128];
  const float dt = P[h], A = P[NVH + h], nw = P[2 * NVH + j];
  for (uint32_t t = t0; t < t1; t++) {
    float xv = X[(size_t)t * C + hf * KD + kh * 128 + j];  // half 0: q, half 1: k
    float ss = warp_sum(xv * xv); if (lane == 0) red[w] = ss;
    __syncthreads();
    xv *= rsqrtf(red[4 * hf] + red[4 * hf + 1] + red[4 * hf + 2] + red[4 * hf + 3] + pc.f0);
    if (hf == 0) qs[j] = xv; else ks[j] = xv;
    const float a = BA[pc.u2 + t * NVH + h] + dt;
    const float decay = expf((a > 20.f ? a : log1pf(expf(a))) * A), beta = 1.f / (1.f + expf(-BA[t * NVH + h]));
    __syncthreads();
    float acc = 0;
#pragma unroll
    for (int m = 0; m < 64; m++) { s[m] *= decay; acc += s[m] * ks[hf * 64 + m]; }
    part[hf][j] = acc;
    __syncthreads();
    const float delta = (X[(size_t)t * C + 2 * KD + h * 128 + j] - (part[0][j] + part[1][j])) * beta;
    float acc2 = 0;
#pragma unroll
    for (int m = 0; m < 64; m++) { s[m] += ks[hf * 64 + m] * delta; acc2 += s[m] * qs[hf * 64 + m]; }
    __syncthreads();
    part[hf][j] = acc2;
    __syncthreads();
    const float o = (part[0][j] + part[1][j]) * 0.08838834764831845f;
    const float s2 = warp_sum(o * o); if (lane == 0 && hf == 0) red[w] = s2;  // warps 0..3 hold the 128 values
    __syncthreads();
    if (hf == 0) {
      const float z = Z[(size_t)t * VD + h * 128 + j];
      O[(size_t)t * VD + h * 128 + j] = o * rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.f + pc.f0) * nw * z / (1.f + expf(-z));
    }
    __syncthreads();
  }
  if (!pc.u3)
#pragma unroll
    for (int m = 0; m < 64; m++) St[sb + m * 128] = s[m];
}

// ---- Gated DeltaNet, batched form (T > 1): conv (more blocks, unrolled loads), then q / k L2 norm in place, then the
// recurrence with each value column j on 16 lanes (8 state rows each: columns are independent once q and k are normalized,
// so no block barriers), then the gated RMS norm. Same math as k_gdn_conv + k_gdn_step.
static __global__ void __launch_bounds__(64) k_gdn_conv_b(PC pc) {  // same contract as k_gdn_conv
  pdl_trigger(); pdl_wait();
  const uint32_t c = blockIdx.x * 64 + threadIdx.x, C = pc.u0, T = pc.u1; if (c >= C) return;
  const float* X = ptr<const float>(pc.a[0]); const float4 w = ptr<const float4>(pc.a[1])[c]; float* S = ptr<float>(pc.a[2]); float* O = ptr<float>(pc.a[3]);
  float s0 = S[c * 3], s1 = S[c * 3 + 1], s2 = S[c * 3 + 2];
  for (uint32_t t0 = 0; t0 < T; t0 += 8) {
    float x[8];
#pragma unroll
    for (int i = 0; i < 8; i++) x[i] = t0 + i < T ? X[(size_t)(t0 + i) * C + c] : 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      if (t0 + i >= T) break;
      const float y = w.x * s0 + w.y * s1 + w.z * s2 + w.w * x[i];
      O[(size_t)(t0 + i) * C + c] = y / (1.f + expf(-y)); s0 = s1; s1 = s2; s2 = x[i];
    }
  }
  if (!pc.u2) { S[c * 3] = s0; S[c * 3 + 1] = s1; S[c * 3 + 2] = s2; }
}
// q and k vectors (2 NKH per token, 128 floats) of the conv output a0 [T][C] scaled by rsqrt(sum x^2 + eps). Grid (2 NKH, T).
static __global__ void __launch_bounds__(128) k_gdn_qknorm(PC pc) {
  pdl_trigger(); pdl_wait();
  __shared__ float red[4];
  float* X = ptr<float>(pc.a[0]) + (size_t)blockIdx.y * pc.u0 + blockIdx.x * 128 + threadIdx.x;
  const float x = *X, ss = warp_sum(x * x); if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
  __syncthreads();
  *X = x * rsqrtf(red[0] + red[1] + red[2] + red[3] + pc.f0);
}
// Recurrence: lane = R rows (slice sl) x NCL value columns of head h; 128 / R lanes per column group (shuffle-reduced),
// 4 warps per block, 128 / CPB blocks per head. a0 conv out with normalized q / k, a1 beta / alpha (alpha at + u2 floats),
// a2 params, a4 state, a5 raw o [T][VD]; u0 T, u1 NKH, u3 = 1: keep the state. Inputs of TC tokens are staged in shared
// memory per chunk; S' = decay S + k delta with delta = (v - decay S^T k) beta, and o = decay S^T q + delta (k.q), so
// both dot products reduce together.
constexpr int GDN_R = 8, GDN_NCL = 4, GDN_LPC = 128 / GDN_R, GDN_CPB = 4 * (32 / GDN_LPC) * GDN_NCL, GDN_BPH = 128 / GDN_CPB;
static __global__ void __launch_bounds__(128) k_gdn_step_b(PC pc) {
  pdl_trigger(); pdl_wait();
  constexpr int R = GDN_R, NCL = GDN_NCL, LPC = GDN_LPC, GPW = 32 / LPC, CPB = GDN_CPB, BPH = GDN_BPH;
  constexpr int TC = 16;  // tokens per chunk: the block stages their inputs in shared memory with one burst of loads
  __shared__ __align__(16) float qk[TC][256]; __shared__ float vv[TC][CPB], bb[TC][2], dd[TC][3];  // dd: decay, beta, k.q
  const uint32_t NVH = gridDim.x / BPH, NKH = pc.u1, KD = 128 * NKH, VD = 128 * NVH, C = 2 * KD + VD, T = pc.u0, tid = threadIdx.x;
  const uint32_t h = blockIdx.x / BPH, lane = tid & 31, sl = lane % LPC, jb = (blockIdx.x % BPH) * CPB, cl = ((tid >> 5) * GPW + lane / LPC) * NCL, kh = h % NKH;
  const float* X = ptr<const float>(pc.a[0]); const float* BA = ptr<const float>(pc.a[1]); const float* P = ptr<const float>(pc.a[2]);
  float* St = ptr<float>(pc.a[4]); float* O = ptr<float>(pc.a[5]);
  float s[NCL][R];
#pragma unroll
  for (int c = 0; c < NCL; c++)
#pragma unroll
    for (int m = 0; m < R; m++) s[c][m] = St[((size_t)h * 128 + R * sl + m) * 128 + jb + cl + c];
  const float dt = P[h], A = P[NVH + h];
  for (uint32_t t0 = 0; t0 < T; t0 += TC) {
    const uint32_t n = min((uint32_t)TC, T - t0);
    __syncthreads();  // previous chunk consumed
    for (uint32_t i = tid; i < n * 256; i += 128) { const uint32_t t = i / 256, e = i % 256; qk[t][e] = X[(size_t)(t0 + t) * C + (e < 128 ? kh * 128 + e : KD + kh * 128 + e - 128)]; }
    for (uint32_t i = tid; i < n * CPB; i += 128) vv[i / CPB][i % CPB] = X[(size_t)(t0 + i / CPB) * C + 2 * KD + h * 128 + jb + i % CPB];
    if (tid < 2 * n) bb[tid / 2][tid % 2] = tid % 2 ? BA[pc.u2 + (t0 + tid / 2) * NVH + h] : BA[(t0 + tid / 2) * NVH + h];
    __syncthreads();
    for (uint32_t t = tid >> 5; t < n; t += 4) {  // per-token scalars, off the recurrence's critical path
      float kq = 0; for (uint32_t e = lane; e < 128; e += 32) kq += qk[t][e] * qk[t][128 + e];
      kq = warp_sum(kq);
      if (lane == 0) { const float aa = bb[t][1] + dt; dd[t][0] = expf((aa > 20.f ? aa : log1pf(expf(aa))) * A); dd[t][1] = 1.f / (1.f + expf(-bb[t][0])); dd[t][2] = kq; }
    }
    __syncthreads();
    for (uint32_t t = 0; t < n; t++) {
      float qf[R], kf[R];
#pragma unroll
      for (int m = 0; m < R; m += 4) {
        const float4 a = *(const float4*)&qk[t][R * sl + m], b = *(const float4*)&qk[t][128 + R * sl + m];
        qf[m] = a.x; qf[m + 1] = a.y; qf[m + 2] = a.z; qf[m + 3] = a.w; kf[m] = b.x; kf[m + 1] = b.y; kf[m + 2] = b.z; kf[m + 3] = b.w;
      }
      const float decay = dd[t][0], beta = dd[t][1], kq = dd[t][2];
      float sk[NCL], sq[NCL];
#pragma unroll
      for (int c = 0; c < NCL; c++) {
        sk[c] = 0; sq[c] = 0;
#pragma unroll
        for (int m = 0; m < R; m++) { sk[c] += s[c][m] * kf[m]; sq[c] += s[c][m] * qf[m]; }
      }
#pragma unroll
      for (int o = LPC / 2; o; o >>= 1)
#pragma unroll
        for (int c = 0; c < NCL; c++) { sk[c] += __shfl_xor_sync(~0u, sk[c], o); sq[c] += __shfl_xor_sync(~0u, sq[c], o); }
#pragma unroll
      for (int c = 0; c < NCL; c++) {
        const float delta = (vv[t][cl + c] - decay * sk[c]) * beta;
#pragma unroll
        for (int m = 0; m < R; m++) s[c][m] = s[c][m] * decay + kf[m] * delta;
        if (sl == 0) O[(size_t)(t0 + t) * VD + h * 128 + jb + cl + c] = (decay * sq[c] + delta * kq) * 0.08838834764831845f;
      }
    }
  }
  if (!pc.u3)
#pragma unroll
    for (int c = 0; c < NCL; c++)
#pragma unroll
      for (int m = 0; m < R; m++) St[((size_t)h * 128 + R * sl + m) * 128 + jb + cl + c] = s[c][m];
}
// Gated RMS norm per (token, value head), in place on a5 [T][VD]: o * rsqrt(mean o^2 + eps) * w * silu(z). Grid (NVH, T).
static __global__ void __launch_bounds__(128) k_gdn_norm(PC pc) {
  pdl_trigger(); pdl_wait();
  __shared__ float red[4];
  const uint32_t NVH = gridDim.x, VD = 128 * NVH, j = threadIdx.x; const size_t i = (size_t)blockIdx.y * VD + blockIdx.x * 128 + j;
  float* O = ptr<float>(pc.a[5]); const float o = O[i], ss = warp_sum(o * o); if ((j & 31) == 0) red[j >> 5] = ss;
  __syncthreads();
  const float z = ptr<const float>(pc.a[3])[i], nw = ptr<const float>(pc.a[2])[2 * NVH + j];
  O[i] = o * rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.f + pc.f0) * nw * z / (1.f + expf(-z));
}

// ---- greedy pick: a0 logits, u0 vocab. Records the token in state (a7) and its host mirror (a2), advances pos.
// u1 = 1 (verify): row y's pick goes to a1[y], state untouched.
static __global__ void k_setw(PC pc) { pdl_trigger(); pdl_wait(); if (threadIdx.x == 0) ptr<uint32_t>(pc.a[7])[pc.u0] = pc.u1; }  // state[u0] = u1
static __global__ void __launch_bounds__(1024) k_argmax(PC pc) {
  pdl_trigger(); pdl_wait();
  __shared__ float bv[32]; __shared__ uint32_t bi[32];
  const float* L = ptr<float>(pc.a[0]) + (size_t)pc.u0 * blockIdx.y;
  float best = -1e38f; uint32_t idx = 0xFFFFFFFFu;
  for (uint32_t i = threadIdx.x; i < pc.u0; i += 1024) { float v = L[i]; if (v > best) { best = v; idx = i; } }
  for (int o = 16; o; o >>= 1) {  // lowest index wins ties
    float b2 = __shfl_xor_sync(~0u, best, o); uint32_t i2 = __shfl_xor_sync(~0u, idx, o);
    if (b2 > best || (b2 == best && i2 < idx)) { best = b2; idx = i2; }
  }
  if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = best; bi[threadIdx.x >> 5] = idx; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float b = bv[0]; uint32_t bix = bi[0];
    for (int s = 1; s < 32; s++) if (bv[s] > b || (bv[s] == b && bi[s] < bix)) { b = bv[s]; bix = bi[s]; }
    bix = min(bix, pc.u0 - 1);  // all-NaN logits: never an out-of-range row
    if (pc.u1 == 1) { ptr<uint32_t>(pc.a[1])[blockIdx.y] = bix; return; }
    uint32_t* St = ptr<uint32_t>(pc.a[7]); uint32_t pos = St[1];
    St[0] = bix; St[2 + pos + 1] = bix; St[1] = pos + 1;
    volatile uint32_t* Hm = ptr<uint32_t>(pc.a[2]); Hm[0] = bix; Hm[2 + pos + 1] = bix; Hm[1] = pos + 1;
  }
}

// ---- Gemma 4 pieces ----
// Post-norm residual: row t (block x): x[t] += RMSNorm(p[t]) * w, then x[t] *= f1 (f1 = 0: no scale). a0 x [T][u0], a1 p, a2 w; f0 eps.
static __global__ void __launch_bounds__(256) k_norm_add(PC pc) {
  pdl_trigger(); pdl_wait();
  __shared__ float red[8];
  const uint32_t D = pc.u0, t = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float* X = ptr<float>(pc.a[0]) + (size_t)D * t; const float* P = ptr<const float>(pc.a[1]) + (size_t)D * t; const float* W = ptr<const float>(pc.a[2]);
  float ss = 0; for (uint32_t i = threadIdx.x; i < D; i += 256) { float v = P[i]; ss += v * v; }
  ss = warp_sum(ss); if (lane == 0) red[warp] = ss;
  __syncthreads();
  float tot = 0; for (int w = 0; w < 8; w++) tot += red[w];
  const float sc = rsqrtf(tot / D + pc.f0);
  float s2 = 0;
  for (uint32_t i = threadIdx.x; i < D; i += 256) { float y = X[i] + P[i] * sc * W[i]; y = pc.f1 != 0.f ? y * pc.f1 : y; X[i] = y; s2 += y * y; }
  if (!pc.a[3]) return;
  // a3 != 0: then quantize the new row (as k_quant_rows) for the next matvec: a3 x8, a4 xd, a5 xs16 [T][..], a6 its norm weight (0: none), a8 x32
  __shared__ float red2[8];
  s2 = warp_sum(s2); if (lane == 0) red2[warp] = s2;
  __syncthreads();
  const float* W2 = ptr<const float>(pc.a[6]); float t2 = 0; for (int w = 0; w < 8; w++) t2 += red2[w];
  const float sc2 = W2 ? rsqrtf(t2 / D + pc.f0) : 1.f;
  for (uint32_t g = warp; g < D / 32; g += 8) {
    const uint32_t i = g * 32 + lane; const float v = W2 ? X[i] * sc2 * W2[i] : X[i];
    quant32(v, lane, ptr<int8_t>(pc.a[3]) + (size_t)t * D, ptr<float>(pc.a[4]) + (size_t)t * (D / 32), ptr<float>(pc.a[5]) + (size_t)t * (D / 16), i,
            pc.a[8] ? ptr<float>(pc.a[8]) + (size_t)t * (D / 32) : nullptr);  // a8: x32 too
  }
}
// Per-layer inputs, slice l (block x) of row t (block y), 256 values: p = RMSNorm(p) * w / sqrt(2) + raw (eps f0 = eps * d:
// llama.cpp folds the projection's 1/sqrt(d) into it). a0 p [T][L][256] (in place), a1 norm weight [256], a2 raw [T][L][256]; u0 L.
static __global__ void __launch_bounds__(256) k_ple_comb(PC pc) {
  pdl_trigger(); pdl_wait();
  __shared__ float red[8];
  const uint32_t i = threadIdx.x, o = (blockIdx.y * pc.u0 + blockIdx.x) * 256 + i;
  float* P = ptr<float>(pc.a[0]); const float v = P[o];
  float ss = warp_sum(v * v); if ((i & 31) == 0) red[i >> 5] = ss;
  __syncthreads();
  float tot = 0; for (int w = 0; w < 8; w++) tot += red[w];
  P[o] = v * rsqrtf(tot / 256.f + pc.f0) * ptr<const float>(pc.a[1])[i] * 0.7071067811865476f + ptr<const float>(pc.a[2])[o];
}
// Final logit soft-capping: x = c tanh(x / c). a0 logits, u0 count, f0 c.
static __global__ void __launch_bounds__(256) k_softcap(PC pc) {
  pdl_trigger(); pdl_wait();
  const uint32_t i = blockIdx.x * 256 + threadIdx.x; if (i >= pc.u0) return;
  float* L = ptr<float>(pc.a[0]); L[i] = pc.f0 * tanhf(fminf(fmaxf(L[i] / pc.f0, -15.f), 15.f));
}
// ---- prefill GEMM on the tensor cores: out[t][row] (+)= sum_k W[row][k] x[t][k] ----
// Weights: the matvec streams (Q4_K: a0 qs, a1 headers; Q6_K: a0 units, a1 scales, a2 d), unpacked per K step of 128 into
// int8 rows in shared memory (Q4_K: nibbles 0..15, min term from the activation sums; Q6_K: q - 32). x: k_quant rows
// (a3 int8 [T][K], a4 scale [T][K/32], a5 scale * sum per 16 [T][K/16]). a6 out f32 [T][ldo]; u0 rows, u1 T, u2 ldo, u3 K.
// Block = 128 rows x 64 tokens, 8 warps as 4 x 2, warp = 32 x 32 = 2 x 4 mma tiles. Each 32 (Q4_K) or 16 (Q6_K)
// positions: integer mma (m16n8k32 / m16n8k16 s8), then the weight and activation scales in fp32.
// The next K step's global loads are in registers while this step computes.
constexpr int GBM = 128, GBN = 64, GKS = 128, GRS = GKS + 16;
#ifndef GPREF
#define GPREF 0  // 1: next K step's loads in registers during the math (more registers: one block per SM)
#endif
#ifndef GKK
#define GKK 2
#endif
#ifndef GMINB
#define GMINB 2
#endif
constexpr int kGKK = GKK;
#ifndef GEXP
#define GEXP 0
#endif  // row stride 144 B: conflict-free fragment loads
__device__ __forceinline__ void mma32(int* c, const uint32_t* a, const uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma16(int* c, const uint32_t* a, uint32_t b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(b));
}

// ---- Q1_0 batched matvec on tensor cores (verify passes, several sequences): up to 8 columns, int8 mma m16n8k32 ----
// A warp owns 16 rows (x NM matrices) over all of K; the block's 4 warps share x, staged in shared memory one slot of
// 4096 positions at a time. The mma's 32 k slots are one 32-position chunk (one x scale), permuted so that a lane's 8
// slots are byte q = lane % 4 of the row's chunk word (repacked: byte q, bit k = position 4k + q): its A fragment is two
// nibbles spread to 0/1 bytes; x is stored permuted to match (8 bytes per lane, one 64-bit load). Per chunk:
// t += 2 xd * (bits . x8) - (xs pair); per 128 block: acc += d * t, as k_mv computes it.
#ifndef MVT_SB
#define MVT_SB 16
#endif
#ifndef MVT_GG
#define MVT_GG 4
#endif
constexpr int MVT_W = 4, MVT_G = MVT_GG, SB = MVT_SB;  // warps per block (16 rows each), 128-position blocks per weight-load group (/ NM) / per x slot
__device__ __forceinline__ uint32_t spread4(uint32_t n) { return (n * 0x00204081u) & 0x01010101u; }
__device__ __forceinline__ void tr4(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t* o) {  // 4x4 byte transpose
  const uint32_t ab0 = __byte_perm(a, b, 0x5140), ab1 = __byte_perm(a, b, 0x7362), cd0 = __byte_perm(c, d, 0x5140), cd1 = __byte_perm(c, d, 0x7362);
  o[0] = __byte_perm(ab0, cd0, 0x5410); o[1] = __byte_perm(ab0, cd0, 0x7632); o[2] = __byte_perm(ab1, cd1, 0x5410); o[3] = __byte_perm(ab1, cd1, 0x7632);
}
template <int MODE, int K>
__global__ void __launch_bounds__(32 * MVT_W) k_mvb_q1t(PC pc) {
  constexpr int TU = K / 128, NM = MODE == 2 ? 2 : 1, G = MVT_G, NG = (TU + G - 1) / G;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
  const uint32_t rows = pc.u0, nc = pc.u2, ldo = pc.u3, r0 = (blockIdx.x * MVT_W + warp) * 16;
  const uint32_t ra = min(r0 + g, rows - 1), rb = min(r0 + g + 8, rows - 1);
  pdl_trigger();
  uint4 wv[G][NM][2], wn[G][NM][2]; uint16_t dv[G][NM][2], dn[G][NM][2];  // current / next group (registers)
  auto load = [&](int gi, uint4 (&W)[G][NM][2], uint16_t (&D)[G][NM][2]) {
#pragma unroll
    for (int b = 0; b < G; b++) {
      const int u = gi * G + b; if (u >= TU) continue;
#pragma unroll
      for (int m = 0; m < NM; m++) {
        const uint4* Q = ptr<const uint4>(m ? pc.a[2] : pc.a[0]); const uint16_t* H = ptr<const uint16_t>(m ? pc.a[3] : pc.a[1]);
        W[b][m][0] = __ldcs(Q + (size_t)ra * TU + u); W[b][m][1] = __ldcs(Q + (size_t)rb * TU + u);
        D[b][m][0] = __ldg(H + (size_t)ra * TU + u); D[b][m][1] = __ldg(H + (size_t)rb * TU + u);
      }
    }
  };
  load(0, wv, dv);
  pdl_wait();
  __shared__ uint2 sx[SB * 4][8][4];   // [chunk in slot][column][lane q]: bytes of positions 4i+q (.x) and 16+4i+q (.y)
  __shared__ float2 sd[SB * 4][4], ss[SB * 4][4];  // [chunk][q]: 2 xd and the xs pair sum of columns 2q, 2q+1
  const int8_t* X8 = ptr<const int8_t>(pc.a[4]); const float* XD = ptr<const float>(pc.a[5]); const float* XS = ptr<const float>(pc.a[8]);
  float acc[NM][4];
#pragma unroll
  for (int m = 0; m < NM; m++) for (int e = 0; e < 4; e++) acc[m][e] = 0;
#pragma unroll 1
  for (int gi = 0; gi < NG; gi++) {
    if ((gi * G) % SB == 0) {  // a new slot of SB blocks: stage its x
      const int c0 = gi * G * 4, nch = min(SB * 4, K / 32 - c0);
      if (gi) __syncthreads();
      for (int i = threadIdx.x; i < nch * 8; i += 32 * MVT_W) {
        const int ch = i >> 3, col = i & 7; uint32_t o[8];
        if (col < (int)nc) {
          const int4 x0 = *(const int4*)(X8 + (size_t)col * K + (c0 + ch) * 32), x1 = *(const int4*)(X8 + (size_t)col * K + (c0 + ch) * 32 + 16);
          tr4(x0.x, x0.y, x0.z, x0.w, o); tr4(x1.x, x1.y, x1.z, x1.w, o + 4);
        } else for (int e = 0; e < 8; e++) o[e] = 0;
#pragma unroll
        for (int qq = 0; qq < 4; qq++) sx[ch][col][qq] = make_uint2(o[qq], o[4 + qq]);
      }
      for (int i = threadIdx.x; i < nch * 8; i += 32 * MVT_W) {
        const int ch = i >> 3, col = i & 7; float d2 = 0, s2 = 0;
        if (col < (int)nc) { d2 = 2.f * XD[(size_t)col * (K / 32) + c0 + ch]; s2 = XS[(size_t)col * (K / 16) + 2 * (c0 + ch)] + XS[(size_t)col * (K / 16) + 2 * (c0 + ch) + 1]; }
        if (col & 1) { sd[ch][col >> 1].y = d2; ss[ch][col >> 1].y = s2; } else { sd[ch][col >> 1].x = d2; ss[ch][col >> 1].x = s2; }
      }
      __syncthreads();
    }
    if (gi + 1 < NG) load(gi + 1, wn, dn);
#pragma unroll
    for (int b = 0; b < G; b++) {
      const int u = gi * G + b; if (u >= TU) break;
      float tt[NM][4];
#pragma unroll
      for (int m = 0; m < NM; m++) for (int e = 0; e < 4; e++) tt[m][e] = 0;
#pragma unroll
      for (int c = 0; c < 4; c++) {
        const int ch = (u % SB) * 4 + c;
        const uint2 bx = sx[ch][g][q]; const uint32_t bf[2] = {bx.x, bx.y};
        const float2 d2 = sd[ch][q], s2 = ss[ch][q];
#pragma unroll
        for (int m = 0; m < NM; m++) {
          const uint32_t ya = (wd(wv[b][m][0], c) >> (8 * q)) & 0xFF, yb = (wd(wv[b][m][1], c) >> (8 * q)) & 0xFF;
          const uint32_t af[4] = {spread4(ya & 15), spread4(yb & 15), spread4(ya >> 4), spread4(yb >> 4)};
          int cc[4] = {0, 0, 0, 0}; mma32(cc, af, bf);
          tt[m][0] += d2.x * cc[0] - s2.x; tt[m][1] += d2.y * cc[1] - s2.y; tt[m][2] += d2.x * cc[2] - s2.x; tt[m][3] += d2.y * cc[3] - s2.y;
        }
      }
#pragma unroll
      for (int m = 0; m < NM; m++) {
        const float da = h2f(dv[b][m][0]), db = h2f(dv[b][m][1]);
        acc[m][0] += da * tt[m][0]; acc[m][1] += da * tt[m][1]; acc[m][2] += db * tt[m][2]; acc[m][3] += db * tt[m][3];
      }
    }
#pragma unroll
    for (int b = 0; b < G; b++)
#pragma unroll
      for (int m = 0; m < NM; m++) { wv[b][m][0] = wn[b][m][0]; wv[b][m][1] = wn[b][m][1]; dv[b][m][0] = dn[b][m][0]; dv[b][m][1] = dn[b][m][1]; }
  }
  float* O = ptr<float>(pc.a[6]);
#pragma unroll
  for (int e = 0; e < 4; e++) {
    const uint32_t row = r0 + g + (e >> 1) * 8, col = 2 * q + (e & 1);
    if (row >= rows || col >= nc) continue;
    float v = acc[0][e];
    if (MODE == 2) v = v / (1.f + expf(-v)) * acc[NM - 1][e];
    float* o = O + (size_t)col * ldo + row; *o = MODE == 1 ? *o + v : v;
  }
}

// ---- exact Q1_0 multi-column matvec on tensor cores (greedy rows of multi / verify passes) ----
// Rounds every column exactly as the decode matvec k_mv<Q1_0> (PAD layout): there, lane l sums the units u = l + 32 j
// (j ascending, from 0) of v_u = d_u * t_u, t_u = sum over the unit's 4 chunks (in order) of (2 xd) * s1 - (xs pair), s1
// the chunk's integer bit . x8 sum, then warp_sum adds the 32 lane sums by a butterfly. Here the s1 are int8 mma sums
// (exact integers), the float steps are the same operations in the same order (no contraction: __f*_rn), the units go
// lane by lane in bit-reversed lane order (0, 16, 8, 24, ...), and a stack of partial sums replays the butterfly as lane 0
// ends it (each level: earlier half + later half). Weights are read once for all columns (up to 8 per group).
// Contract as k_mv's multi-column form: a0 / a1 bits / d (a2 / a3: up for MODE 2), a4 x8 [nc][K], a5 xd [nc][K/32],
// a8 xs16 [nc][K/16], a6 out [nc][u3]; u0 rows, u2 nc.
__host__ __device__ constexpr int brev5(int i) { return ((i & 1) << 4) | ((i & 2) << 2) | (i & 4) | ((i & 8) >> 2) | ((i & 16) >> 4); }
__device__ __forceinline__ void cp16(void* smem, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t)__cvta_generic_to_shared(smem)), "l"(g));
}
// x of the exact Q1_0 matvec, permuted once per input (k_xperm), not by every block: a0 xp [col group][chunk][8][4] uint2
// (bytes of positions 4i+q / 16+4i+q of column g, as k_mvb_q1t stages them), a1 xs [col group][chunk][4] float4 (2 xd
// and xs pair sum of columns 2q, 2q+1); from a4 x8 [T][K], a5 xd [T][K/32], a8 xs16 [T][K/16]; u0 K, u1 T. Columns up to
// the group's end are zero-filled. Grid (K/32 chunks / 8, column groups), 256 threads: (chunk, column).
static __global__ void __launch_bounds__(256) k_xperm(PC pc) {
  pdl_trigger(); pdl_wait();
  const uint32_t K = pc.u0, T = pc.u1, NCH = K / 32, cg = blockIdx.y, ch = blockIdx.x * 32 + (threadIdx.x >> 3), col = threadIdx.x & 7, c = cg * 8 + col;
  if (ch >= NCH) return;
  uint32_t o[8]; float d2 = 0, s2 = 0;
  if (c < T) {
    const int4 x0 = *(const int4*)(ptr<const int8_t>(pc.a[4]) + (size_t)c * K + ch * 32), x1 = *(const int4*)(ptr<const int8_t>(pc.a[4]) + (size_t)c * K + ch * 32 + 16);
    tr4(x0.x, x0.y, x0.z, x0.w, o); tr4(x1.x, x1.y, x1.z, x1.w, o + 4);
    d2 = 2.f * ptr<const float>(pc.a[5])[(size_t)c * NCH + ch];
    const float* xs = ptr<const float>(pc.a[8]) + (size_t)c * (K / 16) + 2 * ch; s2 = __fadd_rn(xs[0], xs[1]);
  } else for (int k = 0; k < 8; k++) o[k] = 0;
  uint2* xp = ptr<uint2>(pc.a[0]) + (((size_t)cg * NCH + ch) * 8 + col) * 4;
#pragma unroll
  for (int qq = 0; qq < 4; qq++) xp[qq] = make_uint2(o[qq], o[4 + qq]);
  float* xd = ptr<float>(pc.a[1]) + (((size_t)cg * NCH + ch) * 4 + col / 2) * 4;
  xd[col & 1] = d2; xd[2 + (col & 1)] = s2;
}
// k_mvx_q1 shape: RT 16-row tiles per block (registers)
__host__ __device__ constexpr int mvx_rt(int mode, int K) { return mode != 2 && (K / 128 + 31) / 32 <= 2 ? 2 : 1; }
template <int MODE, int K>
__global__ void __launch_bounds__(128) k_mvx_q1(PC pc) {
  // block = 16 RT rows; warp w takes lanes i = 8w .. 8w+7 (bit-reversed order): an 8-lane subtree; the 4 subtrees are then
  // added as the butterfly does ((w0 + w1) + (w2 + w3)). Each warp copies its lanes' permuted x (k_xperm output: a4 xp,
  // a5 xs) to shared memory by cp.async, the next lane's during the current one's math (double-buffered if it fits).
  constexpr int TU = K / 128, NM = MODE == 2 ? 2 : 1, JM = (TU + 31) / 32, RT = mvx_rt(MODE, K), NB = JM <= 2 ? 2 : 1, NCH = K / 32;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
  const uint32_t rows = pc.u0, ncol = pc.u2, ldo = pc.u3, r0 = blockIdx.x * 16 * RT;
  uint32_t rr_[RT][2];
#pragma unroll
  for (int rt = 0; rt < RT; rt++) { rr_[rt][0] = min(r0 + 16 * rt + g, rows - 1); rr_[rt][1] = min(r0 + 16 * rt + g + 8, rows - 1); }
  pdl_trigger();
  uint4 w[2][JM][NM][RT][2]; uint16_t dw[2][JM][NM][RT][2];  // this lane's units / the next lane's (prefetch)
  auto loadw = [&](int b, int l) {
#pragma unroll
    for (int j = 0; j < JM; j++) {
      const int u = l + 32 * j; if (u >= TU) continue;
#pragma unroll
      for (int m = 0; m < NM; m++) {
        const uint4* Q = ptr<const uint4>(m ? pc.a[2] : pc.a[0]); const uint16_t* H = ptr<const uint16_t>(m ? pc.a[3] : pc.a[1]);
#pragma unroll
        for (int rt = 0; rt < RT; rt++)
#pragma unroll
          for (int h = 0; h < 2; h++) { w[b][j][m][rt][h] = __ldg(Q + (size_t)rr_[rt][h] * TU + u); dw[b][j][m][rt][h] = __ldg(H + (size_t)rr_[rt][h] * TU + u); }
      }
    }
  };
  __shared__ __align__(16) uint2 sx[4][NB][JM * 4][8][4];  // [warp][buffer][chunk of the lane's units][column][q]
  __shared__ __align__(16) float4 sd[4][NB][JM * 4][4];     // [warp][buffer][chunk][q]: 2 xd (columns 2q, 2q+1), xs pairs
  __shared__ float part[3][16 * RT][8][NM];  // warps 1..3's subtree sums [row][column]
  float* O = ptr<float>(pc.a[6]);
  uint32_t cg = 0;
  auto loadx = [&](int b, int l) {  // cp.async: per chunk 256 B of x + 64 B of scales
    for (int e = lane; e < JM * 4 * 20; e += 32) {
      const int ch = e / 20, k = e % 20, u = l + 32 * (ch / 4); if (u >= TU) continue;
      const size_t gch = (size_t)cg * NCH + u * 4 + ch % 4;
      if (k < 16) cp16((uint8_t*)&sx[warp][b][ch][0][0] + 16 * k, ptr<const uint8_t>(pc.a[4]) + gch * 256 + 16 * k);
      else cp16((uint8_t*)&sd[warp][b][ch][0] + 16 * (k - 16), ptr<const uint8_t>(pc.a[5]) + gch * 64 + 16 * (k - 16));
    }
    asm volatile("cp.async.commit_group;");
  };
  pdl_wait();
#pragma unroll 1
  for (uint32_t c0 = 0; c0 < ncol; c0 += 8, cg++) {
    const uint32_t nc = min(8u, ncol - c0);
    float st[3][NM][RT][4];  // butterfly stack within the warp's 8 lanes
    if (c0) __syncthreads();  // part[] of the previous group is read
    loadw(0, brev5(8 * warp)); loadx(0, brev5(8 * warp));
#pragma unroll
    for (int ii = 0; ii < 8; ii++) {
      const int i = 8 * warp + ii, l = brev5(i), b = ii & 1, xb = NB == 2 ? b : 0;
      if (ii + 1 < 8) loadw(b ^ 1, brev5(i + 1));
      if (NB == 2 && ii + 1 < 8) { loadx(xb ^ 1, brev5(i + 1)); asm volatile("cp.async.wait_group 1;"); } else asm volatile("cp.async.wait_group 0;");
      __syncwarp();
      float P[NM][RT][4];  // this lane's sum over its units, j ascending, from 0 (as k_mv's acc)
#pragma unroll
      for (int m = 0; m < NM; m++) for (int rt = 0; rt < RT; rt++) for (int e = 0; e < 4; e++) P[m][rt][e] = 0.f;
#pragma unroll
      for (int j = 0; j < JM; j++) {
        if (l + 32 * j >= TU) continue;
        float t[NM][RT][4];
#pragma unroll
        for (int m = 0; m < NM; m++) for (int rt = 0; rt < RT; rt++) for (int e = 0; e < 4; e++) t[m][rt][e] = 0.f;
#pragma unroll
        for (int c = 0; c < 4; c++) {
          const int ch = j * 4 + c;
          const uint2 bx = sx[warp][xb][ch][g][q]; const uint32_t bf[2] = {bx.x, bx.y};
          const float4 ds = sd[warp][xb][ch][q];
#pragma unroll
          for (int m = 0; m < NM; m++)
#pragma unroll
          for (int rt = 0; rt < RT; rt++) {
            const uint32_t ya = (wd(w[b][j][m][rt][0], c) >> (8 * q)) & 0xFF, yb = (wd(w[b][j][m][rt][1], c) >> (8 * q)) & 0xFF;
            const uint32_t af[4] = {spread4(ya & 15), spread4(yb & 15), spread4(ya >> 4), spread4(yb >> 4)};
            int cc[4] = {0, 0, 0, 0}; mma32(cc, af, bf);
            float* tt = t[m][rt];
            tt[0] = __fadd_rn(tt[0], __fsub_rn(__fmul_rn(ds.x, (float)cc[0]), ds.z)); tt[1] = __fadd_rn(tt[1], __fsub_rn(__fmul_rn(ds.y, (float)cc[1]), ds.w));
            tt[2] = __fadd_rn(tt[2], __fsub_rn(__fmul_rn(ds.x, (float)cc[2]), ds.z)); tt[3] = __fadd_rn(tt[3], __fsub_rn(__fmul_rn(ds.y, (float)cc[3]), ds.w));
          }
        }
#pragma unroll
        for (int m = 0; m < NM; m++)
#pragma unroll
        for (int rt = 0; rt < RT; rt++) {
          const float da = h2f(dw[b][j][m][rt][0]), db = h2f(dw[b][j][m][rt][1]);
          float* pp = P[m][rt]; const float* tt = t[m][rt];
          pp[0] = __fadd_rn(pp[0], __fmul_rn(da, tt[0])); pp[1] = __fadd_rn(pp[1], __fmul_rn(da, tt[1]));
          pp[2] = __fadd_rn(pp[2], __fmul_rn(db, tt[2])); pp[3] = __fadd_rn(pp[3], __fmul_rn(db, tt[3]));
        }
      }
      if (NB == 1 && ii + 1 < 8) { __syncwarp(); loadx(0, brev5(i + 1)); }  // single buffer: the next lane's x after this one's math
      int lv = 0;  // push P: merge with finished subtrees (binary counter on ii), left = earlier lanes
#pragma unroll
      for (int k = 0; k < 3; k++) {
        if (((ii >> k) & 1) == 0) break;
#pragma unroll
        for (int m = 0; m < NM; m++) for (int rt = 0; rt < RT; rt++) for (int e = 0; e < 4; e++) P[m][rt][e] = __fadd_rn(st[k][m][rt][e], P[m][rt][e]);
        lv = k + 1;
      }
      if (lv < 3) {
#pragma unroll
        for (int m = 0; m < NM; m++) for (int rt = 0; rt < RT; rt++) for (int e = 0; e < 4; e++) st[lv][m][rt][e] = P[m][rt][e];
      } else if (warp) {
#pragma unroll
        for (int m = 0; m < NM; m++) for (int rt = 0; rt < RT; rt++) for (int e = 0; e < 4; e++) part[warp - 1][16 * rt + g + (e >> 1) * 8][2 * q + (e & 1)][m] = P[m][rt][e];
      } else {
#pragma unroll
        for (int m = 0; m < NM; m++) for (int rt = 0; rt < RT; rt++) for (int e = 0; e < 4; e++) st[0][m][rt][e] = P[m][rt][e];  // warp 0's subtree, kept
      }
      if (NB == 2) __syncwarp();  // this buffer is refilled two lanes later
    }
    __syncthreads();
    if (warp == 0)
#pragma unroll
      for (int rt = 0; rt < RT; rt++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const uint32_t rr = 16 * rt + g + (e >> 1) * 8, cl = 2 * q + (e & 1), row = r0 + rr;
        if (row >= rows || cl >= nc) continue;
        float v[NM];
#pragma unroll
        for (int m = 0; m < NM; m++) v[m] = __fadd_rn(__fadd_rn(st[0][m][rt][e], part[0][rr][cl][m]), __fadd_rn(part[1][rr][cl][m], part[2][rr][cl][m]));
        float y = v[0];
        if (MODE == 2) y = y / (1.f + expf(-y)) * v[NM - 1];
        float* o = O + (size_t)(c0 + cl) * ldo + row; *o = MODE == 1 ? *o + y : y;
      }
  }
}

template <int TY, bool ADD>
__global__ void __launch_bounds__(256, GMINB) k_gemm(PC pc) {
  pdl_trigger(); pdl_wait();
  extern __shared__ __align__(16) uint8_t gsm[];
  uint8_t* Wq = gsm;                                  // [GBM][GRS] int8
  uint8_t* Xq = Wq + GBM * GRS;                       // [GBN][GRS] int8
  float* Ws = (float*)(Xq + GBN * GRS);               // Q4_K: d*sc [GBM][4], dmin*m [GBM][4]; Q6_K: d*sc [GBM][8]
  float* Wm = Ws + GBM * 4;
  float* Xd = Ws + GBM * 8;                           // [GBN][4] scale per 32
  float* Xs = Xd + GBN * 4;                           // [GBN][4] scale * sum per 32
  const uint32_t rows = pc.u0, T = pc.u1, ldo = pc.u2, K = pc.u3, NB = K / 256, tid = threadIdx.x;
  const uint32_t m0 = blockIdx.y * GBM, n0 = blockIdx.x * GBN;  // token tiles of one weight tile run back to back (weights read once from DRAM)
  const int lane = tid & 31, warp = tid >> 5, wm = warp & 3, wn = warp >> 2, g = lane >> 2, tg = lane & 3;
  // registers of the next step: weights 2 items, x 2 items + 1 scale item per thread
  uint4 fq[2], fh[2], fc[2]; float fd[2]; uint4 xq[2]; float xdv, xsv;
  auto fetch = [&](uint32_t st) {
#pragma unroll
    for (int t = 0; t < 2; t++) {
      uint32_t e = tid + 256 * t, r = e / 4, w = e % 4; size_t blk = (size_t)min(m0 + r, rows - 1) * NB + st / 2;
      if (TY == GGML_Q4_K) { fq[t] = ptr<const uint4>(pc.a[0])[blk * 8 + 4 * (st % 2) + w]; fh[t] = ptr<const uint4>(pc.a[1])[blk]; }
      else if constexpr (TY == GGML_Q3_K) {  // item w: unit u = w / 2 (qs of half st % 2, hmask), groups j = 2 (w % 2) + 0, 1
        const size_t qi = (blk * 2 + (w >> 1)) * 3;
        fq[t] = ptr<const uint4>(pc.a[0])[qi + 1 + st % 2]; fc[t] = ptr<const uint4>(pc.a[0])[qi]; fh[t] = ptr<const uint4>(pc.a[1])[blk];
      } else if constexpr (TY == GGML_Q1_0) {  // one block of 128 per step; item w = word w
        const size_t b1 = (size_t)min(m0 + r, rows - 1) * (K / 128) + st; fq[t] = ptr<const uint4>(pc.a[0])[b1]; fd[t] = h2f(ptr<const uint16_t>(pc.a[1])[b1]);
      } else if constexpr (TY == GGML_Q2_0) {  // two blocks of 64 per step; item w: block w / 2, words 2 (w % 2), +1
        const size_t b2 = (size_t)min(m0 + r, rows - 1) * (K / 64) + 2 * st + (w >> 1); fq[t] = ptr<const uint4>(pc.a[0])[b2]; fd[t] = h2f(ptr<const uint16_t>(pc.a[1])[b2]);
      } else {
        uint32_t lh = (w >> 1) & 1, sel = w & 1; size_t qi = (blk * 4 + 2 * (st % 2) + lh) * 3;
        fq[t] = ptr<const uint4>(pc.a[0])[qi + sel]; fc[t] = ptr<const uint4>(pc.a[0])[qi + 2]; fh[t] = ptr<const uint4>(pc.a[1])[blk];
        fd[t] = h2f(ptr<const uint16_t>(pc.a[2])[blk]);
      }
      uint32_t c = e / 8, i = e % 8, tk = min(n0 + c, T - 1);
      xq[t] = ptr<const uint4>(pc.a[3])[(size_t)tk * (K / 16) + st * 8 + i];
    }
    uint32_t c = tid / 4, sb = tid % 4, tk = min(n0 + c, T - 1);
    xdv = ptr<const float>(pc.a[4])[(size_t)tk * (K / 32) + st * 4 + sb];
    const float* s16 = ptr<const float>(pc.a[5]) + (size_t)tk * (K / 16) + st * 8 + 2 * sb; xsv = s16[0] + s16[1];
  };
  auto store = [&](uint32_t st) {
#pragma unroll
    for (int t = 0; t < 2; t++) {
      uint32_t e = tid + 256 * t, r = e / 4, w = e % 4;
      if (TY == GGML_Q4_K) {  // qs uint4 w of this half: low nibbles = positions 64(w/2) + 16(w%2).., high nibbles 32 further
        uint32_t jl = w >> 1, h = w & 1; uint4 q = fq[t];
        *(uint4*)(Wq + r * GRS + 16 * (4 * jl + h)) = make_uint4(q.x & 0x0F0F0F0F, q.y & 0x0F0F0F0F, q.z & 0x0F0F0F0F, q.w & 0x0F0F0F0F);
        *(uint4*)(Wq + r * GRS + 16 * (4 * jl + h + 2)) = make_uint4((q.x >> 4) & 0x0F0F0F0F, (q.y >> 4) & 0x0F0F0F0F, (q.z >> 4) & 0x0F0F0F0F, (q.w >> 4) & 0x0F0F0F0F);
        int sc, mn; scale_min_r(fh[t], 4 * (st % 2) + w, sc, mn);
        Ws[r * 4 + w] = h2f(fh[t].x & 0xFFFF) * sc; Wm[r * 4 + w] = h2f(fh[t].x >> 16) * mn;
      } else if constexpr (TY == GGML_Q3_K) {  // q3 - 4 as int8 (q3 ^ 4, then sign-extend bit 2), scale d (sc - 32) per 16
        const uint32_t u = w >> 1, n = st % 2;
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          const uint32_t j = 2 * (w & 1) + jj; uint32_t o[4];
#pragma unroll
          for (int k = 0; k < 4; k++) {
            const uint32_t q = ((wd(fq[t], k) >> (2 * j)) & 0x03030303) | (((wd(fc[t], k) >> (4 * n + j)) & 0x01010101) << 2), m = q ^ 0x04040404;
            o[k] = m | (((m & 0x04040404) >> 2) * 0xF8);
          }
          *(uint4*)(Wq + r * GRS + 32 * j + 16 * u) = make_uint4(o[0], o[1], o[2], o[3]);
          Ws[r * 8 + 2 * j + u] = h2f(fh[t].x & 0xFFFF) * q3scale(fh[t], 8 * n + 2 * j + u);
        }
      } else if constexpr (TY == GGML_Q1_0) {  // word w = positions 32w..: byte i, bit k = position 4k + i -> 2 bit - 1 as int8
        uint32_t o[8];
#pragma unroll
        for (int k = 0; k < 8; k++) o[k] = ~(((wd(fq[t], w) >> k) & 0x01010101u) * 0xFEu);
        *(uint4*)(Wq + r * GRS + 32 * w) = make_uint4(o[0], o[1], o[2], o[3]); *(uint4*)(Wq + r * GRS + 32 * w + 16) = make_uint4(o[4], o[5], o[6], o[7]);
        Ws[r * 8 + 2 * w] = Ws[r * 8 + 2 * w + 1] = fd[t];
      } else if constexpr (TY == GGML_Q2_0) {  // words c = 2 (w % 2), +1 of block w / 2: byte i, pair k = position 16c + 4k + i -> q - 1
#pragma unroll
        for (int cc = 0; cc < 2; cc++) {
          const uint32_t c = 2 * (w & 1) + cc; uint32_t o[4];
#pragma unroll
          for (int k = 0; k < 4; k++) o[k] = ((((wd(fq[t], c) >> (2 * k)) & 0x03030303) | 0x80808080) - 0x01010101) ^ 0x80808080;
          *(uint4*)(Wq + r * GRS + 64 * (w >> 1) + 16 * c) = make_uint4(o[0], o[1], o[2], o[3]);
          Ws[r * 8 + 4 * (w >> 1) + c] = fd[t];
        }
      } else {  // item (r, lh, sel): unit 2n + lh, source A (sel 0) or B (sel 1) -> groups g = sel, sel + 2 at slot 2g + lh
        uint32_t lh = (w >> 1) & 1, sel = w & 1, n = st % 2;
#pragma unroll
        for (int hi = 0; hi < 2; hi++) {
          uint32_t gg = sel + 2 * hi; uint32_t o[4];
#pragma unroll
          for (int k = 0; k < 4; k++) {
            uint32_t q = ((hi == 0 ? wd(fq[t], k) : wd(fq[t], k) >> 4) & 0x0F0F0F0F) | (((wd(fc[t], k) >> (2 * gg)) & 0x03030303) << 4);
            uint32_t m = q ^ 0x20202020, sg = m & 0x20202020; o[k] = m | (sg << 1) | (sg << 2);  // q - 32 as int8, no carries
          }
          *(uint4*)(Wq + r * GRS + 16 * (2 * gg + lh)) = make_uint4(o[0], o[1], o[2], o[3]);
          Ws[r * 8 + 2 * gg + lh] = fd[t] * (float)(int8_t)bt(fh[t], 8 * n + lh + 2 * gg);
        }
      }
      *(uint4*)(Xq + (e / 8) * GRS + 16 * (e % 8)) = xq[t];
    }
    Xd[tid] = xdv; Xs[tid] = xsv;  // [c][sb] with c = tid / 4, sb = tid % 4
  };
  float acc[2][4][4];
#pragma unroll
  for (int i = 0; i < 2; i++) for (int j = 0; j < 4; j++) for (int k = 0; k < 4; k++) acc[i][j][k] = 0;
  const uint32_t NS = K / GKS;
  for (uint32_t st = 0; st < NS; st++) {
    constexpr bool pref = GPREF || TY == GGML_Q1_0 || TY == GGML_Q2_0;  // prefetch: faster for the 1-2 bit types (measured), spills for Q3_K
    if (!pref || st == 0) fetch(st);
    store(st);
    __syncthreads();
    if (pref && st + 1 < NS) fetch(st + 1);
#pragma unroll kGKK
    for (int kk = 0; kk < 4; kk++) {  // 32 positions
      uint32_t a[2][4], b[4][2];
#pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        const uint8_t* r0 = Wq + (wm * 32 + mt * 16 + g) * GRS + kk * 32 + tg * 4;
        a[mt][0] = *(const uint32_t*)r0; a[mt][1] = *(const uint32_t*)(r0 + 8 * GRS); a[mt][2] = *(const uint32_t*)(r0 + 16); a[mt][3] = *(const uint32_t*)(r0 + 8 * GRS + 16);
      }
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        const uint8_t* c0 = Xq + (wn * 32 + nt * 8 + g) * GRS + kk * 32 + tg * 4;
        b[nt][0] = *(const uint32_t*)c0; b[nt][1] = *(const uint32_t*)(c0 + 16);
      }
#pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        const int ra = wm * 32 + mt * 16 + g, rb = ra + 8;
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          const int ta = wn * 32 + nt * 8 + tg * 2, tb = ta + 1;
          if (TY == GGML_Q4_K) {
            int c[4] = {0, 0, 0, 0}; mma32(c, a[mt], b[nt]);
            if (GEXP == 1) { acc[mt][nt][0] += c[0]; acc[mt][nt][1] += c[1]; acc[mt][nt][2] += c[2]; acc[mt][nt][3] += c[3]; continue; }  // timing only
            const float wa = Ws[ra * 4 + kk], wb = Ws[rb * 4 + kk], da = Xd[ta * 4 + kk], db = Xd[tb * 4 + kk];
            acc[mt][nt][0] += wa * da * c[0] - Wm[ra * 4 + kk] * Xs[ta * 4 + kk];
            acc[mt][nt][1] += wa * db * c[1] - Wm[ra * 4 + kk] * Xs[tb * 4 + kk];
            acc[mt][nt][2] += wb * da * c[2] - Wm[rb * 4 + kk] * Xs[ta * 4 + kk];
            acc[mt][nt][3] += wb * db * c[3] - Wm[rb * 4 + kk] * Xs[tb * 4 + kk];
          } else if constexpr (TY == GGML_Q1_0 || TY == GGML_Q2_0) {  // one weight scale per 32 (and more): one k32 mma
            int c[4] = {0, 0, 0, 0}; mma32(c, a[mt], b[nt]);
            const float wa = Ws[ra * 8 + 2 * kk], wb = Ws[rb * 8 + 2 * kk], da = Xd[ta * 4 + kk], db = Xd[tb * 4 + kk];
            acc[mt][nt][0] = fmaf(__int2float_rn(c[0]), wa * da, acc[mt][nt][0]); acc[mt][nt][1] = fmaf(__int2float_rn(c[1]), wa * db, acc[mt][nt][1]);
            acc[mt][nt][2] = fmaf(__int2float_rn(c[2]), wb * da, acc[mt][nt][2]); acc[mt][nt][3] = fmaf(__int2float_rn(c[3]), wb * db, acc[mt][nt][3]);
          } else {  // two 16-position halves with their own scale
            int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
            uint32_t a0[2] = {a[mt][0], a[mt][1]}, a1[2] = {a[mt][2], a[mt][3]};
            mma16(c0, a0, b[nt][0]); mma16(c1, a1, b[nt][1]);
            const float da = Xd[ta * 4 + kk], db = Xd[tb * 4 + kk];
            const float wa0 = Ws[ra * 8 + 2 * kk], wa1 = Ws[ra * 8 + 2 * kk + 1], wb0 = Ws[rb * 8 + 2 * kk], wb1 = Ws[rb * 8 + 2 * kk + 1];
            acc[mt][nt][0] += da * (wa0 * c0[0] + wa1 * c1[0]);
            acc[mt][nt][1] += db * (wa0 * c0[1] + wa1 * c1[1]);
            acc[mt][nt][2] += da * (wb0 * c0[2] + wb1 * c1[2]);
            acc[mt][nt][3] += db * (wb0 * c0[3] + wb1 * c1[3]);
          }
        }
      }
    }
    __syncthreads();
  }
  float* O = ptr<float>(pc.a[6]);
#pragma unroll
  for (int mt = 0; mt < 2; mt++)
#pragma unroll
    for (int nt = 0; nt < 4; nt++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        uint32_t r = m0 + wm * 32 + mt * 16 + g + (e >> 1) * 8, t = n0 + wn * 32 + nt * 8 + tg * 2 + (e & 1);
        if (r < rows && t < T) { size_t o = (size_t)t * ldo + r; O[o] = ADD ? O[o] + acc[mt][nt][e] : acc[mt][nt][e]; }
      }
}

// ---- prefill attention (flash-attention on the tensor cores, head dim 128, causal) ----
// Block = (KV head, 16 query rows); warp w = query head kvh * G + w, so each K/V tile in shared memory serves all G heads.
// Q (f32 rows after RoPE) -> f16 fragments; S = Q K^T and O += P V with mma m16n8k16 (f16 in, f32 accumulate); online
// softmax in registers. Keys 0 .. p0 + row (p0 = state[1]: earlier micro-batches' keys included).
// a0 q [T][NH][128], a1 K cache, a2 V cache (this layer), a5 out [T][NH][128] f32; u0 max ctx, u1 NH, u2 NKV, u3 T.
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* smem) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((uint32_t)__cvta_generic_to_shared(smem)));
}
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma_h16(uint32_t* c, const uint32_t* a, const uint32_t* b) {  // f16 accumulate
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *(uint32_t*)&h; }

// Block = (KV head, 32 query rows), 2G warps: warp w = head kvh * G + w % G, rows t0 + 16 (w / G) .. +15. K/V tiles of
// AKT keys go through a 2-stage cp.async pipeline (int8 KV: converted to f16 by the loading threads instead). Keys >= nk
// are zero-filled: P * NaN of a stale row would be NaN.
constexpr int AKT = 32, ARS = 136, AWT = 2;  // keys per tile (32: 2 blocks per SM; 64 was 4% slower at 8k); smem row stride in halves (272 B); 16-row groups per block
template <int HD = 128, int KT = AKT> __host__ __device__ constexpr int attn_smem() { return 2 * 2 * KT * (HD + 8) * 2; }
// DS > 1 (Gemma's head dim 512): DS warps share one (head, 16 rows): each takes HD / DS of the dims for Q K^T (partial
// scores summed through shared memory, so all DS hold the same S) and for O. G = heads per block (blocks x = NKV * NH /
// NKV / G). Extra shared memory: the partial scores, [warps][32 lanes][KT / 2] floats.
template <int HD, int KT, int G, int DS> __host__ __device__ constexpr int attn_smem_ds() { return attn_smem<HD, KT>() + G * DS * 32 * (KT / 2) * 4; }
// HD 256 (Qwen3.5): QS = 2 HD (q | gate per head: the output is gated, as attn_merge does), KT 32 keys, WT 1 row group
// GEM (Gemma 4): no score scale (q, k RMS-normed), f0 (bits) = sliding window (0: none)
template <int G, bool KV8, int HD = 128, int QS = 128, int KT = AKT, int WT = AWT, bool GEM = false, int DS = 1>
__global__ void __launch_bounds__(32 * G * WT * DS) k_attn_prefill(PC pc) {
  pdl_trigger(); pdl_wait();
  extern __shared__ __align__(16) uint8_t asm_[];
  constexpr int NT = 32 * G * WT * DS, RS = HD + 8, HW = HD / DS;  // RS: smem row stride in halves; HW: dims per warp
  const uint32_t NH = pc.u1, NKV = pc.u2, T = pc.u3, ctx = pc.u0, nsub = NH / NKV / G, kvh = blockIdx.x / nsub, t0 = (gridDim.y - 1 - blockIdx.y) * 16 * WT;
  const uint32_t p0 = ptr<uint32_t>(pc.a[7])[1], sl = (uint32_t)pc.a[4];  // a4: slot (its page table)
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wq = warp / DS, wd = warp % DS, g = lane >> 2, tg = lane & 3;
  const int h = kvh * (NH / NKV) + (blockIdx.x % nsub) * G + wq % G;
  const uint32_t r0 = t0 + 16 * (wq / G);  // this warp's first row
  const uint32_t nk = p0 + min(t0 + 16 * WT, T), nkw = p0 + min(r0 + 16, T);  // keys of the block / of this warp
  auto Kst = [&](int b) { return (__half*)asm_ + b * 2 * KT * RS; };
  auto issue = [&](uint32_t k0, int b) {
    __half* Ks = Kst(b); __half* Vs = Ks + KT * RS;
    for (uint32_t i = threadIdx.x; i < KT * (HD / 8); i += NT) {  // 16-byte pieces: key r, dims 8c..8c+7
      uint32_t r = i / (HD / 8), c = i % (HD / 8), kp = k0 + r; size_t row = (size_t)kvh * ctx + kvcell(sl, min(kp, nk - 1));
      if constexpr (!KV8) {
        const uint32_t n = kp < nk ? 16 : 0;  // src size 0: zero fill
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"((uint32_t)__cvta_generic_to_shared(Ks + r * RS + 8 * c)), "l"(ptr<const uint4>(pc.a[1]) + row * (HD / 8) + c), "r"(n));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"((uint32_t)__cvta_generic_to_shared(Vs + r * RS + 8 * c)), "l"(ptr<const uint4>(pc.a[2]) + row * (HD / 8) + c), "r"(n));
      }
    }
    asm volatile("cp.async.commit_group;");
  };
  // int8 KV: the next tile's raw bytes and scales go to registers before the current tile's math (kvload), and are
  // converted into the f16 tile after it (kvstore), so the global loads overlap the tensor-core work
  constexpr int NP = (KT * (HD / 8) + NT - 1) / NT;  // 8-dim pieces per thread
  uint2 kq[2][KV8 ? NP : 1]; uint16_t ks[2][KV8 ? NP : 1];
  auto kvload = [&](uint32_t k0) {
#pragma unroll
    for (int p = 0; p < NP; p++) {
      const uint32_t i = threadIdx.x + p * NT, r = i / (HD / 8), c = i % (HD / 8), kp = k0 + r;
#pragma unroll
      for (int s = 0; s < 2; s++) { kq[s][p] = make_uint2(0, 0); ks[s][p] = 0; }
      if (i < KT * (HD / 8) && kp < nk) {
        const size_t row = (size_t)kvh * ctx + kvcell(sl, kp);
#pragma unroll
        for (int s = 0; s < 2; s++) {
          const uint64_t base = s ? pc.a[2] : pc.a[1];
          kq[s][p] = ptr<const uint2>(base)[row * (HD / 8) + c]; ks[s][p] = ptr<const uint16_t>(base + (uint64_t)NKV * ctx * HD)[row * (HD / 32) + c / 4];
        }
      }
    }
  };
  auto kvstore = [&](int b) {
    __half* Ks = Kst(b); __half* Vs = Ks + KT * RS;
#pragma unroll
    for (int p = 0; p < NP; p++) {
      const uint32_t i = threadIdx.x + p * NT, r = i / (HD / 8), c = i % (HD / 8);
      if (i >= KT * (HD / 8)) continue;
#pragma unroll
      for (int s = 0; s < 2; s++) {
        const uint2 q = kq[s][p]; const float sc = h2f(ks[s][p]);  // keys >= nk: 0 (P * NaN of a stale row would be NaN)
        *(uint4*)((s ? Vs : Ks) + r * RS + 8 * c) = make_uint4(pack_h2((int8_t)q.x * sc, (int8_t)(q.x >> 8) * sc), pack_h2((int8_t)(q.x >> 16) * sc, (int8_t)(q.x >> 24) * sc),
                                                              pack_h2((int8_t)q.y * sc, (int8_t)(q.y >> 8) * sc), pack_h2((int8_t)(q.y >> 16) * sc, (int8_t)(q.y >> 24) * sc));
      }
    }
  };
  const uint32_t WIN = GEM ? __float_as_uint(pc.f0) : 0u, qf = p0 + t0;  // window: the block's first row sees keys > qf - WIN
  const uint32_t kst = WIN && qf + 1 > WIN ? (qf + 1 - WIN) / KT * KT : 0;
  if constexpr (KV8) { kvload(kst); kvstore(0); } else issue(kst, 0);
  // Q fragments: rows r0 + g (+8), 8 chunks of 16 dims
  uint32_t qa[HW / 16][4];
  {
    const float* Q = ptr<const float>(pc.a[0]);
    const uint32_t ra = min(r0 + g, T - 1), rb = min(r0 + g + 8, T - 1);
    const float* qa_ = Q + ((size_t)ra * NH + h) * QS + wd * HW; const float* qb_ = Q + ((size_t)rb * NH + h) * QS + wd * HW;
#pragma unroll
    for (int kc = 0; kc < HW / 16; kc++) {
      int d = kc * 16 + tg * 2;
      float2 a0 = *(const float2*)(qa_ + d), b0 = *(const float2*)(qb_ + d), a1 = *(const float2*)(qa_ + d + 8), b1 = *(const float2*)(qb_ + d + 8);
      qa[kc][0] = pack_h2(a0.x, a0.y); qa[kc][1] = pack_h2(b0.x, b0.y); qa[kc][2] = pack_h2(a1.x, a1.y); qa[kc][3] = pack_h2(b1.x, b1.y);
    }
  }
  // O accumulates in f16 (as llama.cpp does: f32 accumulation is half rate on GeForce); S = Q K^T stays f32
  uint32_t o[HW / 8][2] = {};  // half2: row g / g + 8, dims wd * HW + j*8 + 2tg, +1
  float m[2] = {-1e30f, -1e30f}, l[2] = {0, 0};
  const float scale = GEM ? 1.f : HD == 128 ? 0.08838834764831845f : 0.0625f;  // 1 / sqrt(HD)
  const uint32_t qpa = p0 + r0 + g, qpb = qpa + 8;
  const int mi = lane >> 3, rr = lane & 7;
  for (uint32_t k0 = kst, it = 0; k0 < nk; k0 += KT, it++) {
    const int b = it & 1;
    if constexpr (KV8) { if (k0 + KT < nk) kvload(k0 + KT); }
    else if (k0 + KT < nk) { issue(k0 + KT, b ^ 1); asm volatile("cp.async.wait_group 1;"); } else asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    if (k0 < nkw) {  // warp-uniform: the first row group needs fewer keys
      const __half* Ks = Kst(b); const __half* Vs = Ks + KT * RS;
      // S = Q K^T: 16 rows x AKT keys; K B-fragments by ldmatrix (rows = keys, 4 matrices = 32 dims)
      float s[KT / 8][4];
#pragma unroll
      for (int j = 0; j < KT / 8; j++) {
        s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0;
#pragma unroll
        for (int kc = 0; kc < HW / 16; kc += 2) {
          uint32_t kb[4]; ldsm4(kb, Ks + (j * 8 + rr) * RS + wd * HW + kc * 16 + mi * 8);
          mma_f16(s[j], qa[kc], kb); mma_f16(s[j], qa[kc + 1], kb + 2);
        }
      }
      if constexpr (DS == 2) {  // add the partner's partial scores (a + b == b + a: both warps get the same S)
        float* sx = (float*)(asm_ + attn_smem<HD, KT>());  // [warp][KT / 2][32 lanes]
#pragma unroll
        for (int j = 0; j < KT / 8; j++)
#pragma unroll
          for (int e = 0; e < 4; e++) sx[(warp * (KT / 2) + j * 4 + e) * 32 + lane] = s[j][e];
        asm volatile("bar.sync %0, 64;" :: "r"(1 + wq));  // the pair only (other warps may skip this tile)
#pragma unroll
        for (int j = 0; j < KT / 8; j++)
#pragma unroll
          for (int e = 0; e < 4; e++) s[j][e] += sx[((warp ^ 1) * (KT / 2) + j * 4 + e) * 32 + lane];
      }
      float mx[2] = {-1e30f, -1e30f};
      const bool full = k0 + KT <= qpa + 1 && (!WIN || qpb < k0 + WIN);  // no masking in this tile for rows a and b
#pragma unroll
      for (int j = 0; j < KT / 8; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          uint32_t kp = k0 + j * 8 + tg * 2 + (e & 1), qp = e < 2 ? qpa : qpb;
          float v = full || (kp <= qp && (!WIN || qp < kp + WIN)) ? s[j][e] * scale : -1e30f; s[j][e] = v; mx[e >> 1] = fmaxf(mx[e >> 1], v);
        }
      float cf[2];
#pragma unroll
      for (int r = 0; r < 2; r++) {
        mx[r] = fmaxf(mx[r], __shfl_xor_sync(~0u, mx[r], 1)); mx[r] = fmaxf(mx[r], __shfl_xor_sync(~0u, mx[r], 2));
        float mn = fmaxf(m[r], mx[r]); cf[r] = __expf(m[r] - mn); m[r] = mn; l[r] *= cf[r];
      }
#pragma unroll
      {
        const __half2 ca = __float2half2_rn(cf[0]), cb = __float2half2_rn(cf[1]);
        for (int j = 0; j < HW / 8; j++) { *(__half2*)&o[j][0] = __hmul2(*(__half2*)&o[j][0], ca); *(__half2*)&o[j][1] = __hmul2(*(__half2*)&o[j][1], cb); }
      }
      uint32_t pa[KT / 16][4];  // P as A fragments: chunks of 16 keys
#pragma unroll
      for (int j = 0; j < KT / 8; j++) {
        float p0_ = __expf(s[j][0] - m[0]), p1_ = __expf(s[j][1] - m[0]), p2_ = __expf(s[j][2] - m[1]), p3_ = __expf(s[j][3] - m[1]);
        if constexpr (GEM) {  // a window can mask a whole tile of a row that has no key yet (m = -1e30): those are 0, not exp(0)
          if (s[j][0] <= -1e29f) p0_ = 0; if (s[j][1] <= -1e29f) p1_ = 0; if (s[j][2] <= -1e29f) p2_ = 0; if (s[j][3] <= -1e29f) p3_ = 0;
        }
        l[0] += p0_ + p1_; l[1] += p2_ + p3_;
        pa[j / 2][(j & 1) * 2] = pack_h2(p0_, p1_); pa[j / 2][(j & 1) * 2 + 1] = pack_h2(p2_, p3_);
      }
      // O += P V: V B-fragments via ldmatrix.trans
#pragma unroll
      for (int kc = 0; kc < KT / 16; kc++)
#pragma unroll
        for (int nd = 0; nd < HW / 16; nd++) {  // dims nd*16 .. +15 = n-tiles 2nd, 2nd+1
          uint32_t b0, b1, b2, b3;
          const __half* vp = Vs + (kc * 16 + (mi & 1) * 8 + rr) * RS + wd * HW + nd * 16 + (mi >> 1) * 8;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"((uint32_t)__cvta_generic_to_shared(vp)));
          uint32_t bb0[2] = {b0, b1}, bb1[2] = {b2, b3};
          mma_h16(o[2 * nd], pa[kc], bb0); mma_h16(o[2 * nd + 1], pa[kc], bb1);
        }
    }
    if constexpr (KV8) { if (k0 + KT < nk) kvstore(b ^ 1); }  // (b ^ 1 was last read in the previous iteration, before its final barrier)
    __syncthreads();  // buffer b is refilled by the next iteration's issue
  }
#pragma unroll
  for (int r = 0; r < 2; r++) { l[r] += __shfl_xor_sync(~0u, l[r], 1); l[r] += __shfl_xor_sync(~0u, l[r], 2); }
  float* O = ptr<float>(pc.a[5]);
  const uint32_t ra = r0 + g, rb = ra + 8;
#pragma unroll
  for (int j = 0; j < HW / 8; j++) {
    int d = wd * HW + j * 8 + tg * 2;
    const float2 fa = __half22float2(*(__half2*)&o[j][0]), fb = __half22float2(*(__half2*)&o[j][1]);
    float2 ya = make_float2(fa.x / l[0], fa.y / l[0]), yb = make_float2(fb.x / l[1], fb.y / l[1]);
    if constexpr (QS == 2 * HD) {  // gated (Qwen3.5): y / (1 + exp(-gate)), gate after the head's q in the q buffer
      const float* Q = ptr<const float>(pc.a[0]);
      if (ra < T) { const float* gt = Q + ((size_t)ra * NH + h) * QS + HD + d; ya.x /= 1.f + expf(-gt[0]); ya.y /= 1.f + expf(-gt[1]); }
      if (rb < T) { const float* gt = Q + ((size_t)rb * NH + h) * QS + HD + d; yb.x /= 1.f + expf(-gt[0]); yb.y /= 1.f + expf(-gt[1]); }
    }
    if (ra < T) *(float2*)(O + ((size_t)ra * NH + h) * HD + d) = ya;
    if (rb < T) *(float2*)(O + ((size_t)rb * NH + h) * HD + d) = yb;
  }
}

// ---- prefill GEMM v2 for Q4_K: raw 4-bit weights through a cp.async pipeline, fragments via ldmatrix ----
// Same contract as k_gemm (a5 = scale * sum per 32 here: k_quant_rows output a3). Per K step of 128 (half a Q4_K block):
// shared W = qs bytes [128 rows][64 B] (+16 pad) and headers [128][16 B]; X = int8 [64 tokens][128 B] (+16 pad), x scale
// and sum [64][4]. A fragments: ldmatrix of the raw qs, then the low or high nibbles (= sub-block 2j or 2j+1), so the
// weights are never unpacked into a second copy. Scales go to [kk][row] / [kk][token] pairs once per step.
constexpr int Q4S = 80, Q4XS = 144;  // smem row strides (bytes): conflict-free ldmatrix rows
template <int BN> __host__ __device__ constexpr int q4stage() { return GBM * Q4S + GBM * 16 + BN * Q4XS + BN * 4 * 4 * 2; }  // bytes per pipeline stage
// exact int -> float for |c| < 2^22 at full rate (I2F is quarter rate): the bits of 1.5 * 2^23 + c, minus 1.5 * 2^23
__device__ __forceinline__ uint32_t q4m8(uint32_t w, int k) { return ((((w >> (4 * k)) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u; }  // nibbles k of 4 bytes - 8
__device__ __forceinline__ float i2f_small(int c) { return __int_as_float(0x4B400000 + c) - 12582912.f; }
// GEMM epilogue: the block's tile to O (add: O +=). An add loads all its old values first: written as one read-modify-
// write per element, the loads waited for the previous store (possible aliasing): one memory latency per element.
// r0 / t0: this thread's first row / token (rows + 16 mt + 8 (e >> 1), tokens + 8 nt + (e & 1)).
template <int NT>
__device__ __forceinline__ void gemm_out(const float (&acc)[2][NT][4], float* O, bool add, uint32_t r0, uint32_t t0, uint32_t rows, uint32_t T, uint32_t ldo) {
  float old[2][NT][4];
#pragma unroll
  for (int mt = 0; mt < 2; mt++)
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const uint32_t r = r0 + mt * 16 + (e >> 1) * 8, t = t0 + nt * 8 + (e & 1);
        old[mt][nt][e] = add && r < rows && t < T ? O[(size_t)t * ldo + r] : 0.f;
      }
#pragma unroll
  for (int mt = 0; mt < 2; mt++)
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const uint32_t r = r0 + mt * 16 + (e >> 1) * 8, t = t0 + nt * 8 + (e & 1);
        if (r < rows && t < T) O[(size_t)t * ldo + r] = add ? old[mt][nt][e] + acc[mt][nt][e] : acc[mt][nt][e];
      }
}
// Fused gate + up epilogue (GLU GEMMs): rows 0..63 of the block's accumulators are gate, 64..127 up (u0 = F); writes
// silu(gate) * up quantized like k_quant_rows (per 32 of F): a6 x8 [T][F], then at a6 + 32 u2 bytes xd [T][F/32], then
// x32 = d * sum (u2 = UB * F / 32 floats). The accumulators go through gsm ([128][BN + 8] floats; the K loop is done).
template <int BN>
__device__ __forceinline__ void glu_epilogue(float (&acc)[2][BN / 16][4], uint8_t* gsm, const PC& pc, uint32_t n0) {
  constexpr int NT = BN / 16;
  const uint32_t rows = pc.u0, T = pc.u1, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5, wm = warp & 3, wn = warp >> 2, g = lane >> 2, tg = lane & 3;
  float* Sx = (float*)gsm;  // [128 rows][BN + 8 tokens]
#pragma unroll
  for (int mt = 0; mt < 2; mt++)
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
      for (int h = 0; h < 2; h++)
        *(float2*)&Sx[(wm * 32 + mt * 16 + g + 8 * h) * (BN + 8) + wn * (BN / 2) + nt * 8 + tg * 2] = make_float2(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]);
  __syncthreads();
  int8_t* x8 = ptr<int8_t>(pc.a[6]); float* xd = (float*)(x8 + (size_t)pc.u2 * 32); float* x32 = xd + pc.u2;
  for (uint32_t task = tid; task < 2 * BN; task += 256) {
    const uint32_t c = task % BN, gi = task / BN, t = n0 + c;
    if (t >= T) continue;
    float v[32], amax = 0;
#pragma unroll
    for (int j = 0; j < 32; j++) {
      const float gv = Sx[(gi * 32 + j) * (BN + 8) + c], uv = Sx[(64 + gi * 32 + j) * (BN + 8) + c];
      v[j] = gv / (1.f + expf(-gv)) * uv; amax = fmaxf(amax, fabsf(v[j]));
    }
    const float d = amax / 127.f, id = d > 0 ? 1.f / d : 0.f;
    uint32_t w[8]; int sum = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      int q0 = __float2int_rn(v[4 * j] * id), q1 = __float2int_rn(v[4 * j + 1] * id), q2 = __float2int_rn(v[4 * j + 2] * id), q3 = __float2int_rn(v[4 * j + 3] * id);
      sum += q0 + q1 + q2 + q3; w[j] = (q0 & 0xFF) | (q1 & 0xFF) << 8 | (q2 & 0xFF) << 16 | (uint32_t)(q3 & 0xFF) << 24;
    }
    const size_t o = (size_t)t * rows + blockIdx.y * 64 + gi * 32;  // rows = F
    *(uint4*)(x8 + o) = make_uint4(w[0], w[1], w[2], w[3]); *(uint4*)(x8 + o + 16) = make_uint4(w[4], w[5], w[6], w[7]);
    xd[o / 32] = d; x32[o / 32] = d * (float)sum;
  }
}
// GLU: fused gate + up for the FFN. Block rows 0..63 = gate rows by*64.., 64..127 = the same up rows (a2 up qs, a8 up
// headers, u0 = F); the epilogue computes silu(gate) * up and quantizes it for the down GEMM like k_quant_rows (per 32
// of F): a6 x8 [T][F], then at a6 + 32 u2 bytes xd [T][F/32], then x32 = d * sum (u2 = UB * F / 32 floats).
// Q40: the same kernel for Q4_0 (a0 qs [row][blk][16 B], a1 f16 d [row][blk]): blocks 2j, 2j+1 of a step are the two
// 16 B halves of unit j, low nibbles = positions 0-15, high = 16-31, made signed (q - 8) in registers; no min term (the
// x sums are not read). The old k_gemm_lb Q4_0 path picked words by a per-lane index (divergent branches): 1.6x slower.
__device__ __forceinline__ void cp8(void* smem, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"((uint32_t)__cvta_generic_to_shared(smem)), "l"(g));
}
template <bool ADD, int BN, int MINB, bool GLU = false, bool Q40 = false>
__global__ void __launch_bounds__(256, MINB) k_gemm_q4k(PC pc) {
  constexpr int NT = BN / 16, Q4STAGE = q4stage<BN>();  // n-tiles per warp (2 warps across the tokens)
  pdl_trigger(); pdl_wait();
  extern __shared__ __align__(16) uint8_t gsm[];
  __shared__ float2 WS[4][GBM];   // (d*sc, dmin*m) per sub-block kk of this step, per row
  __shared__ float4 XS[4][BN / 2];  // (xd, xs) of tokens 2i, 2i+1 per kk
  const uint32_t rows = pc.u0, T = pc.u1, ldo = pc.u2, K = pc.u3, NB = K / 256, tid = threadIdx.x;
  const uint32_t m0 = blockIdx.y * GBM, n0 = blockIdx.x * BN;
  const int lane = tid & 31, warp = tid >> 5, wm = warp & 3, wn = warp >> 2, g = lane >> 2, tg = lane & 3;
  auto stage = [&](int b) { return gsm + b * Q4STAGE; };
  auto srow = [&](uint32_t r) { return GLU ? blockIdx.y * 64 + (r & 63) : m0 + r; };  // source row of tile row r
  auto issue = [&](uint32_t st, int b) {  // cp.async this step's tiles into buffer b
    uint8_t* W = stage(b); uint8_t* H = W + GBM * Q4S; uint8_t* X = H + GBM * 16; float* XD = (float*)(X + BN * Q4XS); float* XSUM = XD + BN * 4;
#pragma unroll
    for (int t = 0; t < 2; t++) {  // weights: 128 rows x 4 pieces of 16 B
      uint32_t e = tid + 256 * t, r = e / 4, w = e % 4; size_t blk = (size_t)min(srow(r), rows - 1) * NB + st / 2;
      if constexpr (Q40) cp16(W + r * Q4S + 16 * w, ptr<const uint4>(pc.a[0]) + (size_t)min(srow(r), rows - 1) * (K / 32) + st * 4 + w);
      else cp16(W + r * Q4S + 16 * w, ptr<const uint4>(GLU && r >= 64 ? pc.a[2] : pc.a[0]) + blk * 8 + 4 * (st % 2) + w);
    }
    if constexpr (Q40) { if (tid < GBM) cp8(H + tid * 16, ptr<const uint16_t>(pc.a[1]) + (size_t)min(srow(tid), rows - 1) * (K / 32) + st * 4); }
    else if (tid < GBM) cp16(H + tid * 16, ptr<const uint4>(GLU && tid >= 64 ? pc.a[8] : pc.a[1]) + (size_t)min(srow(tid), rows - 1) * NB + st / 2);
#pragma unroll
    for (int t = 0; t < BN / 32; t++) {  // x: BN tokens x 8 pieces
      uint32_t e = tid + 256 * t, c = e / 8, i = e % 8, tk = min(n0 + c, T - 1);
      cp16(X + c * Q4XS + 16 * i, ptr<const uint4>(pc.a[3]) + (size_t)tk * (K / 16) + st * 8 + i);
    }
    for (uint32_t i = tid; i < 2 * BN; i += 256) {
      uint32_t c = i % BN, tk = min(n0 + c, T - 1);
      if (i < BN) cp16(XD + c * 4, ptr<const float>(pc.a[4]) + (size_t)tk * (K / 32) + st * 4);
      else if (!Q40) cp16(XSUM + c * 4, ptr<const float>(pc.a[5]) + (size_t)tk * (K / 32) + st * 4);
    }
    asm volatile("cp.async.commit_group;");
  };
  float acc[2][NT][4];
#pragma unroll
  for (int i = 0; i < 2; i++) for (int j = 0; j < NT; j++) for (int k = 0; k < 4; k++) acc[i][j][k] = 0;
  // split K (gridDim.z > 1): z covers steps s0 .. s1-1; z = 0 writes / adds to a6, z > 0 its own partial at a8 (summed by
  // k_quant_rows), so the result is deterministic
  const uint32_t NS = K / GKS, s0 = blockIdx.z * NS / gridDim.z, s1 = (blockIdx.z + 1) * NS / gridDim.z;
  issue(s0, 0);
  for (uint32_t st = s0; st < s1; st++) {
    const int b = (st - s0) & 1;
    if (st + 1 < s1) { issue(st + 1, b ^ 1); asm volatile("cp.async.wait_group 1;"); } else asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    uint8_t* W = stage(b); uint8_t* H = W + GBM * Q4S; uint8_t* X = H + GBM * 16; float* XD = (float*)(X + BN * Q4XS); float* XSUM = XD + BN * 4;
    {  // scales of this step: rows (2 per thread), tokens (1 per thread)
#pragma unroll
      for (int t = 0; t < 2; t++) {
        uint32_t e = tid + 256 * t, r = e / 4, w = e % 4;
        if constexpr (Q40) { WS[w][r] = make_float2(h2f(((const uint16_t*)(H + r * 16))[w]), 0.f); continue; }
        uint4 h = *(const uint4*)(H + r * 16);
        int sc, mn; scale_min_r(h, 4 * (st % 2) + w, sc, mn);
        WS[w][r] = make_float2(h2f(h.x & 0xFFFF) * sc, h2f(h.x >> 16) * mn);
      }
      for (uint32_t i = tid; i < 4 * BN; i += 256) {  // token c, sub kk
        uint32_t kk = i / BN, c = i % BN;
        float* xs4 = (float*)&XS[kk][c / 2]; xs4[(c & 1) * 2] = XD[c * 4 + kk]; xs4[(c & 1) * 2 + 1] = XSUM[c * 4 + kk];
      }
    }
    __syncthreads();
#pragma unroll
    for (int jl = 0; jl < 2; jl++) {  // unit pair: sub-blocks kk = 2jl (low nibbles), 2jl + 1 (high nibbles)
      uint32_t ar[2][4];
#pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        const int mi = lane >> 3, rr = lane & 7;
        ldsm4(ar[mt], W + (wm * 32 + mt * 16 + (mi & 1) * 8 + rr) * Q4S + (2 * jl + (mi >> 1)) * 16);
      }
#pragma unroll
      for (int hi = 0; hi < 2; hi++) {
        const int kk = 2 * jl + hi;
        uint32_t bf[NT][2];
#pragma unroll
        for (int np = 0; np < NT / 2; np++) {  // n-tiles 2np, 2np+1
          const int mi = lane >> 3, rr = lane & 7; uint32_t r4[4];
          ldsm4(r4, X + (wn * (BN / 2) + (2 * np + (mi >> 1)) * 8 + rr) * Q4XS + kk * 32 + (mi & 1) * 16);
          bf[2 * np][0] = r4[0]; bf[2 * np][1] = r4[1]; bf[2 * np + 1][0] = r4[2]; bf[2 * np + 1][1] = r4[3];
        }
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
          uint32_t a[4];
#pragma unroll
          for (int k = 0; k < 4; k++)
            if constexpr (Q40) a[k] = q4m8(ar[mt][2 * hi + (k & 1)], k >> 1);  // block 2jl + hi: lo nibbles = k 0-15, hi = 16-31, minus 8
            else a[k] = hi ? (ar[mt][k] >> 4) & 0x0F0F0F0F : ar[mt][k] & 0x0F0F0F0F;
          const float2 wa = WS[kk][wm * 32 + mt * 16 + g], wb = WS[kk][wm * 32 + mt * 16 + g + 8];
#pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            int c[4] = {0, 0, 0, 0};
            if (GEXP == 2) { c[0] = a[0] ^ bf[nt][0]; c[1] = a[1] ^ bf[nt][1]; c[2] = a[2]; c[3] = a[3]; } else mma32(c, a, bf[nt]);  // GEXP 2: no mma (timing only)
            if (GEXP == 1) { for (int e = 0; e < 4; e++) acc[mt][nt][e] += i2f_small(c[e]); continue; }  // GEXP 1: no scaling (timing only)
            const float4 xv = XS[kk][(wn * (BN / 2) + nt * 8) / 2 + tg];  // tokens nt*8 + 2tg, +1: (xd, xs, xd, xs)
            if constexpr (Q40) {  // signed weights: no min term
              acc[mt][nt][0] = fmaf(__int2float_rn(c[0]), wa.x * xv.x, acc[mt][nt][0]); acc[mt][nt][1] = fmaf(__int2float_rn(c[1]), wa.x * xv.z, acc[mt][nt][1]);
              acc[mt][nt][2] = fmaf(__int2float_rn(c[2]), wb.x * xv.x, acc[mt][nt][2]); acc[mt][nt][3] = fmaf(__int2float_rn(c[3]), wb.x * xv.z, acc[mt][nt][3]);
              continue;
            }
            acc[mt][nt][0] = fmaf(__int2float_rn(c[0]), wa.x * xv.x, fmaf(-wa.y, xv.y, acc[mt][nt][0]));
            acc[mt][nt][1] = fmaf(__int2float_rn(c[1]), wa.x * xv.z, fmaf(-wa.y, xv.w, acc[mt][nt][1]));
            acc[mt][nt][2] = fmaf(__int2float_rn(c[2]), wb.x * xv.x, fmaf(-wb.y, xv.y, acc[mt][nt][2]));
            acc[mt][nt][3] = fmaf(__int2float_rn(c[3]), wb.x * xv.z, fmaf(-wb.y, xv.w, acc[mt][nt][3]));
          }
        }
      }
    }
    __syncthreads();  // buffer b is refilled by the next step's issue
  }
  if (GLU) {
    static_assert(2 * q4stage<BN>() >= GBM * (BN + 8) * 4, "GLU epilogue tile does not fit the pipeline buffers");
    glu_epilogue<BN>(acc, gsm, pc, n0); return;
  }
  const bool add = ADD && blockIdx.z == 0;
  float* O = blockIdx.z ? ptr<float>(pc.a[8]) + (size_t)(blockIdx.z - 1) * T * ldo : ptr<float>(pc.a[6]);
  gemm_out<NT>(acc, O, add, m0 + wm * 32 + g, n0 + wn * (BN / 2) + tg * 2, rows, T, ldo);
}

// ---- prefill GEMM for Q1_0 / Q2_0 (same structure as k_gemm_q6k): per K step of 128 the rows' raw bits (Q1_0: one block,
// 16 B; Q2_0: two blocks, 32 B) arrive by cp.async; A fragments are made in registers (Q1_0: 2 bit - 1, Q2_0: q - 1, as int8)
// from the repacked words (Q1_0: byte i, bit k of word c = position 32c + 4k + i; Q2_0: byte i, pair k of word c = 16c + 4k + i).
// One k32 mma per 32 positions; t += c * x_scale per 32, then acc += d * t once per weight block (128 / 64 positions).
// a0 bits, a1 f16 d per block, a3 x8, a4 xd (per 32), a6 out; same split-K contract as the other GEMMs.
template <int TY> __host__ __device__ constexpr int lbws() { return TY == GGML_Q1_0 ? 16 : TY == GGML_Q4_0 ? 64 : TY == GGML_Q8_0 ? 128 : 32; }  // weight bytes per row per step
template <int TY, int BN> __host__ __device__ constexpr int lbstage() { return GBM * lbws<TY>() + BN * Q4XS + BN * 4 * 4; }
__device__ __forceinline__ uint32_t q1pm(uint32_t w, int k) { return ~(((w >> k) & 0x01010101u) * 0xFEu); }  // bits k of 4 bytes -> +-1
__device__ __forceinline__ uint32_t q2m1(uint32_t w, int k) { return ((((w >> (2 * k)) & 0x03030303u) | 0x80808080u) - 0x01010101u) ^ 0x80808080u; }
template <int TY, bool ADD, int BN, int MINB, bool GLU = false>  // GLU: fused gate (a0 / a1) + up (a2 / a8), as k_gemm_q4k
__global__ void __launch_bounds__(256, MINB) k_gemm_lb(PC pc) {
  constexpr int NT = BN / 16, WS = lbws<TY>(), STG = lbstage<TY, BN>(), BPS = TY == GGML_Q1_0 ? 1 : TY == GGML_Q4_0 || TY == GGML_Q8_0 ? 4 : 2;  // weight blocks per step
  constexpr int UPB = TY == GGML_Q8_0 ? 2 : 1;  // 16-byte units per block
  pdl_trigger(); pdl_wait();
  extern __shared__ __align__(16) uint8_t gsm[];
  __shared__ float DA[2][GBM][BPS];
  __shared__ float XDs[4][BN];  // x scale per 32, [kk][token]
  const uint32_t rows = pc.u0, T = pc.u1, ldo = pc.u2, K = pc.u3, NBR = K / (128 / BPS), tid = threadIdx.x;  // NBR: blocks per row
  const uint32_t m0 = blockIdx.y * GBM, n0 = blockIdx.x * BN;
  const int lane = tid & 31, warp = tid >> 5, wm = warp & 3, wn = warp >> 2, g = lane >> 2, tg = lane & 3;
  auto stage = [&](int b) { return gsm + b * STG; };
  auto srow = [&](uint32_t r) { return GLU ? blockIdx.y * 64 + (r & 63) : m0 + r; };  // source row of tile row r
  float dreg[BPS] = {};
  auto issue = [&](uint32_t st, int b) {
    uint8_t* W = stage(b); uint8_t* X = W + GBM * WS; float* XD = (float*)(X + BN * Q4XS);
    for (uint32_t e = tid; e < GBM * BPS * UPB; e += 256) {  // 128 rows x BPS blocks of 16 B (Q8_0: 32 B)
      const uint32_t r = e / (BPS * UPB), w = e % (BPS * UPB); const size_t blk = ((size_t)min(srow(r), rows - 1) * NBR + st * BPS) * UPB + w;
      cp16(W + r * WS + 16 * w, ptr<const uint4>(GLU && r >= 64 ? pc.a[2] : pc.a[0]) + blk);
    }
    if (tid < GBM) {
      const size_t blk = (size_t)min(srow(tid), rows - 1) * NBR + st * BPS;
#pragma unroll
      for (int w = 0; w < BPS; w++) dreg[w] = h2f(ptr<const uint16_t>(GLU && tid >= 64 ? pc.a[8] : pc.a[1])[blk + w]);
    }
#pragma unroll
    for (int t = 0; t < BN / 32; t++) {
      uint32_t e = tid + 256 * t, c = e / 8, i = e % 8, tk = min(n0 + c, T - 1);
      cp16(X + c * Q4XS + 16 * i, ptr<const uint4>(pc.a[3]) + (size_t)tk * (K / 16) + st * 8 + i);
    }
    for (uint32_t c = tid; c < BN; c += 256) { uint32_t tk = min(n0 + c, T - 1); cp16(XD + c * 4, ptr<const float>(pc.a[4]) + (size_t)tk * (K / 32) + st * 4); }
    asm volatile("cp.async.commit_group;");
  };
  float acc[2][NT][4];
#pragma unroll
  for (int i = 0; i < 2; i++) for (int j = 0; j < NT; j++) for (int k = 0; k < 4; k++) acc[i][j][k] = 0;
  const uint32_t NS = K / GKS, s0 = blockIdx.z * NS / gridDim.z, s1 = (blockIdx.z + 1) * NS / gridDim.z;
  issue(s0, 0);
  for (uint32_t st = s0; st < s1; st++) {
    const int b = (st - s0) & 1;
    if (tid < GBM) for (int w = 0; w < BPS; w++) DA[b][tid][w] = dreg[w];  // d of this step's rows (loaded by issue)
    if (st + 1 < s1) { issue(st + 1, b ^ 1); asm volatile("cp.async.wait_group 1;"); } else asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    uint8_t* W = stage(b); uint8_t* X = W + GBM * WS; float* XD = (float*)(X + BN * Q4XS);
    for (uint32_t i = tid; i < 4 * BN; i += 256) XDs[i / BN][i % BN] = XD[(i % BN) * 4 + i / BN];
    __syncthreads();
    uint32_t a[2][4][4];  // [mt][kk]: A fragments for the 4 chunks of 32 positions
    float da[2][2][BPS];  // [mt][row g / g+8][block]
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
      const int ra = wm * 32 + mt * 16 + g, rb = ra + 8;
      if constexpr (TY == GGML_Q1_0) {
        const uint4 wa = *(const uint4*)(W + ra * WS), wb = *(const uint4*)(W + rb * WS);
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
          a[mt][kk][0] = q1pm(wd(wa, kk), tg); a[mt][kk][1] = q1pm(wd(wb, kk), tg);
          a[mt][kk][2] = q1pm(wd(wa, kk), tg + 4); a[mt][kk][3] = q1pm(wd(wb, kk), tg + 4);
        }
      } else if constexpr (TY == GGML_Q8_0) {  // block bb = chunk bb: int8 as is (positions 4tg.. in the first 16 B, 16 + 4tg.. in the second)
#pragma unroll
        for (int bb = 0; bb < 4; bb++) {
          const uint4 wa0 = *(const uint4*)(W + ra * WS + 32 * bb), wa1 = *(const uint4*)(W + ra * WS + 32 * bb + 16);
          const uint4 wb0 = *(const uint4*)(W + rb * WS + 32 * bb), wb1 = *(const uint4*)(W + rb * WS + 32 * bb + 16);
          a[mt][bb][0] = wd(wa0, tg); a[mt][bb][1] = wd(wb0, tg); a[mt][bb][2] = wd(wa1, tg); a[mt][bb][3] = wd(wb1, tg);
        }
      } else if constexpr (TY == GGML_Q4_0) {  // block bb = chunk bb: positions 4tg.. = low nibbles of word tg, 16 + 4tg.. = its high nibbles
#pragma unroll
        for (int bb = 0; bb < 4; bb++) {
          const uint4 wa = *(const uint4*)(W + ra * WS + 16 * bb), wb = *(const uint4*)(W + rb * WS + 16 * bb);
          a[mt][bb][0] = q4m8(wd(wa, tg), 0); a[mt][bb][1] = q4m8(wd(wb, tg), 0); a[mt][bb][2] = q4m8(wd(wa, tg), 1); a[mt][bb][3] = q4m8(wd(wb, tg), 1);
        }
      } else {
#pragma unroll
        for (int bb = 0; bb < 2; bb++) {
          const uint4 wa = *(const uint4*)(W + ra * WS + 16 * bb), wb = *(const uint4*)(W + rb * WS + 16 * bb);
#pragma unroll
          for (int h = 0; h < 2; h++) {  // chunk kk = 2 bb + h: words 2h (positions 0-15 of the chunk), 2h + 1 (16-31)
            a[mt][2 * bb + h][0] = q2m1(wd(wa, 2 * h), tg); a[mt][2 * bb + h][1] = q2m1(wd(wb, 2 * h), tg);
            a[mt][2 * bb + h][2] = q2m1(wd(wa, 2 * h + 1), tg); a[mt][2 * bb + h][3] = q2m1(wd(wb, 2 * h + 1), tg);
          }
        }
      }
#pragma unroll
      for (int w = 0; w < BPS; w++) { da[mt][0][w] = DA[b][ra][w]; da[mt][1][w] = DA[b][rb][w]; }
    }
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const int mi = lane >> 3, rr = lane & 7, tb = wn * (BN / 2) + nt * 8;
      uint32_t bf[4][2];
#pragma unroll
      for (int kp = 0; kp < 2; kp++) {  // chunks 2kp, 2kp+1: matrices (kk, lo 16), (kk, hi 16), (kk+1, lo), (kk+1, hi)
        uint32_t r4[4]; ldsm4(r4, X + (tb + rr) * Q4XS + 32 * (2 * kp + (mi >> 1)) + 16 * (mi & 1));
        bf[2 * kp][0] = r4[0]; bf[2 * kp][1] = r4[1]; bf[2 * kp + 1][0] = r4[2]; bf[2 * kp + 1][1] = r4[3];
      }
      float2 xs[4];
#pragma unroll
      for (int kk = 0; kk < 4; kk++) xs[kk] = *(const float2*)&XDs[kk][tb + tg * 2];
#pragma unroll
      for (int mt = 0; mt < 2; mt++) {
#pragma unroll
        for (int bl = 0; bl < BPS; bl++) {
          float t[4] = {0, 0, 0, 0};
#pragma unroll
          for (int kq = 0; kq < 4 / BPS; kq++) {
            const int kk = bl * (4 / BPS) + kq;
            int c[4] = {0, 0, 0, 0}; mma32(c, a[mt][kk], bf[kk]);
            t[0] = fmaf(__int2float_rn(c[0]), xs[kk].x, t[0]); t[1] = fmaf(__int2float_rn(c[1]), xs[kk].y, t[1]);
            t[2] = fmaf(__int2float_rn(c[2]), xs[kk].x, t[2]); t[3] = fmaf(__int2float_rn(c[3]), xs[kk].y, t[3]);
          }
          acc[mt][nt][0] = fmaf(da[mt][0][bl], t[0], acc[mt][nt][0]); acc[mt][nt][1] = fmaf(da[mt][0][bl], t[1], acc[mt][nt][1]);
          acc[mt][nt][2] = fmaf(da[mt][1][bl], t[2], acc[mt][nt][2]); acc[mt][nt][3] = fmaf(da[mt][1][bl], t[3], acc[mt][nt][3]);
        }
      }
    }
    __syncthreads();  // buffer b is refilled by the next step's issue
  }
  if constexpr (GLU) { glu_epilogue<BN>(acc, gsm, pc, n0); return; }  // needs [128][BN + 8] floats of dynamic smem
  const bool add = ADD && blockIdx.z == 0;
  float* O = blockIdx.z ? ptr<float>(pc.a[8]) + (size_t)(blockIdx.z - 1) * T * ldo : ptr<float>(pc.a[6]);
  gemm_out<NT>(acc, O, add, m0 + wm * 32 + g, n0 + wn * (BN / 2) + tg * 2, rows, T, ldo);
}

// ---- prefill GEMM v2 for Q6_K (same structure as k_gemm_q4k) ----
// Per K step of 128 (half n of a Q6_K block): shared W = the row's two raw 48-byte units (ql lo | ql hi | qh) [128][96 B]
// (+16 pad), the block's 16 int8 scales [128][16], d per row. A fragments (m16n8k16, 16 positions = one unit lh, group g)
// are built from ldmatrix'd raw words: nibble | 2 high bits, minus 32. The two 16-halves of a 32-position activation block
// share its x scale, so they are combined in integers (c0 * sc0 + c1 * sc1) before one conversion (as llama.cpp does);
// d is applied once per step.
constexpr int Q6S = 112;  // row stride (bytes)
template <int BN> __host__ __device__ constexpr int q6stage() { return GBM * Q6S + GBM * 16 + BN * Q4XS + BN * 4 * 4; }
__device__ __forceinline__ uint32_t q6byte4(uint32_t src, uint32_t hb, int g) {  // 4 weights of group g as int8 (q - 32)
  uint32_t q = ((g < 2 ? src : src >> 4) & 0x0F0F0F0F) | (((hb >> (2 * g)) & 0x03030303) << 4);
  uint32_t m = q ^ 0x20202020, sg = m & 0x20202020; return m | (sg << 1) | (sg << 2);
}
__device__ __forceinline__ void ldsm2(uint32_t* r, const void* smem) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"((uint32_t)__cvta_generic_to_shared(smem)));
}
template <bool ADD, int BN, int MINB>
__global__ void __launch_bounds__(256, MINB) k_gemm_q6k(PC pc) {
  constexpr int NT = BN / 16, STG = q6stage<BN>();
  pdl_trigger(); pdl_wait();
  extern __shared__ __align__(16) uint8_t gsm[];
  __shared__ float DA[2][GBM];
  __shared__ float XDs[4][BN];  // x scale per 32, [kk][token]
  const uint32_t rows = pc.u0, T = pc.u1, ldo = pc.u2, K = pc.u3, NB = K / 256, tid = threadIdx.x;
  const uint32_t m0 = blockIdx.y * GBM, n0 = blockIdx.x * BN;
  const int lane = tid & 31, warp = tid >> 5, wm = warp & 3, wn = warp >> 2, g = lane >> 2, tg = lane & 3;
  auto stage = [&](int b) { return gsm + b * STG; };
  float dreg = 0;
  auto issue = [&](uint32_t st, int b) {
    uint8_t* W = stage(b); uint8_t* S = W + GBM * Q6S; uint8_t* X = S + GBM * 16; float* XD = (float*)(X + BN * Q4XS);
    for (uint32_t e = tid; e < GBM * 6; e += 256) {  // 128 rows x 6 pieces (2 units x 3) of 16 B
      uint32_t r = e / 6, w = e % 6; size_t blk = (size_t)min(m0 + r, rows - 1) * NB + st / 2;
      cp16(W + r * Q6S + 16 * w, ptr<const uint4>(pc.a[0]) + (blk * 4 + 2 * (st % 2)) * 3 + w);
    }
    if (tid < GBM) {
      size_t blk = (size_t)min(m0 + tid, rows - 1) * NB + st / 2;
      cp16(S + tid * 16, ptr<const uint4>(pc.a[1]) + blk); dreg = h2f(ptr<const uint16_t>(pc.a[2])[blk]);
    }
#pragma unroll
    for (int t = 0; t < BN / 32; t++) {
      uint32_t e = tid + 256 * t, c = e / 8, i = e % 8, tk = min(n0 + c, T - 1);
      cp16(X + c * Q4XS + 16 * i, ptr<const uint4>(pc.a[3]) + (size_t)tk * (K / 16) + st * 8 + i);
    }
    for (uint32_t c = tid; c < BN; c += 256) { uint32_t tk = min(n0 + c, T - 1); cp16(XD + c * 4, ptr<const float>(pc.a[4]) + (size_t)tk * (K / 32) + st * 4); }
    asm volatile("cp.async.commit_group;");
  };
  float acc[2][NT][4];
#pragma unroll
  for (int i = 0; i < 2; i++) for (int j = 0; j < NT; j++) for (int k = 0; k < 4; k++) acc[i][j][k] = 0;
  // split K (gridDim.z > 1): z covers steps s0 .. s1-1; z = 0 writes / adds to a6, z > 0 its own partial at a8 (summed by
  // k_quant_rows), so the result is deterministic
  const uint32_t NS = K / GKS, s0 = blockIdx.z * NS / gridDim.z, s1 = (blockIdx.z + 1) * NS / gridDim.z;
  issue(s0, 0);
  for (uint32_t st = s0; st < s1; st++) {
    const int b = (st - s0) & 1;
    if (tid < GBM) DA[b][tid] = dreg;  // d of this step's rows (loaded by issue)
    if (st + 1 < s1) { issue(st + 1, b ^ 1); asm volatile("cp.async.wait_group 1;"); } else asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    uint8_t* W = stage(b); uint8_t* S = W + GBM * Q6S; uint8_t* X = S + GBM * 16; float* XD = (float*)(X + BN * Q4XS);
    for (uint32_t i = tid; i < 4 * BN; i += 256) XDs[i / BN][i % BN] = XD[(i % BN) * 4 + i / BN];
    __syncthreads();
    const uint32_t n = st % 2;
    // A fragments of both m-tiles for all 4 groups x 2 halves stay in registers; n-tiles are the outer loop
    uint32_t a[2][4][2][2];  // [mt][gg][lh][row g / g+8]
    uint2 scr[2][2];         // [mt][row g / g+8]: this half's 8 scales
    float da[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
      const int mi = lane >> 3, rr = lane & 7, r0 = wm * 32 + mt * 16;
#pragma unroll
      for (int lh = 0; lh < 2; lh++) {
        uint32_t ra[4], rc[2];
        ldsm4(ra, W + (r0 + (mi & 1) * 8 + rr) * Q6S + lh * 48 + (mi >> 1) * 16);
        ldsm2(rc, W + (r0 + (mi & 1) * 8 + rr) * Q6S + lh * 48 + 32);
#pragma unroll
        for (int gg = 0; gg < 4; gg++) {
          const int src = (gg & 1) ? 2 : 0;  // odd groups: second 16 bytes of ql (matrices 2, 3)
          a[mt][gg][lh][0] = q6byte4(ra[src], rc[0], gg); a[mt][gg][lh][1] = q6byte4(ra[src + 1], rc[1], gg);
        }
      }
      scr[mt][0] = *(const uint2*)(S + (r0 + g) * 16 + 8 * n); scr[mt][1] = *(const uint2*)(S + (r0 + g + 8) * 16 + 8 * n);
      da[mt][0] = DA[b][r0 + g]; da[mt][1] = DA[b][r0 + g + 8];
    }
    auto sc = [&](uint2 v, int j) { return (int)(int8_t)((j < 4 ? v.x : v.y) >> (8 * (j & 3))); };
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      uint32_t bf[2][4];  // [lh][gg]
      const int mi = lane >> 3, rr = lane & 7, tb = wn * (BN / 2) + nt * 8;
#pragma unroll
      for (int lh = 0; lh < 2; lh++) ldsm4(bf[lh], X + (tb + rr) * Q4XS + 32 * mi + 16 * lh);
      float2 xs[4];
#pragma unroll
      for (int gg = 0; gg < 4; gg++) xs[gg] = *(const float2*)&XDs[gg][tb + tg * 2];
#pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        float t[4] = {0, 0, 0, 0};
#pragma unroll
        for (int gg = 0; gg < 4; gg++) {
          int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
          mma16(c0, a[mt][gg][0], bf[0][gg]); mma16(c1, a[mt][gg][1], bf[1][gg]);
          const int s00 = sc(scr[mt][0], 2 * gg), s01 = sc(scr[mt][0], 2 * gg + 1), s10 = sc(scr[mt][1], 2 * gg), s11 = sc(scr[mt][1], 2 * gg + 1);
          t[0] += __int2float_rn(c0[0] * s00 + c1[0] * s01) * xs[gg].x;
          t[1] += __int2float_rn(c0[1] * s00 + c1[1] * s01) * xs[gg].y;
          t[2] += __int2float_rn(c0[2] * s10 + c1[2] * s11) * xs[gg].x;
          t[3] += __int2float_rn(c0[3] * s10 + c1[3] * s11) * xs[gg].y;
        }
        acc[mt][nt][0] += da[mt][0] * t[0]; acc[mt][nt][1] += da[mt][0] * t[1];
        acc[mt][nt][2] += da[mt][1] * t[2]; acc[mt][nt][3] += da[mt][1] * t[3];
      }
    }
    __syncthreads();
  }
  const bool add = ADD && blockIdx.z == 0;
  float* O = blockIdx.z ? ptr<float>(pc.a[8]) + (size_t)(blockIdx.z - 1) * T * ldo : ptr<float>(pc.a[6]);
  gemm_out<NT>(acc, O, add, m0 + wm * 32 + g, n0 + wn * (BN / 2) + tg * 2, rows, T, ldo);
}

// ---- prefill GEMM for Q3_K (k_gemm_q6k with another loader): per K step of 128 (half n of a block) the rows' two units
// (hmask 16 B + qs of half n 16 B, unit u = positions 16u..16u+15 of each group of 32) and the 16 B header (d, packed
// 6-bit scales); A fragments: q3 = 2 qs bits | hmask bit (4n + j) << 2, minus 4, as int8; per-16 scales sc - 32 combined in
// integers as in k_gemm_q6k, d once per step. GLU: fused gate + up as in k_gemm_q4k.
constexpr int Q3S = 80;  // row stride (bytes): 64 + 16 pad, conflict-free ldmatrix rows
template <int BN> __host__ __device__ constexpr int q3stage() { return GBM * Q3S + GBM * 16 + BN * Q4XS + BN * 4 * 4; }
__device__ __forceinline__ uint32_t q3byte4(uint32_t qs, uint32_t hm, int j, int n) {
  const uint32_t q = ((qs >> (2 * j)) & 0x03030303) | (((hm >> (4 * n + j)) & 0x01010101) << 2), m = q ^ 0x04040404;
  return m | (((m & 0x04040404) >> 2) * 0xF8);  // q - 4 as int8 (q ^ 4, then sign-extend bit 2)
}
template <bool ADD, int BN, int MINB, bool GLU = false>
__global__ void __launch_bounds__(256, MINB) k_gemm_q3k(PC pc) {
  constexpr int NT = BN / 16, STG = q3stage<BN>();
  pdl_trigger(); pdl_wait();
  extern __shared__ __align__(16) uint8_t gsm[];
  __shared__ float XDs[4][BN];  // x scale per 32, [kk][token]
  __shared__ uint2 SC[GBM]; __shared__ float DS[GBM];  // this step's 8 scales (slot 2 j + unit, int8) and d per row
  const uint32_t rows = pc.u0, T = pc.u1, ldo = pc.u2, K = pc.u3, NB = K / 256, tid = threadIdx.x;
  const uint32_t m0 = blockIdx.y * GBM, n0 = blockIdx.x * BN;
  const int lane = tid & 31, warp = tid >> 5, wm = warp & 3, wn = warp >> 2, g = lane >> 2, tg = lane & 3;
  auto stage = [&](int b) { return gsm + b * STG; };
  auto srow = [&](uint32_t r) { return GLU ? blockIdx.y * 64 + (r & 63) : m0 + r; };  // source row of tile row r
  auto issue = [&](uint32_t st, int b) {
    uint8_t* W = stage(b); uint8_t* S = W + GBM * Q3S; uint8_t* X = S + GBM * 16; float* XD = (float*)(X + BN * Q4XS);
    for (uint32_t e = tid; e < GBM * 4; e += 256) {  // 128 rows x 4 pieces: unit u = w / 2: hmask (w even), qs of half st % 2
      uint32_t r = e / 4, w = e % 4; size_t blk = (size_t)min(srow(r), rows - 1) * NB + st / 2;
      cp16(W + r * Q3S + 16 * w, ptr<const uint4>(GLU && r >= 64 ? pc.a[2] : pc.a[0]) + (blk * 2 + w / 2) * 3 + (w & 1 ? 1 + st % 2 : 0));
    }
    if (tid < GBM) cp16(S + tid * 16, ptr<const uint4>(GLU && tid >= 64 ? pc.a[8] : pc.a[1]) + (size_t)min(srow(tid), rows - 1) * NB + st / 2);  // header
#pragma unroll
    for (int t = 0; t < BN / 32; t++) {
      uint32_t e = tid + 256 * t, c = e / 8, i = e % 8, tk = min(n0 + c, T - 1);
      cp16(X + c * Q4XS + 16 * i, ptr<const uint4>(pc.a[3]) + (size_t)tk * (K / 16) + st * 8 + i);
    }
    for (uint32_t c = tid; c < BN; c += 256) { uint32_t tk = min(n0 + c, T - 1); cp16(XD + c * 4, ptr<const float>(pc.a[4]) + (size_t)tk * (K / 32) + st * 4); }
    asm volatile("cp.async.commit_group;");
  };
  float acc[2][NT][4];
#pragma unroll
  for (int i = 0; i < 2; i++) for (int j = 0; j < NT; j++) for (int k = 0; k < 4; k++) acc[i][j][k] = 0;
  // split K (gridDim.z > 1): z covers steps s0 .. s1-1; z = 0 writes / adds to a6, z > 0 its own partial at a8 (summed by
  // k_quant_rows), so the result is deterministic
  const uint32_t NS = K / GKS, s0 = blockIdx.z * NS / gridDim.z, s1 = (blockIdx.z + 1) * NS / gridDim.z;
  issue(s0, 0);
  for (uint32_t st = s0; st < s1; st++) {
    const int b = (st - s0) & 1;
    if (st + 1 < s1) { issue(st + 1, b ^ 1); asm volatile("cp.async.wait_group 1;"); } else asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    uint8_t* W = stage(b); uint8_t* S = W + GBM * Q3S; uint8_t* X = S + GBM * 16; float* XD = (float*)(X + BN * Q4XS);
    for (uint32_t i = tid; i < 4 * BN; i += 256) XDs[i / BN][i % BN] = XD[(i % BN) * 4 + i / BN];
    if (tid < GBM) {  // decode the row's 8 scales of half st % 2 once
      const uint4 hd = *(const uint4*)(S + tid * 16); uint32_t lo = 0, hi = 0;
#pragma unroll
      for (int k = 0; k < 8; k++) { const uint32_t v = (uint32_t)(q3scale(hd, 8 * (st % 2) + k) & 0xFF) << (8 * (k & 3)); if (k < 4) lo |= v; else hi |= v; }
      SC[tid] = make_uint2(lo, hi); DS[tid] = h2f(hd.x & 0xFFFF);
    }
    __syncthreads();
    const uint32_t n = st % 2;
    // A fragments of both m-tiles for all 4 groups x 2 halves stay in registers; n-tiles are the outer loop
    uint32_t a[2][4][2][2];  // [mt][gg][lh][row g / g+8]
    uint2 scr[2][2];         // [mt][row g / g+8]: this half's 8 scales
    float da[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
      const int mi = lane >> 3, rr = lane & 7, r0 = wm * 32 + mt * 16;
#pragma unroll
      for (int lh = 0; lh < 2; lh++) {  // unit lh: matrices (rows 0-7 | 8-15) x (hmask | qs)
        uint32_t ra[4];
        ldsm4(ra, W + (r0 + (mi & 1) * 8 + rr) * Q3S + lh * 32 + (mi >> 1) * 16);
#pragma unroll
        for (int gg = 0; gg < 4; gg++) { a[mt][gg][lh][0] = q3byte4(ra[2], ra[0], gg, n); a[mt][gg][lh][1] = q3byte4(ra[3], ra[1], gg, n); }
      }
      scr[mt][0] = SC[r0 + g]; scr[mt][1] = SC[r0 + g + 8]; da[mt][0] = DS[r0 + g]; da[mt][1] = DS[r0 + g + 8];
    }
    auto sc = [&](uint2 v, int j) { return (int)(int8_t)((j < 4 ? v.x : v.y) >> (8 * (j & 3))); };
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      uint32_t bf[2][4];  // [lh][gg]
      const int mi = lane >> 3, rr = lane & 7, tb = wn * (BN / 2) + nt * 8;
#pragma unroll
      for (int lh = 0; lh < 2; lh++) ldsm4(bf[lh], X + (tb + rr) * Q4XS + 32 * mi + 16 * lh);
      float2 xs[4];
#pragma unroll
      for (int gg = 0; gg < 4; gg++) xs[gg] = *(const float2*)&XDs[gg][tb + tg * 2];
#pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        float t[4] = {0, 0, 0, 0};
#pragma unroll
        for (int gg = 0; gg < 4; gg++) {
          int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
          mma16(c0, a[mt][gg][0], bf[0][gg]); mma16(c1, a[mt][gg][1], bf[1][gg]);
          const int s00 = sc(scr[mt][0], 2 * gg), s01 = sc(scr[mt][0], 2 * gg + 1), s10 = sc(scr[mt][1], 2 * gg), s11 = sc(scr[mt][1], 2 * gg + 1);
          t[0] += __int2float_rn(c0[0] * s00 + c1[0] * s01) * xs[gg].x;
          t[1] += __int2float_rn(c0[1] * s00 + c1[1] * s01) * xs[gg].y;
          t[2] += __int2float_rn(c0[2] * s10 + c1[2] * s11) * xs[gg].x;
          t[3] += __int2float_rn(c0[3] * s10 + c1[3] * s11) * xs[gg].y;
        }
        acc[mt][nt][0] += da[mt][0] * t[0]; acc[mt][nt][1] += da[mt][0] * t[1];
        acc[mt][nt][2] += da[mt][1] * t[2]; acc[mt][nt][3] += da[mt][1] * t[3];
      }
    }
    __syncthreads();
  }
  if constexpr (GLU) { glu_epilogue<BN>(acc, gsm, pc, n0); return; }  // needs [128][BN + 8] floats of dynamic smem
  const bool add = ADD && blockIdx.z == 0;
  float* O = blockIdx.z ? ptr<float>(pc.a[8]) + (size_t)(blockIdx.z - 1) * T * ldo : ptr<float>(pc.a[6]);
  gemm_out<NT>(acc, O, add, m0 + wm * 32 + g, n0 + wn * (BN / 2) + tg * 2, rows, T, ldo);
}
