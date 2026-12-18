// Instantiates k_mv / k_mvb of one weight type (MV_TY) for every supported K and mode.
#include <cstdio>
#include <cstdlib>
#include <string>
#include "kernels.cuh"
#include "kern_table.cuh"
#ifdef MVB_ONLY
#define MVB_XM false
#else
#define MVB_XM true
#endif
#define KLIST X(256) X(1024) X(1536) X(2048) X(2560) X(3072) X(3584) X(4096) X(5120) X(6144) X(8192) X(9216) X(9728) X(10240) X(12288) X(17408)
#ifndef MVB_ONLY
template <int MODE, bool MC = false> static Kern mv_one(uint32_t K, uint32_t W) {
  Kern k{}; k.block = dim3(32 * W); k.wpb = W;
  if (W != 8) { fprintf(stderr, "only 8-warp matvecs are built\n"); exit(1); }
  switch (K) {
#define X(KK) case KK: k.f = (const void*)k_mv<MV_TY, MODE, KK, 8, MC>; break;
    KLIST
#undef X
    default: fprintf(stderr, "no matvec kernel for K = %u (add it to KLIST)\n", K); exit(1);
  }
  k.rpw = mv_rows(MV_TY, K, MODE >= 2 ? 2 : 1);
  return k;
}
#endif
template <int MODE> static Kern mvb_one(uint32_t K) {
  Kern k{}; k.block = dim3(256); k.wpb = 8; k.rpw = 1;
  if (MV_TY == GGML_Q1_0) { if (getenv("OURS_MVB1")) k.rpw = MVB1_R; else { k.block = dim3(32 * MVT_W); k.wpb = MVT_W; k.rpw = 16; } }
  switch (K) {
#define X(KK) case KK: k.f = MV_TY == GGML_Q1_0 ? (getenv("OURS_MVB1") ? (const void*)k_mvb_q1<MODE, KK> : (const void*)k_mvb_q1t<MODE, KK>) : (const void*)k_mvb<MV_TY, MODE, KK, 8, MVB_XM>; break;
    KLIST
#undef X
    default: fprintf(stderr, "no batched matvec kernel for K = %u (add it to KLIST)\n", K); exit(1);
  }
  return k;
}
// mode 3 (gelu dual, Gemma): Q4_0 only
#ifndef MVB_ONLY
Kern MV_FN(int mode, uint32_t K, uint32_t W, bool mc) {  // mc: the multi-column form (exact passes)
  if constexpr (MV_TY != GGML_Q1_0) { if (mc) { fprintf(stderr, "multi-column matvec: Q1_0 only\n"); exit(1); } }
  else if (mc) {
    if (mode == 3) { fprintf(stderr, "gelu dual matvec: Q4_0 only\n"); exit(1); }
    if (!getenv("OURS_MVX0")) {  // tensor-core exact form (k_mvx_q1); OURS_MVX0=1: k_mv once per column
      Kern k{}; k.block = dim3(128); k.wpb = 1; k.rpw = 16 * mvx_rt(mode, K);  // a block = 16 / 32 rows (4 warps split the lanes)
      switch (K) {
#define X(KK) case KK: k.f = mode == 0 ? (const void*)k_mvx_q1<0, KK> : mode == 1 ? (const void*)k_mvx_q1<1, KK> : (const void*)k_mvx_q1<2, KK>; break;
        KLIST
#undef X
        default: fprintf(stderr, "no exact Q1_0 matvec for K = %u\n", K); exit(1);
      }
      return k;
    }
    return mode == 0 ? mv_one<0, true>(K, W) : mode == 1 ? mv_one<1, true>(K, W) : mv_one<2, true>(K, W);
  }
  if (mode == 3) { if constexpr (MV_TY == GGML_Q4_0) return mv_one<3>(K, W); else { fprintf(stderr, "gelu dual matvec: Q4_0 only\n"); exit(1); } }
  return mode == 0 ? mv_one<0>(K, W) : mode == 1 ? mv_one<1>(K, W) : mv_one<2>(K, W);
}
#endif
Kern MVB_FN(int mode, uint32_t K) {
  if (mode == 3) { if constexpr (MV_TY == GGML_Q4_0) return mvb_one<3>(K); else { fprintf(stderr, "gelu dual matvec: Q4_0 only\n"); exit(1); } }
  return mode == 0 ? mvb_one<0>(K) : mode == 1 ? mvb_one<1>(K) : mvb_one<2>(K);
}
