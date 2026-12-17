#include <cstdio>
#include <cstdlib>
#include "kern_table.cuh"
#include "kernels.cuh"
Kern mv_q4k(int, uint32_t, uint32_t); Kern mv_q6k(int, uint32_t, uint32_t); Kern mv_q3k(int, uint32_t, uint32_t); Kern mv_q10(int, uint32_t, uint32_t); Kern mv_q20(int, uint32_t, uint32_t); Kern mv_q40(int, uint32_t, uint32_t); Kern mv_q80(int, uint32_t, uint32_t);
Kern mvb_q4k(int, uint32_t); Kern mvb_q6k(int, uint32_t); Kern mvb_q3k(int, uint32_t); Kern mvb_q10(int, uint32_t); Kern mvb_q20(int, uint32_t); Kern mvb_q40(int, uint32_t); Kern mvb_q80(int, uint32_t);
Kern mv_table(uint32_t t, int mode, uint32_t K, uint32_t W) {
  switch (t) {
    case GGML_Q4_K: return mv_q4k(mode, K, W); case GGML_Q6_K: return mv_q6k(mode, K, W); case GGML_Q3_K: return mv_q3k(mode, K, W);
    case GGML_Q1_0: return mv_q10(mode, K, W); case GGML_Q2_0: return mv_q20(mode, K, W); case GGML_Q4_0: return mv_q40(mode, K, W); case GGML_Q8_0: return mv_q80(mode, K, W);
  }
  fprintf(stderr, "unsupported matrix type %u\n", t); exit(1);
}
Kern mvb_table(uint32_t t, int mode, uint32_t K) {
  switch (t) {
    case GGML_Q4_K: return mvb_q4k(mode, K); case GGML_Q6_K: return mvb_q6k(mode, K); case GGML_Q3_K: return mvb_q3k(mode, K);
    case GGML_Q1_0: return mvb_q10(mode, K); case GGML_Q2_0: return mvb_q20(mode, K); case GGML_Q4_0: return mvb_q40(mode, K); case GGML_Q8_0: return mvb_q80(mode, K);
  }
  fprintf(stderr, "unsupported matrix type %u\n", t); exit(1);
}
