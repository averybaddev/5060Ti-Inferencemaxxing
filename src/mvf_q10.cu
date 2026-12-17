#define MV_TY GGML_Q1_0
#define MVB_FN mvbf_q10
#define MVB_ONLY  // the batched matvec of sampled passes, built with FMA contraction (mv_q10.cu: the exact forms)
#include "mv_inst.cuh"
