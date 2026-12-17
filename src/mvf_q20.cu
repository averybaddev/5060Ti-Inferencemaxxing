#define MV_TY GGML_Q2_0
#define MVB_FN mvbf_q20
#define MVB_ONLY  // the batched matvec of sampled passes, built with FMA contraction (mv_q20.cu: the exact forms)
#include "mv_inst.cuh"
