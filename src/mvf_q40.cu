#define MV_TY GGML_Q4_0
#define MVB_FN mvbf_q40
#define MVB_ONLY  // the batched matvec of sampled passes, built with FMA contraction (mv_q40.cu: the exact forms)
#include "mv_inst.cuh"
