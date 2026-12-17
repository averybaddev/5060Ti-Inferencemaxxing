#define MV_TY GGML_Q8_0
#define MVB_FN mvbf_q80
#define MVB_ONLY  // the batched matvec of sampled passes, built with FMA contraction (mv_q80.cu: the exact forms)
#include "mv_inst.cuh"
