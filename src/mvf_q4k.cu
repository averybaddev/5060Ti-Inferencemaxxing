#define MV_TY GGML_Q4_K
#define MVB_FN mvbf_q4k
#define MVB_ONLY  // the batched matvec of sampled passes, built with FMA contraction (mv_q4k.cu: the exact forms)
#include "mv_inst.cuh"
