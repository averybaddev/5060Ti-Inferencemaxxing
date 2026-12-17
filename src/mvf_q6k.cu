#define MV_TY GGML_Q6_K
#define MVB_FN mvbf_q6k
#define MVB_ONLY  // the batched matvec of sampled passes, built with FMA contraction (mv_q6k.cu: the exact forms)
#include "mv_inst.cuh"
