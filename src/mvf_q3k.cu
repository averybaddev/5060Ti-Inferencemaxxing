#define MV_TY GGML_Q3_K
#define MVB_FN mvbf_q3k
#define MVB_ONLY  // the batched matvec of sampled passes, built with FMA contraction (mv_q3k.cu: the exact forms)
#include "mv_inst.cuh"
