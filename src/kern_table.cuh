// Matvec kernel tables, one source file per weight type (mv_<type>.cu) so they compile in parallel.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
struct Kern { const void* f; dim3 block; size_t smem = 0; uint32_t rpw = 1, wpb = 1; };  // matvec: rows per warp, warps per block
Kern mv_table(uint32_t type, int mode, uint32_t K, uint32_t W, bool mc = false);  // single-token matvec (decode); mc: multi-column form
Kern mvb_table(uint32_t type, int mode, uint32_t K, bool exact);  // batched matvec (verify / multi); exact: built without
                                                                  // FMA contraction (rounds as the decode matvec; Q1_0: not used)
