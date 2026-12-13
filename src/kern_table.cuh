// Matvec kernel tables, one source file per weight type (mv_<type>.cu) so they compile in parallel.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
struct Kern { const void* f; dim3 block; size_t smem = 0; uint32_t rpw = 1, wpb = 1; };  // matvec: rows per warp, warps per block
Kern mv_table(uint32_t type, int mode, uint32_t K, uint32_t W);  // single-token matvec (decode)
Kern mvb_table(uint32_t type, int mode, uint32_t K);             // batched matvec (verify)
