// Our engine for the RTX 5060 Ti: llama-family decoders from Q4_K / Q6_K GGUFs, weights repacked losslessly, CUDA graphs +
// programmatic dependent launch. Forked from 6400LLMaxxing (Vulkan, RX 6400): same model logic, CUDA kernels.
//   ours check <model.gguf> <ref_logits.bin>   compare logits with llama.cpp position by position
//   ours bench <model.gguf> <n_prompt> <n_gen>  greedy decode speed
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>
#include "kernels.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s failed: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
static void die(const char* m) { fprintf(stderr, "%s\n", m); exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---- Minimal GGUF reader ----
struct Tensor { uint32_t type; std::vector<uint64_t> ne; uint64_t off; };
struct Gguf {
  uint8_t* map = nullptr; size_t size = 0, data = 0; std::map<std::string, Tensor> t;
  std::map<std::string, double> num; std::map<std::string, std::string> strs;
  size_t p = 0;
  template <class T> T rd() { T v; memcpy(&v, map + p, sizeof v); p += sizeof v; return v; }
  std::string str() { uint64_t n = rd<uint64_t>(); std::string s((char*)map + p, n); p += n; return s; }
  void skip(uint32_t type) {
    static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type == 8) { str(); return; }
    if (type == 9) { uint32_t et = rd<uint32_t>(); uint64_t n = rd<uint64_t>(); for (uint64_t i = 0; i < n; i++) skip(et); return; }
    if (type > 12) die("bad GGUF metadata type"); p += sz[type];
  }
  void open(const char* path) {
    int fd = ::open(path, O_RDONLY); if (fd < 0) die("cannot open model");
    struct stat st; fstat(fd, &st); size = st.st_size;
    map = (uint8_t*)mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd);
    if (rd<uint32_t>() != 0x46554747) die("not a GGUF file");
    rd<uint32_t>(); uint64_t nt = rd<uint64_t>(), nkv = rd<uint64_t>(); uint32_t align = 32;
    for (uint64_t i = 0; i < nkv; i++) {
      std::string k = str(); uint32_t ty = rd<uint32_t>();
      size_t at = p;
      switch (ty) {
        case 0: num[k] = rd<uint8_t>(); break; case 1: num[k] = rd<int8_t>(); break; case 2: num[k] = rd<uint16_t>(); break;
        case 3: num[k] = rd<int16_t>(); break; case 4: num[k] = rd<uint32_t>(); break; case 5: num[k] = rd<int32_t>(); break;
        case 6: num[k] = rd<float>(); break; case 7: num[k] = rd<uint8_t>(); break; case 8: strs[k] = str(); break;
        case 10: num[k] = (double)rd<uint64_t>(); break; case 11: num[k] = (double)rd<int64_t>(); break; case 12: num[k] = rd<double>(); break;
        default: p = at; skip(ty);
      }
      if (k == "general.alignment") align = num[k];
    }
    for (uint64_t i = 0; i < nt; i++) {
      std::string n = str(); Tensor x; uint32_t nd = rd<uint32_t>();
      for (uint32_t d = 0; d < nd; d++) x.ne.push_back(rd<uint64_t>());
      x.type = rd<uint32_t>(); x.off = rd<uint64_t>(); t[n] = x;
    }
    data = (p + align - 1) / align * align;
  }
  const Tensor& get(const std::string& n) { auto it = t.find(n); if (it == t.end()) die(("missing tensor " + n).c_str()); return it->second; }
  const uint8_t* ptr(const Tensor& x) { return map + data + x.off; }
  bool has(const std::string& n) const { return t.count(n) > 0; }
  double getn(const std::string& k, double def = NAN) { auto it = num.find(k); if (it != num.end()) return it->second; if (std::isnan(def)) die(("missing key " + k).c_str()); return def; }
};

// ---- Kernel table: name -> function, block size, dynamic shared memory, max useful blocks ----
struct Kern { const void* f; dim3 block; size_t smem = 0; uint32_t rpw = 1, wpb = 1; };  // matvec: rows per warp, warps per block
static int nsm = 0;

template <int TY, int MODE> static Kern mv_kern(uint32_t K, uint32_t W) {
  Kern k{}; k.block = dim3(32 * W); k.wpb = W;
  switch (K * 32 + W) {
#define KCASE(KK) case KK * 32 + 4: k.f = (const void*)k_mv<TY, MODE, KK, 4>; break; case KK * 32 + 8: k.f = (const void*)k_mv<TY, MODE, KK, 8>; break; \
                  case KK * 32 + 16: k.f = (const void*)k_mv<TY, MODE, KK, 16>; break;
    KCASE(1024) KCASE(2048) KCASE(2560) KCASE(3072) KCASE(4096) KCASE(8192) KCASE(9216) KCASE(9728) KCASE(12288)
#undef KCASE
    default: die(("no matvec kernel for K = " + std::to_string(K) + ", " + std::to_string(W) + " warps (add it to KCASE)").c_str());
  }
  k.rpw = mv_rows(TY, K, MODE == 2 ? 2 : 1);
  return k;
}

// ---- Model on the GPU ----
struct Mat { uint32_t type, rows, K; uint64_t a0, a1, a2; };
struct Layer { Mat q, k, v, o, gate, up, down; uint64_t attn_norm, ffn_norm, q_norm, k_norm; uint32_t li = 0; };

struct Engine {
  uint32_t D, F, NL, NH, NKV, HD, NV, NROT;
  Gguf g; uint32_t maxctx; std::string name;
  std::vector<Layer> L; Mat embd, head; uint64_t out_norm, rope_a;
  float eps = 1e-6f, rope_mscale = 1.0f; bool neox = false, qknorm = false; std::vector<float> rope_freq; int bos = -1, eos = -1;
  uint8_t* dw = nullptr; std::vector<uint8_t> hw;  // weights on the GPU, host staging while building
  uint8_t *kv = nullptr, *act = nullptr; uint32_t* dstate = nullptr; uint32_t* state = nullptr; float* logits_h = nullptr;
  uint64_t x8, xd, xs, x, q, k, v, att, ffn, opart, mlpart, logits_a, state_a, hstate_a;
  std::map<std::string, Kern> P;
  cudaStream_t stream; cudaGraphExec_t gexec = nullptr;
  size_t used = 0;
  bool kv8 = getenv("OURS_KV8") && atoi(getenv("OURS_KV8"));  // int8 KV cache with an f16 scale per 32 dims
  uint64_t kvbytes() const { return (uint64_t)NKV * maxctx * (kv8 ? HD + HD / 16 : HD * 2); }
  uint64_t place(size_t n) { size_t o = used; used = (used + n + 255) / 256 * 256; return (uint64_t)dw + o; }
  uint8_t* hostp(uint64_t a) { return hw.data() + (a - (uint64_t)dw); }
  bool writing() const { return !hw.empty(); }

  uint64_t f32(const std::string& n, uint32_t len) {
    const Tensor& t = g.get(n); if (t.type != GGML_F32 || t.ne[0] != len) die(("bad f32 tensor " + n).c_str());
    uint64_t a = place(len * 4); if (writing()) memcpy(hostp(a), g.ptr(t), len * 4); return a;
  }
  uint64_t floats(const std::vector<float>& v) { uint64_t a = place(v.size() * 4); if (writing()) memcpy(hostp(a), v.data(), v.size() * 4); return a; }
  Mat mat(const std::string& n, uint32_t K, uint32_t rows) {
    const Tensor& t = g.get(n);
    if (t.ne[0] != K || t.ne[1] != rows) die(("bad shape " + n).c_str());
    Mat m{t.type, rows, K, 0, 0, 0}; size_t nb = (size_t)rows * (K / 256); const uint8_t* src = g.ptr(t);
    if (t.type == GGML_Q4_K) {  // block: d, dmin, scales[12] (16 B header) + qs[128]
      m.a0 = place(nb * 128); m.a1 = place(nb * 16);
      if (writing()) for (size_t b = 0; b < nb; b++) { memcpy(hostp(m.a1) + b * 16, src + b * 144, 16); memcpy(hostp(m.a0) + b * 128, src + b * 144 + 16, 128); }
    } else if (t.type == GGML_Q6_K) {  // block: ql[128], qh[64], scales[16], d
      m.a0 = place(nb * 192); m.a1 = place(nb * 16); m.a2 = place(nb * 2);
      if (writing()) for (size_t b = 0; b < nb; b++) {
        const uint8_t* s = src + b * 210; uint8_t* q = hostp(m.a0) + b * 192;
        for (int u = 0; u < 4; u++) {  // unit u = 16 positions l0..l0+15 of half n: ql lo, ql hi, qh
          int n = u >> 1, l0 = 16 * (u & 1);
          memcpy(q + u * 48, s + 64 * n + l0, 16); memcpy(q + u * 48 + 16, s + 64 * n + 32 + l0, 16); memcpy(q + u * 48 + 32, s + 128 + 32 * n + l0, 16);
        }
        memcpy(hostp(m.a1) + b * 16, s + 192, 16); memcpy(hostp(m.a2) + b * 2, s + 208, 2);
      }
    } else die(("unsupported type for " + n).c_str());
    return m;
  }
  void build() {
    used = 0; L.resize(NL);
    embd = mat("token_embd.weight", D, NV); out_norm = f32("output_norm.weight", D);
    head = g.has("output.weight") ? mat("output.weight", D, NV) : embd;
    rope_a = floats(rope_freq);
    for (uint32_t l = 0; l < NL; l++) {
      std::string b = "blk." + std::to_string(l) + "."; Layer& y = L[l]; y.li = l;
      y.q = mat(b + "attn_q.weight", D, NH * HD); y.k = mat(b + "attn_k.weight", D, NKV * HD); y.v = mat(b + "attn_v.weight", D, NKV * HD);
      y.o = mat(b + "attn_output.weight", NH * HD, D);
      if (qknorm) { y.q_norm = f32(b + "attn_q_norm.weight", HD); y.k_norm = f32(b + "attn_k_norm.weight", HD); }
      y.gate = mat(b + "ffn_gate.weight", D, F); y.up = mat(b + "ffn_up.weight", D, F); y.down = mat(b + "ffn_down.weight", F, D);
      y.attn_norm = f32(b + "attn_norm.weight", D); y.ffn_norm = f32(b + "ffn_norm.weight", D);
    }
  }

  void hparams() {
    std::string arch = g.strs["general.architecture"];
    if (arch != "qwen3" && arch != "llama" && arch != "mistral3") die(("unsupported architecture " + arch).c_str());
    auto key = [&](const char* k) { return arch + "." + k; };
    NL = g.getn(key("block_count")); D = g.getn(key("embedding_length")); F = g.getn(key("feed_forward_length"));
    NH = g.getn(key("attention.head_count")); NKV = g.getn(key("attention.head_count_kv"));
    HD = g.getn(key("attention.key_length"), D / NH); NV = g.get("token_embd.weight").ne[1];
    eps = g.getn(key("attention.layer_norm_rms_epsilon"));
    if (g.getn(key("attention.value_length"), HD) != HD || HD != 128) die("head dim must be 128");
    if (NH % NKV || NH / NKV > 8) die("too many query heads per KV head");
    NROT = g.getn(key("rope.dimension_count"), HD);
    if (NROT != HD) die("partial RoPE not supported yet");
    if (D % 256 || F % 256) die("hidden sizes must be multiples of 256");
    if (g.getn(key("attention.temperature_scale"), 0) != 0 && maxctx > g.getn(key("rope.scaling.original_context_length"), 0))
      die("attention temperature scaling would be active within the context: not supported");
    neox = arch == "qwen3"; qknorm = g.has("blk.0.attn_q_norm.weight");
    if (g.getn("tokenizer.ggml.add_bos_token", 0)) bos = g.getn("tokenizer.ggml.bos_token_id");
    eos = g.getn("tokenizer.ggml.eos_token_id", -1);
    // RoPE as ggml computes it, folded into one frequency per pair (see 6400LLMaxxing for the derivation)
    float base = g.getn(key("rope.freq_base"), 10000), theta_scale = powf(base, -2.0f / NROT), fs = 1.0f, ext = 0.0f, c0 = 0, c1 = 0;
    std::string scaling = g.strs.count(key("rope.scaling.type")) ? g.strs[key("rope.scaling.type")] : "none";
    if (scaling == "yarn") {
      float factor = g.getn(key("rope.scaling.factor")), orig = g.getn(key("rope.scaling.original_context_length"));
      float bf = g.getn(key("rope.scaling.yarn_beta_fast"), 32), bs = g.getn(key("rope.scaling.yarn_beta_slow"), 1);
      fs = 1.0f / factor; ext = 1.0f;
      auto corr = [&](float n_rot) { return HD * logf(orig / (n_rot * 2 * (float)M_PI)) / (2 * logf(base)); };
      c0 = std::max(0.0f, floorf(corr(bf))); c1 = std::min((float)HD - 1, ceilf(corr(bs)));
      float logmul = g.getn(key("rope.scaling.yarn_log_multiplier"), 0);
      auto ms = [](float sc, float m) { return sc <= 1.0f ? 1.0f : 0.1f * m * logf(sc) + 1.0f; };
      float attn = logmul != 0 ? ms(factor, 1.0f) / ms(factor, logmul) : ms(factor, 1.0f);
      attn *= 1.0f / (1.0f + 0.1f * logf(factor));
      rope_mscale = attn * (1.0f + 0.1f * logf(1.0f / fs));
    } else if (scaling != "none" && scaling != "linear") die(("unsupported rope scaling " + scaling).c_str());
    if (scaling == "linear") fs = 1.0f / g.getn(key("rope.scaling.factor"));
    const float* ff = g.has("rope_freqs.weight") ? (const float*)g.ptr(g.get("rope_freqs.weight")) : nullptr;
    rope_freq.resize(NROT / 2); float th = 1.0f;
    for (uint32_t i = 0; i < NROT / 2; i++, th *= theta_scale) {
      float extrap = th / (ff ? ff[i] : 1.0f), mix = 0;
      if (ext != 0) { float y = (float)(i - c0) / std::max(0.001f, c1 - c0); mix = (1 - std::min(1.0f, std::max(0.0f, y))) * ext; }
      rope_freq[i] = extrap * fs * (1 - mix) + extrap * mix;
    }
    fprintf(stderr, "%s: %u layers, d %u, ffn %u, heads %u/%u, vocab %u, eps %g, rope %s base %g scaling %s, qk-norm %d, bos %d\n",
            arch.c_str(), NL, D, F, NH, NKV, NV, eps, neox ? "neox" : "norm", base, scaling.c_str(), qknorm, bos);
  }

  void load(const char* path, uint32_t ctx) {
    maxctx = ctx; g.open(path); hparams();
    name = path; name = name.substr(name.rfind('/') + 1); name = name.substr(0, name.rfind('.'));
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    build();  // measure (dw == nullptr: addresses are offsets)
    size_t total = used; CK(cudaMalloc(&dw, total)); hw.resize(total); build();  // write into staging, then one copy
    CK(cudaMemcpy(dw, hw.data(), total, cudaMemcpyHostToDevice)); hw.clear(); hw.shrink_to_fit();
    munmap(g.map, g.size);
    CK(cudaMalloc(&kv, (size_t)2 * NL * kvbytes()));
    size_t n = 0; std::vector<size_t> offs; auto carve = [&](size_t floats) { offs.push_back(n); n += (floats * 4 + 255) / 256 * 256; };
    carve(D); carve(NH * HD); carve(NKV * HD); carve(NKV * HD); carve(NH * HD); carve(F); carve(VMAX * SPLITS * NH * HD); carve(VMAX * SPLITS * NH * 2); carve(NV); carve(std::max({D, F, NH * HD}) / 4); carve(std::max({D, F, NH * HD}) / 32); carve(std::max({D, F, NH * HD}) / 16);
    CK(cudaMalloc(&act, n)); CK(cudaMemset(act, 0, n));
    uint64_t a = (uint64_t)act; x = a + offs[0]; q = a + offs[1]; k = a + offs[2]; v = a + offs[3]; att = a + offs[4]; ffn = a + offs[5];
    opart = a + offs[6]; mlpart = a + offs[7]; logits_a = a + offs[8]; x8 = a + offs[9]; xd = a + offs[10]; xs = a + offs[11];
    CK(cudaMalloc(&dstate, (maxctx + 8) * 4)); CK(cudaMemset(dstate, 0, (maxctx + 8) * 4)); state_a = (uint64_t)dstate;
    CK(cudaHostAlloc(&state, (maxctx + 8) * 4, cudaHostAllocMapped)); memset(state, 0, (maxctx + 8) * 4);
    uint32_t* hs; CK(cudaHostGetDevicePointer(&hs, state, 0)); hstate_a = (uint64_t)hs;
    CK(cudaHostAlloc(&logits_h, (size_t)NV * 4, 0));
    fprintf(stderr, "weights %.1f MiB, KV cache %.1f MiB (ctx %u%s)\n", total / 1048576.0, 2.0 * NL * kvbytes() / 1048576.0, maxctx, kv8 ? ", int8" : "");
  }

  static const char* ty(uint32_t type) { return type == GGML_Q6_K ? "q6k" : "q4k"; }
  static std::string key(uint32_t type, uint32_t K, int mode) { return std::string(ty(type)) + std::to_string(K) + "_" + std::to_string(mode); }
  void reg(const std::string& n, const void* f, uint32_t threads, size_t smem = 0) {
    Kern k{}; k.f = f; k.block = dim3(threads); k.smem = smem;
    if (smem) CK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));  // static + dynamic may pass 48 KB
    P[n] = k;
  }
  void pipelines() {
    auto use = [&](const Mat& m, int mode) {
      std::string k = key(m.type, m.K, mode); if (P.count(k)) return;
      // warps per block (OURS_MVW="q4k9728_1=4,..." overrides, for tuning)
      uint32_t W = 8; const char* o = getenv("OURS_MVW"); size_t at;
      if (o && (at = std::string(o).find(k + "=")) != std::string::npos) W = atoi(o + at + k.size() + 1);
      if (m.type == GGML_Q4_K) P[k] = mode == 0 ? mv_kern<GGML_Q4_K, 0>(m.K, W) : mode == 1 ? mv_kern<GGML_Q4_K, 1>(m.K, W) : mv_kern<GGML_Q4_K, 2>(m.K, W);
      else if (m.type == GGML_Q6_K) P[k] = mode == 0 ? mv_kern<GGML_Q6_K, 0>(m.K, W) : mode == 1 ? mv_kern<GGML_Q6_K, 1>(m.K, W) : mv_kern<GGML_Q6_K, 2>(m.K, W);
      else die("unsupported matrix type");
    };
    for (auto& y : L) { use(y.q, 0); use(y.k, 0); use(y.v, 0); use(y.o, 1); use(y.gate, 2); use(y.down, 1); }
    use(head, 0);
    reg("embed", embd.type == GGML_Q6_K ? (const void*)k_embed<GGML_Q6_K> : (const void*)k_embed<GGML_Q4_K>, 256);
    reg("qk_rope", kv8 ? (const void*)k_qk_rope<128, 128, 128, true> : (const void*)k_qk_rope<128, 128, 128, false>, 128);
    uint32_t G = NH / NKV, mc = std::max(maxctx / SPLITS, MINCH);
    const void* as = nullptr;
#define AS(GG) if (G == GG) as = kv8 ? (const void*)k_attn_split<GG, true> : (const void*)k_attn_split<GG, false>;
    AS(1) AS(2) AS(3) AS(4) AS(8)
#undef AS
    if (!as) die("query heads per KV head must be 1, 2, 3, 4 or 8");
    reg("attn_split", as, 256, (size_t)G * mc * 4); attn_mc = mc;
    reg("attn_merge", (const void*)k_attn_merge<128>, 128);
    const void* ap = nullptr;
#define AP(GG) if (G == GG) ap = kv8 ? (const void*)k_attn_prefill<GG, true> : (const void*)k_attn_prefill<GG, false>;
    AP(1) AP(2) AP(3) AP(4) AP(8)
#undef AP
    reg("attn_prefill", ap, 32 * G * AWT, attn_smem());
    reg("argmax", (const void*)k_argmax, 1024); reg("setw", (const void*)k_setw, 32); reg("quant", (const void*)k_quant, 32 * QW); reg("quant_rows", (const void*)k_quant_rows, 256);
  }
  uint32_t attn_mc = 0;

  // ---- Prefill: the prompt in micro-batches of up to UB tokens, tensor-core GEMMs ----
  static constexpr uint32_t UB = 512, VMAX = 64, LOGROWS = 64;  // VMAX: attention rows per launch (partials buffer)
  uint8_t* pf = nullptr; uint64_t PGLU = 0; bool glu = false; uint64_t PX, PQ8, PD8, PS16, PS32, PQ, PK, PV, PATT, PG, PU, PLOG; float* pfl = nullptr;
  static constexpr size_t GSMEM = (size_t)(GBM + GBN) * GRS + (GBM * 8 + GBN * 8) * 4;
  void pf_init() {
    if (pf) return;
    uint32_t Kmax = std::max({D, F, NH * HD});
    size_t n = 0; std::vector<size_t> o; auto sz = [&](size_t b) { o.push_back(n); n += (b + 255) / 256 * 256; };
    sz((size_t)UB * D * 4); sz((size_t)UB * Kmax); sz((size_t)UB * Kmax / 32 * 4); sz((size_t)UB * Kmax / 16 * 4); sz((size_t)UB * NH * HD * 4);
    sz((size_t)UB * NKV * HD * 4); sz((size_t)UB * NKV * HD * 4); sz((size_t)UB * NH * HD * 4); sz((size_t)UB * F * 4); sz((size_t)UB * F * 4); sz((size_t)LOGROWS * NV * 4); sz((size_t)UB * Kmax / 32 * 4);
    sz((size_t)UB * F + (size_t)UB * F / 32 * 8);  // fused gate/up output: x8, xd, x32 for the down GEMM
    CK(cudaMalloc(&pf, n)); uint64_t b = (uint64_t)pf;
    PX = b + o[0]; PQ8 = b + o[1]; PD8 = b + o[2]; PS16 = b + o[3]; PQ = b + o[4]; PK = b + o[5]; PV = b + o[6]; PATT = b + o[7]; PG = b + o[8]; PU = b + o[9]; PLOG = b + o[10]; PS32 = b + o[11]; PGLU = b + o[12];
    CK(cudaHostAlloc(&pfl, (size_t)LOGROWS * NV * 4, 0));
    auto gp = [&](const Mat& m) {
      for (int add = 0; add < 2; add++) {
        std::string k = gk(m, add); if (P.count(k)) continue;
        if (m.type == GGML_Q4_K && !getenv("OURS_GEMM1")) {
          if (gbn == 128) reg(k, add ? (const void*)k_gemm_q4k<true, 128, 1> : (const void*)k_gemm_q4k<false, 128, 1>, 256, 2 * q4stage<128>());
          else reg(k, add ? (const void*)k_gemm_q4k<true, 64, 2> : (const void*)k_gemm_q4k<false, 64, 2>, 256, 2 * q4stage<64>());
          continue;
        }
        if (m.type == GGML_Q6_K && !getenv("OURS_GEMM1")) {
          if (gbn == 128) reg(k, add ? (const void*)k_gemm_q6k<true, 128, 1> : (const void*)k_gemm_q6k<false, 128, 1>, 256, 2 * q6stage<128>());
          else reg(k, add ? (const void*)k_gemm_q6k<true, 64, 2> : (const void*)k_gemm_q6k<false, 64, 2>, 256, 2 * q6stage<64>());
          continue;
        }
        const void* f = m.type == GGML_Q6_K ? (add ? (const void*)k_gemm<GGML_Q6_K, true> : (const void*)k_gemm<GGML_Q6_K, false>)
                                            : (add ? (const void*)k_gemm<GGML_Q4_K, true> : (const void*)k_gemm<GGML_Q4_K, false>);
        reg(k, f, 256, GSMEM);
      }
    };
    for (auto& y : L) { gp(y.q); gp(y.k); gp(y.v); gp(y.o); gp(y.gate); gp(y.up); gp(y.down); }
    glu = !getenv("OURS_GEMM1") && !getenv("OURS_NO_GLU") && F % 128 == 0;
    for (auto& y : L) glu = glu && y.gate.type == GGML_Q4_K && y.up.type == GGML_Q4_K && (y.down.type == GGML_Q4_K || y.down.type == GGML_Q6_K);
    if (glu) {
      if (gbn == 128) reg("glu_q4k", (const void*)k_gemm_q4k<false, 128, 1, true>, 256, 2 * q4stage<128>());
      else reg("glu_q4k", (const void*)k_gemm_q4k<false, 64, 2, true>, 256, 2 * q4stage<64>());
    }
    gp(head);
    fprintf(stderr, "prefill buffers %.1f MiB\n", n / 1048576.0);
  }
  static std::string gk(const Mat& m, bool add) { return std::string("gemm_") + ty(m.type) + (add ? "a" : "w"); }
  uint32_t pend = 0;  // split-K partials (in PG) that the next quant_rows adds into its input
  void quant_rows(uint64_t in, uint64_t normw, uint32_t K, uint32_t T, uint64_t mul = 0) {  // -> PQ8 / PD8 / PS16
    PC p{}; p.a[0] = PQ8; p.a[1] = PD8; p.a[2] = PS16; p.a[3] = PS32; p.a[4] = in; p.a[5] = normw; p.a[6] = mul; p.a[8] = PG; p.u0 = K; p.u1 = T; p.u2 = pend; p.f0 = eps;
    pend = 0; dispatch("quant_rows", T, p);
  }
  uint32_t gbn = getenv("OURS_GBN") ? atoi(getenv("OURS_GBN")) : 128;  // Q4_K GEMM tokens per block (64 or 128)
  uint32_t ksplit = getenv("OURS_KSPLIT") ? atoi(getenv("OURS_KSPLIT")) : 3;
  // split: K is cut in `split` parts (v2 kernels, add only); the parts beyond the first go to PG for the next quant_rows
  // in = 0: the input is PQ8 / PD8 / PS32 (k_quant_rows); else a glu() output (x8 [UB][K], xd, x32 after it)
  void gemm(const Mat& m, bool add, uint32_t T, uint64_t out, uint32_t ldo, uint32_t split = 1, uint64_t in = 0) {
    PC p{}; p.a[0] = m.a0; p.a[1] = m.a1; p.a[2] = m.a2; p.a[3] = PQ8; p.a[4] = PD8; p.a[5] = m.type == GGML_Q4_K && !getenv("OURS_GEMM1") ? PS32 : PS16; p.a[6] = out;
    if (in) { p.a[3] = in; p.a[4] = in + (uint64_t)UB * m.K; p.a[5] = p.a[4] + (uint64_t)UB * m.K / 8; }
    p.u0 = m.rows; p.u1 = T; p.u2 = ldo; p.u3 = m.K;
    uint32_t bn = !getenv("OURS_GEMM1") ? gbn : GBN;
    if (split > 1 && (getenv("OURS_GEMM1") || !add || (m.type != GGML_Q4_K && m.type != GGML_Q6_K) || (uint64_t)(split - 1) * T * ldo > (uint64_t)UB * F)) split = 1;
    p.a[8] = PG; pend = split - 1;
    dispatch(gk(m, add), (T + bn - 1) / bn, p, (m.rows + GBM - 1) / GBM, split);
  }
  // GPU state words (and the host mirror). One word goes through a kernel parameter: an async copy reads its pinned source
  // only when the stream reaches it, after later micro-batches have rewritten it (positions of micro-batch 3+ were wrong).
  // Longer runs (prompt tokens) are only written once per position before the prefill's final sync.
  void glu_ffn(const Layer& y, uint32_t T) {  // PGLU = quantized silu(gate x) * (up x), x = PQ8 (ffn_norm applied)
    PC p{}; p.a[0] = y.gate.a0; p.a[1] = y.gate.a1; p.a[2] = y.up.a0; p.a[8] = y.up.a1; p.a[3] = PQ8; p.a[4] = PD8; p.a[5] = PS32; p.a[6] = PGLU;
    p.u0 = F; p.u1 = T; p.u2 = UB * F / 32; p.u3 = y.gate.K;
    dispatch("glu_q4k", (T + gbn - 1) / gbn, p, F / 64);
  }
  void set_state(uint32_t word, const uint32_t* w, uint32_t n) {
    memcpy(state + word, w, n * 4);
    if (n == 1) { PC p{}; p.u0 = word; p.u1 = w[0]; dispatch("setw", 1, p); return; }
    CK(cudaMemcpyAsync(dstate + word, state + word, n * 4, cudaMemcpyHostToDevice, stream));
  }
  // Tokens at positions p0..p0+T-1 (T <= UB). last: then the LM head + argmax on the last row, so decode steps() continue
  // from position p0 + T exactly as after feed().
  void prefill_ub(const int32_t* toks, uint32_t T, uint32_t p0, bool last) {
    set_state(1, &p0, 1); set_state(2 + p0, (const uint32_t*)toks, T);
    PC e{}; e.a[0] = embd.a0; e.a[1] = embd.a1; e.a[2] = embd.a2; e.a[3] = PX; e.u0 = 1; e.u2 = D; dispatch("embed", T, e);
    const uint64_t kvl = kvbytes();
    for (uint32_t l = 0; l < NL; l++) {
      const Layer& y = L[l];
      quant_rows(PX, y.attn_norm, D, T);
      gemm(y.q, false, T, PQ, NH * HD); gemm(y.k, false, T, PK, NKV * HD); gemm(y.v, false, T, PV, NKV * HD);
      PC r{}; r.a[0] = PQ; r.a[1] = PK; r.a[2] = PV; r.a[3] = y.q_norm; r.a[4] = y.k_norm; r.a[5] = (uint64_t)kv + (2 * y.li) * kvl; r.a[6] = (uint64_t)kv + (2 * y.li + 1) * kvl;
      r.a[8] = rope_a; r.u0 = maxctx; r.u1 = NH; r.u2 = NKV; r.u3 = (neox ? 1 : 0) | (qknorm ? 2 : 0); r.f0 = eps; r.f1 = rope_mscale;
      dispatch("qk_rope", NH + 2 * NKV, r, T);
      if (getenv("OURS_PF_DECATT")) {  // old path (debugging): decode attention over VMAX-row chunks
        for (uint32_t c0 = 0; c0 < T; c0 += VMAX) {
          uint32_t rows = std::min(VMAX, T - c0);
          PC a{}; a.a[0] = PQ + (uint64_t)c0 * NH * HD * 4; a.a[1] = r.a[5]; a.a[2] = r.a[6]; a.a[3] = opart; a.a[4] = mlpart;
          a.a[5] = PATT + (uint64_t)c0 * NH * HD * 4; a.a[8] = c0; a.u0 = maxctx; a.u1 = NH; a.u2 = NKV; a.u3 = attn_mc;
          dispatch("attn_split", NKV * SPLITS, a, rows);
          a.a[0] = a.a[1] = a.a[2] = 0; dispatch("attn_merge", NH, a, rows);  // a0 = 0: no int8 copy (quant_rows below)
        }
      } else {
        PC a{}; a.a[0] = PQ; a.a[1] = r.a[5]; a.a[2] = r.a[6]; a.a[5] = PATT; a.u0 = maxctx; a.u1 = NH; a.u2 = NKV; a.u3 = T;
        dispatch("attn_prefill", NKV, a, (T + 16 * AWT - 1) / (16 * AWT));
      }
      quant_rows(PATT, 0, NH * HD, T); gemm(y.o, true, T, PX, D, ksplit);
      quant_rows(PX, y.ffn_norm, D, T);
      if (glu) { glu_ffn(y, T); gemm(y.down, true, T, PX, D, l + 1 < NL ? ksplit : 1, PGLU); }  // the last layer's sum has no quant_rows after it
      else {
        gemm(y.gate, false, T, PG, F); gemm(y.up, false, T, PU, F);
        quant_rows(PG, 0, F, T, PU); gemm(y.down, true, T, PX, D, l + 1 < NL ? ksplit : 1);
      }
    }
    if (last) {
      uint32_t pl = p0 + T - 1; set_state(1, &pl, 1);  // argmax records the next token at p0 + T and advances pos
      quant(PX + (uint64_t)(T - 1) * D * 4, out_norm, D); mv(head, 0, logits_a);
      PC am{}; am.a[0] = logits_a; am.a[2] = hstate_a; am.u0 = NV; dispatch("argmax", 1, am);
    }
  }
  void prefill(const int32_t* toks, uint32_t n, uint32_t p0, bool last = true) {
    pf_init();
    for (uint32_t c = 0; c < n; c += UB) prefill_ub(toks + c, std::min(UB, n - c), p0 + c, last && c + UB >= n);
    CK(cudaStreamSynchronize(stream));
  }
  // Logits of rows r0 .. r0+n-1 (n <= LOGROWS) of the last micro-batch, into host memory: [n][NV].
  const float* pf_logits(uint32_t r0, uint32_t n) {
    quant_rows(PX + (uint64_t)r0 * D * 4, out_norm, D, n); gemm(head, false, n, PLOG, NV);
    CK(cudaMemcpyAsync(pfl, (void*)PLOG, (size_t)n * NV * 4, cudaMemcpyDeviceToHost, stream)); CK(cudaStreamSynchronize(stream));
    return pfl;
  }

  bool pdl = !getenv("OURS_NO_PDL");
  std::string skip = getenv("OURS_SKIP") ? "," + std::string(getenv("OURS_SKIP")) + "," : "";  // e.g. quant,attn_split (wrong output)
  void dispatch(const std::string& n, uint32_t groups, PC pc, uint32_t gy = 1, uint32_t gz = 1) {
    auto it = P.find(n); if (it == P.end()) die(("no kernel " + n).c_str());
    for (size_t a = 1, b; a < skip.size() && (b = skip.find(',', a)) != std::string::npos; a = b + 1)  // timing experiments only
      if (b > a && n.compare(0, b - a, skip, a, b - a) == 0) return;
    const Kern& k = it->second; pc.a[7] = state_a;
    cudaLaunchConfig_t cfg{}; cfg.gridDim = dim3(groups, gy, gz); cfg.blockDim = k.block; cfg.dynamicSmemBytes = k.smem; cfg.stream = stream;
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = pdl;
    cfg.attrs = at; cfg.numAttrs = 1;
    void* args[] = {&pc};
    CK(cudaLaunchKernelExC(&cfg, k.f, args));
    if (trace) { fprintf(stderr, "%s (%u x %u) ...", n.c_str(), groups, gy); CK(cudaStreamSynchronize(stream)); fprintf(stderr, " ok\n"); }
  }
  void quant(uint64_t in, uint64_t normw, uint32_t K, uint32_t rows = 1) {  // -> x8 / xd / xs (normw = 0: no norm)
    if (K > 32 * QW * QMAXG || K % 32) die("k_quant: K too large (raise QMAXG) or not a multiple of 32");
    PC p{}; p.a[0] = x8; p.a[1] = xd; p.a[2] = xs; p.a[4] = in; p.a[5] = normw; p.u0 = K; p.f0 = eps; dispatch("quant", 1, p, rows);
  }
  // on the last quant(): mode 0: out = W x; 1: out += W x; 2: out = silu(W x) * (W2 x)
  void mv(const Mat& m, int mode, uint64_t out, const Mat* m2 = nullptr) {
    PC pc{}; bool q6 = m.type == GGML_Q6_K;
    pc.a[0] = m.a0; pc.a[1] = m.a1; pc.a[2] = q6 ? m.a2 : (m2 ? m2->a0 : 0); pc.a[3] = m2 ? m2->a1 : 0;
    if (m2 && m2->type != m.type) die("gate and up must have the same type");
    if (q6 && m2) {  // Q6_K dual: the second matrix sits at one offset from all three streams (built back to back)
      if (m2->a1 - m.a1 != m2->a0 - m.a0 || m2->a2 - m.a2 != m2->a0 - m.a0 || m2->a0 - m.a0 > 0xFFFFFFFFull) die("Q6_K gate/up not laid out back to back");
      pc.u1 = m2->a0 - m.a0;
    }
    pc.a[4] = x8; pc.a[5] = xd; pc.a[8] = xs; pc.a[6] = out; pc.u0 = m.rows;
    const Kern& k = P[key(m.type, m.K, mode)];
    uint32_t nrg = (m.rows + k.rpw - 1) / k.rpw, groups = (nrg + k.wpb - 1) / k.wpb;
    dispatch(key(m.type, m.K, mode), groups, pc);
  }

  bool trace = getenv("OURS_TRACE") != nullptr, rb_ = false;  // debugging: no graph, sync + print after every kernel
  void record(bool readback = false) {
    rb_ = readback; if (trace) return;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    issue(readback);
    cudaGraph_t gr; CK(cudaStreamEndCapture(stream, &gr));
    CK(cudaGraphInstantiate(&gexec, gr, 0));
  }
  void issue(bool readback) {
    PC e{}; e.a[0] = embd.a0; e.a[1] = embd.a1; e.a[2] = embd.a2; e.a[3] = x; e.u2 = D; dispatch("embed", 1, e);
    const uint64_t kvl = kvbytes();
    for (uint32_t l = 0; l < NL; l++) {
      const Layer& y = L[l];
      quant(x, y.attn_norm, D); mv(y.q, 0, q); mv(y.k, 0, k); mv(y.v, 0, v);
      PC r{}; r.a[0] = q; r.a[1] = k; r.a[2] = v; r.a[3] = y.q_norm; r.a[4] = y.k_norm; r.a[5] = (uint64_t)kv + (2 * y.li) * kvl; r.a[6] = (uint64_t)kv + (2 * y.li + 1) * kvl;
      r.a[8] = rope_a; r.u0 = maxctx; r.u1 = NH; r.u2 = NKV; r.u3 = (neox ? 1 : 0) | (qknorm ? 2 : 0); r.f0 = eps; r.f1 = rope_mscale;
      dispatch("qk_rope", NH + 2 * NKV, r);
      PC a{}; a.a[0] = q; a.a[1] = r.a[5]; a.a[2] = r.a[6]; a.a[3] = opart; a.a[4] = mlpart; a.a[5] = att; a.u0 = maxctx; a.u1 = NH; a.u2 = NKV; a.u3 = attn_mc;
      dispatch("attn_split", NKV * SPLITS, a);
      PC mg = a; mg.a[0] = x8; mg.a[1] = xd; mg.a[2] = xs; dispatch("attn_merge", NH, mg);
      mv(y.o, 1, x);  // input quantized by attn_merge
      quant(x, y.ffn_norm, D); mv(y.gate, 2, ffn, &y.up);
      quant(ffn, 0, F); mv(y.down, 1, x);
    }
    quant(x, out_norm, D); mv(head, 0, logits_a);
    PC am{}; am.a[0] = logits_a; am.a[2] = hstate_a; am.u0 = NV; dispatch("argmax", 1, am);
    if (readback) CK(cudaMemcpyAsync(logits_h, (void*)logits_a, (size_t)NV * 4, cudaMemcpyDeviceToHost, stream));
  }
  void steps(uint32_t n) {
    for (uint32_t i = 0; i < n; i++) if (trace) issue(rb_); else CK(cudaGraphLaunch(gexec, stream));
    CK(cudaStreamSynchronize(stream));
  }
  void feed(uint32_t token, uint32_t pos) {  // sets token and position on the GPU, then one decode step
    state[0] = token; state[1] = pos; state[2 + pos] = token;
    CK(cudaMemcpyAsync(dstate, state, 8, cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(dstate + 2 + pos, state + 2 + pos, 4, cudaMemcpyHostToDevice, stream));
    steps(1);
  }
};

int main(int argc, char** argv) {
  if (argc < 4) die("usage: ours check <model> <ref.bin> | ours bench <model> <n_prompt> <n_gen>");
  std::string cmd = argv[1];
  CK(cudaSetDevice(0)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0)); nsm = pr.multiProcessorCount;
  if (!strstr(pr.name, "5060 Ti")) fprintf(stderr, "warning: tuned for the RTX 5060 Ti, running on %s\n", pr.name);
  Engine e; double t0 = now();
  e.load(argv[2], getenv("OURS_CTX") ? atoi(getenv("OURS_CTX")) : 4096); e.pipelines(); e.record(cmd == "check" || cmd == "pfcmp");  // with the logits copy to the host
  fprintf(stderr, "loaded in %.2f s\n", now() - t0);

  if (cmd == "check") {
    FILE* f = fopen(argv[3], "rb"); if (!f) die("no ref file");
    int32_t n, nv; fread(&n, 4, 1, f); fread(&nv, 4, 1, f);
    std::vector<int32_t> toks(n); fread(toks.data(), 4, n, f);
    std::vector<float> ref((size_t)n * nv); fread(ref.data(), 4, ref.size(), f); fclose(f);
    int top1 = 0; double kl_sum = 0, kl_max = 0, maxdiff = 0;
    // OURS_PREFILL=k: positions 0..k-1 through the batched prefill (logits of its last micro-batch), the rest decode steps
    int npf = getenv("OURS_PREFILL") ? std::min(n, atoi(getenv("OURS_PREFILL"))) : 0, lb = npf > 0 ? (npf - 1) / Engine::UB * Engine::UB : 0, skipped = 0;
    if (npf > 0) e.prefill(toks.data(), npf, 0, false);
    const float* slice = nullptr;
    for (int i = 0; i < n; i++) {
      const float* o;
      if (i < lb) { skipped++; continue; }
      if (i < npf) { int rr = i - lb; if (rr % Engine::LOGROWS == 0) slice = e.pf_logits(rr, std::min((int)Engine::LOGROWS, npf - i)); o = slice + (size_t)(rr % Engine::LOGROWS) * e.NV; }
      else { e.feed(toks[i], i); o = e.logits_h; }
      const float* r = &ref[(size_t)i * nv];
      int ar = 0, ao = 0; double mr = -1e30, mo = -1e30;
      for (int v = 0; v < nv; v++) { if (r[v] > r[ar]) ar = v; if (o[v] > o[ao]) ao = v; mr = std::max(mr, (double)r[v]); mo = std::max(mo, (double)o[v]); maxdiff = std::max(maxdiff, (double)fabs(r[v] - o[v])); }
      double zr = 0, zo = 0; for (int v = 0; v < nv; v++) { zr += exp(r[v] - mr); zo += exp(o[v] - mo); }
      double kl = 0; for (int v = 0; v < nv; v++) { double lpr = r[v] - mr - log(zr), lpo = o[v] - mo - log(zo); kl += exp(lpr) * (lpr - lpo); }
      kl_sum += kl; kl_max = std::max(kl_max, kl); top1 += ar == ao;
      if (i >= npf && (int)e.state[0] != ao) fprintf(stderr, "pos %d: GPU argmax %u != CPU argmax %d\n", i, e.state[0], ao);
      if (i < 3 || ar != ao) fprintf(stderr, "pos %d: ref top %d (%.3f) ours %d (%.3f) KL %.5f\n", i, ar, r[ar], ao, o[ao], kl);
    }
    n -= skipped;
    printf("{\"positions\": %d, \"top1_agree\": %.4f, \"mean_kl\": %.6f, \"max_kl\": %.6f, \"max_abs_logit_diff\": %.4f}\n", n, (double)top1 / n, kl_sum / n, kl_max, maxdiff);
  } else if (cmd == "pfcmp") {  // ours pfcmp <model> <tokens.bin> <n>: prefill vs decode logits, last 64 of n positions
    FILE* f = fopen(argv[3], "rb"); if (!f) die("no tokens file");
    std::vector<int32_t> toks(1 << 20); toks.resize(fread(toks.data(), 4, toks.size(), f)); fclose(f);
    const int n = std::min<int>(argc > 4 ? atoi(argv[4]) : 2048, toks.size()), lb = (n - 1) / Engine::UB * Engine::UB, nr = std::min(Engine::LOGROWS, (uint32_t)(n - lb)), nv = e.NV;
    if (n + 8 > (int)e.maxctx) die("n > context (set OURS_CTX)");
    e.prefill(toks.data(), n, 0, false);
    std::vector<float> pf(e.pf_logits(n - lb - nr, nr), e.pf_logits(n - lb - nr, nr) + (size_t)nr * nv);
    int top1 = 0, nn = 0; double kl_sum = 0, kl_max = 0, nll_r = 0, nll_o = 0;
    for (int i = 0; i < n; i++) {
      e.feed(toks[i], i); if (i < n - (int)nr) continue;
      const float *r = e.logits_h, *o = &pf[(size_t)(i - (n - nr)) * nv];  // r: decode (f32 attention), o: prefill
      int ar = 0, ao = 0; double mr = -1e30, mo = -1e30;
      for (int v = 0; v < nv; v++) { if (r[v] > r[ar]) ar = v; if (o[v] > o[ao]) ao = v; mr = std::max(mr, (double)r[v]); mo = std::max(mo, (double)o[v]); }
      double zr = 0, zo = 0; for (int v = 0; v < nv; v++) { zr += exp(r[v] - mr); zo += exp(o[v] - mo); }
      double kl = 0; for (int v = 0; v < nv; v++) { double lpr = r[v] - mr - log(zr), lpo = o[v] - mo - log(zo); kl += exp(lpr) * (lpr - lpo); }
      kl_sum += kl; kl_max = std::max(kl_max, kl); top1 += ar == ao;
      if (i + 1 < n) { nll_r += -(r[toks[i + 1]] - mr - log(zr)); nll_o += -(o[toks[i + 1]] - mo - log(zo)); nn++; }
    }
    printf("{\"n\": %d, \"positions\": %u, \"top1_agree\": %.4f, \"mean_kl\": %.6f, \"max_kl\": %.6f, \"nll_decode\": %.4f, \"nll_prefill\": %.4f}\n", n, nr, (double)top1 / nr, kl_sum / nr, kl_max, nll_r / nn, nll_o / nn);
  } else if (cmd == "pp") {  // ours pp <model> <n_prompt> [reps]: prompt processing speed (batched prefill from position 0)
    uint32_t np = atoi(argv[3]), reps = argc > 4 ? atoi(argv[4]) : 3; if (np + 8 > e.maxctx) die("n_prompt > context (set OURS_CTX)");
    std::vector<int32_t> toks(np); for (uint32_t i = 0; i < np; i++) toks[i] = (i * 7919u + 13u) % (e.NV - 1000);
    e.prefill(toks.data(), np, 0);  // warm-up
    std::vector<double> ts;
    for (uint32_t r = 0; r < reps; r++) { double t = now(); e.prefill(toks.data(), np, 0); ts.push_back(now() - t); }
    std::sort(ts.begin(), ts.end()); double dt = ts[ts.size() / 2];
    printf("{\"n_prompt\": %u, \"seconds\": %.4f, \"tok_s\": %.2f, \"next_token\": %u}\n", np, dt, np / dt, e.state[0]);
  } else if (cmd == "bench") {
    uint32_t np = atoi(argv[3]), ng = atoi(argv[4]);
    if (np + ng + 8 > e.maxctx) die("n_prompt + n_gen > context (set OURS_CTX)");
    std::vector<int32_t> pt(np); for (uint32_t i = 0; i < np; i++) pt[i] = 1000 + i;
    if (np > 1) e.prefill(pt.data(), np, 0); else e.feed(pt[0], 0);  // context depth np before generating
    e.steps(4);
    double t = now(); e.steps(ng); double dt = now() - t;
    printf("{\"n_prompt\": %u, \"n_gen\": %u, \"seconds\": %.4f, \"tok_s\": %.2f, \"final_pos\": %u}\n", np, ng, dt, ng / dt, e.state[1]);
  }
  return 0;
}
