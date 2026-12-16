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
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>
#include "kernels.cuh"
#include "kern_table.cuh"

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
static int nsm = 0;

// ---- Model on the GPU ----
struct Mat { uint32_t type, rows, K; uint64_t a0, a1, a2; };
struct Layer {
  Mat q, k, v, o, gate, up, down; uint64_t attn_norm, ffn_norm, q_norm, k_norm; uint32_t li = 0;  // li: index among attention / DeltaNet layers
  bool lin = false; Mat qkv, z, beta, alpha, sout; uint64_t conv_w = 0, gp = 0;  // Qwen3.5 linear attention (Gated DeltaNet)
};

struct Engine {
  uint32_t D, F, NL, NH, NKV, HD, NV, NROT;
  // Qwen3.5 hybrid: every interval-th layer is gated attention (head dim 256, partial RoPE, q = [q | gate] per head), the rest
  // Gated DeltaNet with NKH key / NVH value heads of 128, conv over CD = 2 KD + VD channels; NLIN layers own a recurrent state.
  bool hybrid = false; uint32_t NKH = 0, NVH = 0, KD = 0, VD = 0, CD = 0, NATT = 0, NLIN = 0, QF = 0;  // QF: q floats per token
  uint8_t *ssm = nullptr, *convst = nullptr; size_t ssm_bytes = 0, conv_bytes = 0; uint64_t lqkv = 0, lconv = 0, lz = 0, lba = 0, lout = 0;
  Gguf g; uint32_t maxctx; std::string name;
  std::vector<Layer> L; Mat embd, head; uint64_t out_norm, rope_a;
  float eps = 1e-6f, rope_mscale = 1.0f; bool neox = false, qknorm = false; std::vector<float> rope_freq; int bos = -1, eos = -1;
  uint8_t* dw = nullptr; std::vector<uint8_t> hw;  // weights on the GPU, host staging while building
  uint8_t *kv = nullptr, *act = nullptr; uint32_t* dstate = nullptr; uint32_t* state = nullptr; float* logits_h = nullptr;
  uint64_t x8, xd, xs, x, q, k, v, att, ffn, opart, mlpart, logits_a, state_a, hstate_a;
  std::map<std::string, Kern> P;
  cudaStream_t stream; std::vector<cudaGraphExec_t> gexecs;  // decode graph per slot (its page table / state baked in)
  // ---- Slots (server --parallel): KV pool of PAGE-position pages shared by NSLOT sequences, each up to maxctx positions
  // (= OURS_CTX * NSLOT, llama-server -kvu). Unused page-table entries point at a trash page; NSLOT + 1 slack pages. A
  // sequence's DeltaNet state (Qwen3.5) is per slot: ssm / convst hold NSLOT copies of ssm_bytes / conv_bytes.
  static constexpr uint32_t PAGE = 256, RTMAX = 16;  // RTMAX: rows of a multi pass (row table: token, pos, slot)
  uint32_t NSLOT = 1, NPMAX = 0, NPAGES = 0, NCELL = 0, TRASH = 0, cur_slot = 0;
  std::vector<std::vector<uint32_t>> spg; std::vector<uint32_t> freep;  // pages of each slot (position order), free pages
  uint32_t *ptd = nullptr, *pth = nullptr;  // device [RTMAX*3 row table][NSLOT][NPMAX] page tables; pinned host mirror of the tables
  void put_pt(uint32_t s) {  // stream-ordered, then waits: the pinned source is not rewritten before the copy has read it
    CK(cudaMemcpyAsync(ptd + RTMAX * 3 + (size_t)s * NPMAX, pth + (size_t)s * NPMAX, NPMAX * 4, cudaMemcpyHostToDevice, stream)); CK(cudaStreamSynchronize(stream));
  }
  // pages for positions < npos of slot s; false: past maxctx or the pool is short (nothing taken then)
  bool reserve(uint32_t s, uint32_t npos) {
    const uint32_t need = (npos + PAGE - 1) / PAGE; auto& v = spg[s];
    if (need > NPMAX) return false;
    if (need <= v.size()) return true;
    if (freep.size() < need - v.size()) return false;
    while (v.size() < need) { pth[(size_t)s * NPMAX + v.size()] = freep.back(); v.push_back(freep.back()); freep.pop_back(); }
    put_pt(s); return true;
  }
  void release(uint32_t s, uint32_t npos) {  // keep only the pages of positions < npos
    const uint32_t keep = (npos + PAGE - 1) / PAGE; auto& v = spg[s]; if (v.size() <= keep) return;
    while (v.size() > keep) { freep.push_back(v.back()); v.pop_back(); pth[(size_t)s * NPMAX + v.size()] = TRASH; }
    put_pt(s);
  }
  uint64_t ssm_slot() const { return (uint64_t)ssm + (uint64_t)cur_slot * ssm_bytes; }
  uint64_t conv_slot() const { return (uint64_t)convst + (uint64_t)cur_slot * conv_bytes; }
  size_t used = 0;
  bool kv8 = getenv("OURS_KV8") && atoi(getenv("OURS_KV8"));  // int8 KV cache with an f16 scale per 32 dims
  uint64_t kvbytes() const { return (uint64_t)NKV * NCELL * (kv8 ? HD + HD / 16 : HD * 2); }  // one layer's K (or V): all pool cells
  uint64_t place(size_t n) { size_t o = used; used = (used + n + 255) / 256 * 256; return (uint64_t)dw + o; }
  uint8_t* hostp(uint64_t a) { return hw.data() + (a - (uint64_t)dw); }
  bool writing() const { return !hw.empty(); }

  uint64_t f32n(const std::string& n, size_t len) {  // a whole f32 tensor of len values, any shape
    const Tensor& t = g.get(n); if (t.type != GGML_F32 || (size_t)t.ne[0] * (t.ne.size() > 1 ? t.ne[1] : 1) != len) die(("bad f32 tensor " + n).c_str());
    uint64_t a = place(len * 4); if (writing()) memcpy(hostp(a), g.ptr(t), len * 4); return a;
  }
  std::vector<float> fvec(const std::string& n) { const Tensor& t = g.get(n); if (t.type != GGML_F32) die(("bad f32 tensor " + n).c_str()); const float* p = (const float*)g.ptr(t); return std::vector<float>(p, p + t.ne[0]); }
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
    } else if (t.type == GGML_Q3_K) {  // block: hmask[32], qs[64], scales[12], d -> 2 units (hmask, qs half 0, qs half 1) + header
      m.a0 = place(nb * 96); m.a1 = place(nb * 16);
      if (writing()) for (size_t b = 0; b < nb; b++) {
        const uint8_t* s = src + b * 110; uint8_t* q = hostp(m.a0) + b * 96; uint8_t* h = hostp(m.a1) + b * 16;
        for (int u = 0; u < 2; u++) { memcpy(q + u * 48, s + 16 * u, 16); memcpy(q + u * 48 + 16, s + 32 + 16 * u, 16); memcpy(q + u * 48 + 32, s + 64 + 16 * u, 16); }
        memcpy(h, s + 108, 2); h[2] = h[3] = 0; memcpy(h + 4, s + 96, 12);
      }
    } else if (t.type == GGML_Q1_0 || t.type == GGML_Q2_0) {  // block: d, then 16 B of bits (128 x 1 bit or 64 x 2 bits)
      const bool one = t.type == GGML_Q1_0; const size_t nbl = (size_t)rows * (K / (one ? 128 : 64));
      m.a0 = place(nbl * 16); m.a1 = place(nbl * 2);
      if (writing()) for (size_t b = 0; b < nbl; b++) {
        const uint8_t* s = src + b * 18; uint8_t* q = hostp(m.a0) + b * 16;
        memcpy(hostp(m.a1) + b * 2, s, 2);
        if (one) for (int w = 0; w < 4; w++) for (int i = 0; i < 4; i++) {  // byte i, bit k <- position 4k + i of the word's 32 (was bit p)
          uint8_t v = 0; for (int k = 0; k < 8; k++) { int pp = 4 * k + i; v |= ((s[2 + 4 * w + pp / 8] >> (pp % 8)) & 1) << k; }
          q[4 * w + i] = v;
        }
        else for (int w = 0; w < 4; w++) for (int i = 0; i < 4; i++) {  // byte i, pair k <- position 4k + i (was byte k, pair i)
          uint8_t v = 0; for (int k = 0; k < 4; k++) v |= ((s[2 + 4 * w + k] >> (2 * i)) & 3) << (2 * k);
          q[4 * w + i] = v;
        }
      }
    } else die(("unsupported type for " + n).c_str());
    return m;
  }
  void build() {
    used = 0; L.resize(NL);
    embd = mat("token_embd.weight", D, NV); out_norm = f32("output_norm.weight", D);
    head = g.has("output.weight") ? mat("output.weight", D, NV) : embd;
    rope_a = floats(rope_freq);
    uint32_t na = 0, nl = 0, interval = hybrid ? g.getn("qwen35.full_attention_interval", 4) : 1;
    for (uint32_t l = 0; l < NL; l++) {
      std::string b = "blk." + std::to_string(l) + "."; Layer& y = L[l];
      y.lin = hybrid && (l + 1) % interval != 0; y.li = y.lin ? nl++ : na++;
      if (y.lin) {
        y.qkv = mat(b + "attn_qkv.weight", D, CD); y.z = mat(b + "attn_gate.weight", D, VD);
        y.beta = mat(b + "ssm_beta.weight", D, NVH); y.alpha = mat(b + "ssm_alpha.weight", D, NVH); y.sout = mat(b + "ssm_out.weight", VD, D);
        y.conv_w = f32n(b + "ssm_conv1d.weight", (size_t)4 * CD);
        std::vector<float> gp = fvec(b + "ssm_dt.bias"), A = fvec(b + "ssm_a"), nw = fvec(b + "ssm_norm.weight");
        if (gp.size() != NVH || A.size() != NVH || nw.size() != 128) die("bad DeltaNet parameter sizes");
        gp.insert(gp.end(), A.begin(), A.end()); gp.insert(gp.end(), nw.begin(), nw.end()); y.gp = floats(gp);
      } else {
        y.q = mat(b + "attn_q.weight", D, QF); y.k = mat(b + "attn_k.weight", D, NKV * HD); y.v = mat(b + "attn_v.weight", D, NKV * HD);
        y.o = mat(b + "attn_output.weight", NH * HD, D);
        if (qknorm) { y.q_norm = f32(b + "attn_q_norm.weight", HD); y.k_norm = f32(b + "attn_k_norm.weight", HD); }
      }
      y.gate = mat(b + "ffn_gate.weight", D, F); y.up = mat(b + "ffn_up.weight", D, F); y.down = mat(b + "ffn_down.weight", F, D);
      y.attn_norm = f32(b + "attn_norm.weight", D); y.ffn_norm = f32(b + (hybrid ? "post_attention_norm.weight" : "ffn_norm.weight"), D);
    }
    NATT = na; NLIN = nl;
  }

  void hparams() {
    std::string arch = g.strs["general.architecture"];
    if (arch != "qwen3" && arch != "llama" && arch != "mistral3" && arch != "qwen35") die(("unsupported architecture " + arch).c_str());
    hybrid = arch == "qwen35";
    auto key = [&](const char* k) { return arch + "." + k; };
    NL = g.getn(key("block_count")); D = g.getn(key("embedding_length")); F = g.getn(key("feed_forward_length"));
    NH = g.getn(key("attention.head_count")); NKV = g.getn(key("attention.head_count_kv"));
    HD = g.getn(key("attention.key_length"), D / NH); NV = g.get("token_embd.weight").ne[1];
    eps = g.getn(key("attention.layer_norm_rms_epsilon"));
    if (g.getn(key("attention.value_length"), HD) != HD || (HD != 128 && !(hybrid && HD == 256))) die("head dim must be 128 (256: Qwen3.5)");
    if (NH % NKV || NH / NKV > 8) die("too many query heads per KV head");
    NROT = g.getn(key("rope.dimension_count"), HD);
    if (NROT != HD && !(hybrid && HD == 256 && NROT == 64)) die("partial RoPE: only Qwen3.5's 64 of 256 dims");
    QF = NH * HD * (hybrid ? 2 : 1);
    if (hybrid) {
      NKH = g.getn(key("ssm.group_count")); NVH = g.getn(key("ssm.time_step_rank")); KD = 128 * NKH; VD = g.getn(key("ssm.inner_size")); CD = 2 * KD + VD;
      if (g.getn(key("ssm.state_size")) != 128 || VD != 128 * NVH || g.getn(key("ssm.conv_kernel")) != 4 || NVH % NKH) die("unsupported DeltaNet shape");
    }
    if (D % 256 || F % 256) die("hidden sizes must be multiples of 256");
    if (g.getn(key("attention.temperature_scale"), 0) != 0 && maxctx > g.getn(key("rope.scaling.original_context_length"), 0))
      die("attention temperature scaling would be active within the context: not supported");
    neox = arch == "qwen3" || hybrid; qknorm = hybrid || g.has("blk.0.attn_q_norm.weight");  // Qwen3.5: layer 0 is DeltaNet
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
    NPMAX = (maxctx + PAGE - 1) / PAGE; NPAGES = NPMAX + NSLOT + 1; TRASH = NPAGES - 1; NCELL = NPAGES * PAGE;
    CK(cudaMalloc(&kv, (size_t)2 * NATT * kvbytes()));
    {
      const size_t nw = RTMAX * 3 + (size_t)NSLOT * NPMAX;
      CK(cudaMalloc(&ptd, nw * 4)); CK(cudaMemset(ptd, 0, RTMAX * 3 * 4)); CK(cudaHostAlloc(&pth, (size_t)NSLOT * NPMAX * 4, 0));
      for (size_t i = 0; i < (size_t)NSLOT * NPMAX; i++) pth[i] = TRASH;
      spg.assign(NSLOT, {}); freep.clear(); for (uint32_t i = TRASH; i-- > 0;) freep.push_back(i);  // back = page 0
      if (getenv("OURS_PAGE_SHUFFLE")) { std::mt19937 rg(5); std::shuffle(freep.begin(), freep.end(), rg); }  // testing: scattered pages
      for (uint32_t s = 0; s < NSLOT; s++) put_pt(s);
      const uint32_t* pt = ptd + RTMAX * 3; const uint32_t* rt = ptd;
      CK(cudaMemcpyToSymbol(c_pt, &pt, sizeof pt)); CK(cudaMemcpyToSymbol(c_rt, &rt, sizeof rt)); CK(cudaMemcpyToSymbol(c_npmax, &NPMAX, 4));
      if (NSLOT == 1 && !reserve(0, maxctx)) die("KV pool too small");  // the tools: one sequence owns the whole context
    }
    if (hybrid) {
      ssm_bytes = (size_t)NLIN * NVH * 128 * 128 * 4; conv_bytes = (size_t)NLIN * CD * 3 * 4;  // per slot
      CK(cudaMalloc(&ssm, ssm_bytes * NSLOT)); CK(cudaMalloc(&convst, conv_bytes * NSLOT));
      fprintf(stderr, "hybrid: %u attention + %u DeltaNet layers, recurrent state %.1f MiB\n", NATT, NLIN, (ssm_bytes + conv_bytes) / 1048576.0);
    }
    {  // split attention: chunks of at most attn_mc positions (scores in shared memory: G * attn_mc floats, <= 32 KiB); 16
       // splits, more only when a sequence can be longer than 16 chunks (identical results for n <= 16 * attn_mc)
      const uint32_t G = NH / NKV, cap = std::max<uint32_t>(MINCH, 32768 / (4 * G) / 32 * 32);
      attn_mc = std::min(std::max((maxctx + SPLITS - 1) / SPLITS, MINCH), cap); SMAX = std::max(SPLITS, (maxctx + attn_mc - 1) / attn_mc);
    }
    const uint32_t KM = std::max({D, F, NH * HD, VD});
    size_t n = 0; std::vector<size_t> offs; auto carve = [&](size_t floats) { offs.push_back(n); n += (floats * 4 + 255) / 256 * 256; };
    carve(D); carve(QF); carve(NKV * HD); carve(NKV * HD); carve(NH * HD); carve(F); carve(VMAX * SMAX * NH * HD); carve(VMAX * SMAX * NH * 2); carve(NV); carve(KM / 4); carve(KM / 32); carve(KM / 16);
    carve(CD); carve(CD); carve(VD); carve(2 * NVH); carve(VD);  // DeltaNet decode: qkv, conv out, z, beta | alpha, out
    CK(cudaMalloc(&act, n)); CK(cudaMemset(act, 0, n));
    uint64_t a = (uint64_t)act; x = a + offs[0]; q = a + offs[1]; k = a + offs[2]; v = a + offs[3]; att = a + offs[4]; ffn = a + offs[5];
    opart = a + offs[6]; mlpart = a + offs[7]; logits_a = a + offs[8]; x8 = a + offs[9]; xd = a + offs[10]; xs = a + offs[11];
    lqkv = a + offs[12]; lconv = a + offs[13]; lz = a + offs[14]; lba = a + offs[15]; lout = a + offs[16];
    CK(cudaMalloc(&dstate, (maxctx + 8) * 4)); CK(cudaMemset(dstate, 0, (maxctx + 8) * 4)); state_a = (uint64_t)dstate;
    CK(cudaHostAlloc(&state, (maxctx + 8) * 4, cudaHostAllocMapped)); memset(state, 0, (maxctx + 8) * 4);
    uint32_t* hs; CK(cudaHostGetDevicePointer(&hs, state, 0)); hstate_a = (uint64_t)hs;
    CK(cudaHostAlloc(&logits_h, (size_t)NV * 4, 0)); CK(cudaHostAlloc(&slotlog, (size_t)NSLOT * NV * 4, 0));
    fprintf(stderr, "weights %.1f MiB, KV cache %.1f MiB (%u slot%s, %u pages of %u, up to %u positions per sequence%s)\n", total / 1048576.0,
            2.0 * NATT * kvbytes() / 1048576.0, NSLOT, NSLOT > 1 ? "s" : "", NPAGES, PAGE, maxctx, kv8 ? ", int8" : "");
  }

  static const char* ty(uint32_t type) { return type == GGML_Q6_K ? "q6k" : type == GGML_Q3_K ? "q3k" : type == GGML_Q1_0 ? "q10" : type == GGML_Q2_0 ? "q20" : "q4k"; }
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
      P[k] = mv_table(m.type, mode, m.K, W); P["b" + k] = mvb_table(m.type, mode, m.K);
    };
    for (auto& y : L) {
      if (y.lin) { use(y.qkv, 0); use(y.z, 0); use(y.beta, 0); use(y.alpha, 0); use(y.sout, 1); }
      else { use(y.q, 0); use(y.k, 0); use(y.v, 0); use(y.o, 1); }
      use(y.gate, 2); use(y.down, 1);
    }
    use(head, 0);
    reg("embed", embd.type == GGML_Q6_K ? (const void*)k_embed<GGML_Q6_K> : embd.type == GGML_Q3_K ? (const void*)k_embed<GGML_Q3_K> : embd.type == GGML_Q1_0 ? (const void*)k_embed<GGML_Q1_0>
                 : embd.type == GGML_Q2_0 ? (const void*)k_embed<GGML_Q2_0> : (const void*)k_embed<GGML_Q4_K>, 256);
    uint32_t G = NH / NKV, mc = attn_mc;
    const void* as = nullptr;
    if (hybrid) {  // Qwen3.5: head dim 256, RoPE on 64 dims, q = [q | gate] per head
      reg("qk_rope", kv8 ? (const void*)k_qk_rope<256, 64, 512, true> : (const void*)k_qk_rope<256, 64, 512, false>, 256);
#define AS(GG) if (G == GG) as = kv8 ? (const void*)k_attn_split<GG, true, 256, 512> : (const void*)k_attn_split<GG, false, 256, 512>;
      AS(1) AS(2) AS(4) AS(6) AS(8)
#undef AS
      reg("attn_merge", (const void*)k_attn_merge<256>, 256);
      reg("gdn_conv", (const void*)k_gdn_conv<false>, 256); reg("gdn_step", (const void*)k_gdn_step<false>, 256);
      reg("gdn_conv_m", (const void*)k_gdn_conv<true>, 256); reg("gdn_step_m", (const void*)k_gdn_step<true>, 256);
      reg("gdn_conv_b", (const void*)k_gdn_conv_b, 64); reg("gdn_qknorm", (const void*)k_gdn_qknorm, 128);
      reg("gdn_step_b", (const void*)k_gdn_step_b, 128); reg("gdn_norm", (const void*)k_gdn_norm, 128);
    } else {
      reg("qk_rope", kv8 ? (const void*)k_qk_rope<128, 128, 128, true> : (const void*)k_qk_rope<128, 128, 128, false>, 128);
#define AS(GG) if (G == GG) as = kv8 ? (const void*)k_attn_split<GG, true> : (const void*)k_attn_split<GG, false>;
      AS(1) AS(2) AS(3) AS(4) AS(8)
#undef AS
      reg("attn_merge", (const void*)k_attn_merge<128>, 128);
    }
    if (!as) die("query heads per KV head must be 1, 2, 3, 4 or 8 (6: Qwen3.5)");
    reg("attn_split", as, 256, (size_t)G * mc * 4);
    const void* ap = nullptr;
#define AP(GG) if (G == GG) ap = kv8 ? (const void*)k_attn_prefill<GG, true> : (const void*)k_attn_prefill<GG, false>;
    if (!hybrid) { AP(1) AP(2) AP(3) AP(4) AP(8) }
#undef AP
    if (!hybrid) reg("attn_prefill", ap, 32 * G * AWT, attn_smem());
    else {  // Qwen3.5 (head dim 256, gated): 32-key tiles, one 16-row group per block; prompt pieces > vmvh rows
#define AP2(GG) if (G == GG) ap = kv8 ? (const void*)k_attn_prefill<GG, true, 256, 512, 32, 1> : (const void*)k_attn_prefill<GG, false, 256, 512, 32, 1>;
      AP2(1) AP2(2) AP2(4) AP2(6) AP2(8)
#undef AP2
      if (ap && !getenv("OURS_PF_DECATT")) { reg("attn_prefill", ap, 32 * G, attn_smem<256, 32>()); pfrows = 16; }
    }
    reg("argmax", (const void*)k_argmax, 1024); reg("setw", (const void*)k_setw, 32); reg("quant", (const void*)k_quant, 256); reg("quant_rows", (const void*)k_quant_rows, 256);
  }
  uint32_t attn_mc = 0, SMAX = SPLITS;  // split attention: max chunk, splits launched
  uint32_t pfrows = 16 * AWT;  // prompt attention: query rows per block

  // ---- Prefill: the prompt in micro-batches of up to UB tokens, tensor-core GEMMs ----
  static constexpr uint32_t UB = 512, VMAX = 64, LOGROWS = 64;  // VMAX: attention rows per launch (partials buffer)
  uint8_t* pf = nullptr; uint64_t PGLU = 0, PB = 0; bool glu = false; uint64_t PX, PQ8, PD8, PS16, PS32, PQ, PK, PV, PATT, PG, PU, PLOG; float* pfl = nullptr;
  static constexpr size_t GSMEM = (size_t)(GBM + GBN) * GRS + (GBM * 8 + GBN * 8) * 4;
  void pf_init() {
    if (pf) return;
    uint32_t Kmax = std::max({D, F, NH * HD, VD}), FC = std::max(F, CD);  // hybrid: PG / PU also hold DeltaNet qkv / conv out
    size_t n = 0; std::vector<size_t> o; auto sz = [&](size_t b) { o.push_back(n); n += (b + 255) / 256 * 256; };
    sz((size_t)UB * D * 4); sz((size_t)UB * Kmax); sz((size_t)UB * Kmax / 32 * 4); sz((size_t)UB * Kmax / 16 * 4); sz((size_t)UB * std::max(QF, VD) * 4);
    sz((size_t)UB * NKV * HD * 4); sz((size_t)UB * NKV * HD * 4); sz((size_t)UB * std::max(NH * HD, VD) * 4); sz((size_t)UB * FC * 4); sz((size_t)UB * FC * 4); sz((size_t)LOGROWS * NV * 4); sz((size_t)UB * Kmax / 32 * 4);
    sz((size_t)UB * F + (size_t)UB * F / 32 * 8);  // fused gate/up output: x8, xd, x32 for the down GEMM
    sz((size_t)UB * 2 * NVH * 4);  // DeltaNet beta | alpha
    CK(cudaMalloc(&pf, n)); uint64_t b = (uint64_t)pf;
    PX = b + o[0]; PQ8 = b + o[1]; PD8 = b + o[2]; PS16 = b + o[3]; PQ = b + o[4]; PK = b + o[5]; PV = b + o[6]; PATT = b + o[7]; PG = b + o[8]; PU = b + o[9]; PLOG = b + o[10]; PS32 = b + o[11]; PGLU = b + o[12]; PB = b + o[13];
    CK(cudaHostAlloc(&pfl, (size_t)LOGROWS * NV * 4, 0));
    auto gp = [&](const Mat& m) {
      for (int add = 0; add < 2; add++) {
        std::string k = gk(m, add); if (P.count(k)) continue;
        if (!getenv("OURS_GEMM1") && m.type == GGML_Q3_K) {
          reg(k, add ? (const void*)k_gemm_q3k<true, 128, 1> : (const void*)k_gemm_q3k<false, 128, 1>, 256, 2 * q3stage<128>());
          reg(k + "_32", add ? (const void*)k_gemm_q3k<true, 32, 2> : (const void*)k_gemm_q3k<false, 32, 2>, 256, 2 * q3stage<32>());
          continue;
        }
        if (!getenv("OURS_GEMM1") && (m.type == GGML_Q1_0 || m.type == GGML_Q2_0)) {  // 1-2 bit types: k_gemm_lb, 128 / 32 tokens
#define LB(T) if (m.type == T) { if (T == GGML_Q2_0) reg(k, add ? (const void*)k_gemm_lb<T, true, 64, 1> : (const void*)k_gemm_lb<T, false, 64, 1>, 256, 2 * lbstage<T, 64>()); \
                                 else reg(k, add ? (const void*)k_gemm_lb<T, true, 128, 1> : (const void*)k_gemm_lb<T, false, 128, 1>, 256, 2 * lbstage<T, 128>()); \
                                 reg(k + "_32", add ? (const void*)k_gemm_lb<T, true, 32, 2> : (const void*)k_gemm_lb<T, false, 32, 2>, 256, 2 * lbstage<T, 32>()); }
          LB(GGML_Q1_0) LB(GGML_Q2_0)
#undef LB
          continue;
        }
        if (!getenv("OURS_GEMM1") && (m.type == GGML_Q4_K || m.type == GGML_Q6_K)) {  // <= 32 tokens (verify passes, short prompts)
          if (m.type == GGML_Q4_K) reg(k + "_32", add ? (const void*)k_gemm_q4k<true, 32, 2> : (const void*)k_gemm_q4k<false, 32, 2>, 256, 2 * q4stage<32>());
          else reg(k + "_32", add ? (const void*)k_gemm_q6k<true, 32, 2> : (const void*)k_gemm_q6k<false, 32, 2>, 256, 2 * q6stage<32>());
        }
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
#define G1(T) m.type == T ? (add ? (const void*)k_gemm<T, true> : (const void*)k_gemm<T, false>)
        const void* f = G1(GGML_Q6_K) : G1(GGML_Q3_K) : G1(GGML_Q1_0) : G1(GGML_Q2_0) : G1(GGML_Q4_K) : nullptr;  // v1: unpacked int8 + per-16 scales
#undef G1
        reg(k, f, 256, GSMEM);
      }
    };
    for (auto& y : L) {
      if (y.lin) { gp(y.qkv); gp(y.z); gp(y.beta); gp(y.alpha); gp(y.sout); } else { gp(y.q); gp(y.k); gp(y.v); gp(y.o); }
      gp(y.gate); gp(y.up); gp(y.down);
    }
    glu = !getenv("OURS_GEMM1") && !getenv("OURS_NO_GLU") && F % 128 == 0;
    const uint32_t gt = L[0].gate.type;  // fused gate / up: all layers' gate and up of one type with a GLU kernel, down with a v2 GEMM
    for (auto& y : L) glu = glu && y.gate.type == gt && y.up.type == gt && (gt == GGML_Q4_K || gt == GGML_Q1_0 || gt == GGML_Q2_0 || gt == GGML_Q3_K)
                            && (y.down.type == GGML_Q4_K || y.down.type == GGML_Q6_K || y.down.type == gt);
    if (glu && gt != GGML_Q4_K) {
      auto sm = [](size_t a, size_t b) { return std::max(a, b); };
#define LBG(T) if (gt == T) { reg("glu_q4k", (const void*)k_gemm_lb<T, false, 128, 1, true>, 256, sm(2 * lbstage<T, 128>(), GBM * (128 + 8) * 4)); \
                              reg("glu_q4k_32", (const void*)k_gemm_lb<T, false, 32, 2, true>, 256, sm(2 * lbstage<T, 32>(), GBM * (32 + 8) * 4)); }
      LBG(GGML_Q1_0) LBG(GGML_Q2_0)
#undef LBG
      if (gt == GGML_Q3_K) { reg("glu_q4k", (const void*)k_gemm_q3k<false, 128, 1, true>, 256, sm(2 * q3stage<128>(), GBM * (128 + 8) * 4));
                             reg("glu_q4k_32", (const void*)k_gemm_q3k<false, 32, 2, true>, 256, sm(2 * q3stage<32>(), GBM * (32 + 8) * 4)); }
    } else if (glu) {
      if (gbn == 128) reg("glu_q4k", (const void*)k_gemm_q4k<false, 128, 1, true>, 256, 2 * q4stage<128>());
      else reg("glu_q4k", (const void*)k_gemm_q4k<false, 64, 2, true>, 256, 2 * q4stage<64>());
      reg("glu_q4k_32", (const void*)k_gemm_q4k<false, 32, 2, true>, 256, 2 * q4stage<32>());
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
  uint32_t mvrows = 0;  // Qwen3.5 passes of <= mvrows tokens: batched matvecs (one weight read per 8 tokens) instead of GEMMs
  const uint32_t vmvh = getenv("OURS_VMVH") ? atoi(getenv("OURS_VMVH")) : 16;  // measured on Bonsai-27B: <= 16 batched matvecs, more GEMMs
  void gemm(const Mat& m, bool add, uint32_t T, uint64_t out, uint32_t ldo, uint32_t split = 1, uint64_t in = 0) {
    if (T <= mvrows && !in && ldo == m.rows) { mvb(m, add ? 1 : 0, T, out); return; }
    if (!P.count(gk(m, add))) {  // shortcut: formats without a prefill GEMM use batched matvecs (8 tokens per weight pass); slow
      if (in || ldo != m.rows) die("gemm fallback: unsupported input / output layout");
      mvb(m, add ? 1 : 0, T, out); return;
    }
    PC p{}; p.a[0] = m.a0; p.a[1] = m.a1; p.a[2] = m.a2; p.a[3] = PQ8; p.a[4] = PD8; p.a[5] = m.type == GGML_Q4_K && !getenv("OURS_GEMM1") ? PS32 : PS16; p.a[6] = out;
    if (in) { p.a[3] = in; p.a[4] = in + (uint64_t)UB * m.K; p.a[5] = p.a[4] + (uint64_t)UB * m.K / 8; }
    p.u0 = m.rows; p.u1 = T; p.u2 = ldo; p.u3 = m.K;
    const bool v2 = !getenv("OURS_GEMM1"), small = v2 && T <= 32 && P.count(gk(m, add) + "_32");
    const bool lb = v2 && (m.type == GGML_Q1_0 || m.type == GGML_Q2_0 || m.type == GGML_Q3_K);
    uint32_t bn = small ? 32 : lb ? (m.type == GGML_Q2_0 ? 64 : 128) : v2 && (m.type == GGML_Q4_K || m.type == GGML_Q6_K) ? gbn : GBN;
    if (split > 1 && (getenv("OURS_GEMM1") || !add || (m.type != GGML_Q4_K && m.type != GGML_Q6_K && !lb) || (uint64_t)(split - 1) * T * ldo > (uint64_t)UB * F)) split = 1;
    p.a[8] = PG; pend = split - 1;
    dispatch(gk(m, add) + (small ? "_32" : ""), (T + bn - 1) / bn, p, (m.rows + GBM - 1) / GBM, split);
  }
  // GPU state words (and the host mirror). One word goes through a kernel parameter: an async copy reads its pinned source
  // only when the stream reaches it, after later micro-batches have rewritten it (positions of micro-batch 3+ were wrong).
  // Longer runs (prompt tokens) are only written once per position before the prefill's final sync.
  void glu_ffn(const Layer& y, uint32_t T) {  // PGLU = quantized silu(gate x) * (up x), x = PQ8 (ffn_norm applied)
    PC p{}; p.a[0] = y.gate.a0; p.a[1] = y.gate.a1; p.a[2] = y.up.a0; p.a[8] = y.up.a1; p.a[3] = PQ8; p.a[4] = PD8; p.a[5] = PS32; p.a[6] = PGLU;
    p.u0 = F; p.u1 = T; p.u2 = UB * F / 32; p.u3 = y.gate.K;
    const uint32_t bn = T <= 32 ? 32 : y.gate.type == GGML_Q4_K ? gbn : 128;  // kernel names "glu_q4k*" hold the low-bit variants too
    dispatch(T <= 32 ? "glu_q4k_32" : "glu_q4k", (T + bn - 1) / bn, p, F / 64);
  }
  // ---- Speculative decoding (Step 4): T <= VT tokens at positions pos.. in one pass (a prefill micro-batch with
  // 32-token GEMM tiles), greedy pick after each row in vout[0..T). KV rows past what the caller accepts are simply
  // overwritten later. The caller sets the position of what runs next (feed / verify take it explicitly).
  static constexpr uint32_t VT = 32;
  uint32_t* vout = nullptr; uint64_t vout_a = 0;
  void vinit() { if (!vout) { CK(cudaHostAlloc(&vout, VT * 4, cudaHostAllocMapped)); uint32_t* d; CK(cudaHostGetDevicePointer(&d, vout, 0)); vout_a = (uint64_t)d; } }
  const uint32_t* verify(const int32_t* toks, uint32_t T, uint32_t pos) {
    if (T < 1 || T > VT) die("verify: 1..32 tokens");
    pf_init();
    vinit();
    // up to vmv tokens: batched matvecs (each extra token costs ~1.3 ms on Qwen3-4B), more: the tensor-core prefill path (~12.5 ms)
    static const uint32_t vmv = getenv("OURS_VMV") ? atoi(getenv("OURS_VMV")) : 4;
    if (T > vmv || hybrid) {
      mvrows = hybrid && T <= vmvh ? T : 0;
      prefill_ub(toks, T, pos, false, hybrid); quant_rows(PX, out_norm, D, T); gemm(head, false, T, PLOG, NV); mvrows = 0;
    }
    else {
      set_state(1, &pos, 1); set_state(2 + pos, (const uint32_t*)toks, T);
      PC e{}; e.a[0] = embd.a0; e.a[1] = embd.a1; e.a[2] = embd.a2; e.a[3] = PX; e.u0 = 1; e.u2 = D; dispatch("embed", T, e);
      const uint64_t kvl = kvbytes();
      for (uint32_t l = 0; l < NL; l++) {
        const Layer& y = L[l];
        quant_rows(PX, y.attn_norm, D, T); mvb(y.q, 0, T, PQ); mvb(y.k, 0, T, PK); mvb(y.v, 0, T, PV);
        PC r{}; r.a[0] = PQ; r.a[1] = PK; r.a[2] = PV; r.a[3] = y.q_norm; r.a[4] = y.k_norm; r.a[5] = (uint64_t)kv + (2 * y.li) * kvl; r.a[6] = (uint64_t)kv + (2 * y.li + 1) * kvl;
        r.a[8] = rope_a; r.u0 = NCELL; r.u1 = NH; r.u2 = NKV; r.u3 = (neox ? 1 : 0) | (qknorm ? 2 : 0) | cur_slot << 8; r.f0 = eps; r.f1 = rope_mscale;
        dispatch("qk_rope", NH + 2 * NKV, r, T);
        PC a{}; a.a[0] = PQ; a.a[1] = r.a[5]; a.a[2] = r.a[6]; a.a[3] = opart; a.a[4] = mlpart; a.a[5] = PATT; a.u0 = NCELL; a.u1 = NH; a.u2 = NKV; a.u3 = attn_mc | cur_slot << 16;
        dispatch("attn_split", NKV * SMAX, a, T);  // flash-decoding, one grid row per token
        a.a[0] = a.a[1] = a.a[2] = 0; a.u3 = SMAX; dispatch("attn_merge", NH, a, T);
        quant_rows(PATT, 0, NH * HD, T); mvb(y.o, 1, T, PX);
        quant_rows(PX, y.ffn_norm, D, T); mvb(y.gate, 2, T, PG, &y.up);
        quant_rows(PG, 0, F, T); mvb(y.down, 1, T, PX);
      }
      quant_rows(PX, out_norm, D, T); mvb(head, 0, T, PLOG);
    }
    PC am{}; am.a[0] = PLOG; am.a[1] = vout_a; am.u0 = NV; am.u1 = 1; dispatch("argmax", 1, am, T);
    CK(cudaStreamSynchronize(stream));
    return vout;
  }
  // batched matvec over T token columns (k_quant_rows output: PQ8 / PD8 / PS16) -> out [T][rows], in groups of MVB_NC
  void mvb(const Mat& m, int mode, uint32_t T, uint64_t out, const Mat* m2 = nullptr) {
    PC pc{}; bool q6 = m.type == GGML_Q6_K;
    pc.a[0] = m.a0; pc.a[1] = m.a1; pc.a[2] = q6 ? m.a2 : (m2 ? m2->a0 : 0); pc.a[3] = m2 ? m2->a1 : 0;
    if (q6 && m2) pc.u1 = m2->a0 - m.a0;  // back to back (checked by mv())
    pc.u0 = m.rows; pc.u3 = m.rows;
    const std::string k = "b" + key(m.type, m.K, mode);
    for (uint32_t c0 = 0; c0 < T; c0 += MVB_NC) {
      pc.a[4] = PQ8 + (uint64_t)c0 * m.K; pc.a[5] = PD8 + (uint64_t)c0 * m.K / 8; pc.a[8] = PS16 + (uint64_t)c0 * m.K / 4;
      pc.a[6] = out + (uint64_t)c0 * m.rows * 4; pc.u2 = std::min<uint32_t>(MVB_NC, T - c0);
      dispatch(k, (m.rows + P[k].wpb * P[k].rpw - 1) / (P[k].wpb * P[k].rpw), pc);
    }
  }
  const float* verify_logits(uint32_t T) {  // [T][NV] of the last verify pass
    CK(cudaMemcpy(pfl, (void*)PLOG, (size_t)T * NV * 4, cudaMemcpyDeviceToHost)); return pfl;
  }
  // ---- Multi pass (server --parallel): one token of each of T sequences (2 <= T <= NSLOT), each weight read once for all.
  // rows: {token, position, slot} * T (the slots' pages reserved). Per row: GPU argmax in vout[t]; with logits[t], its
  // logits in slot_logits(slot). One CUDA graph per T (prewarm_multi records them; the row table is copied in first).
  std::vector<cudaGraphExec_t> mgexec; uint32_t* rtb = nullptr;  // pinned row-table staging
  float* slotlog = nullptr;  // pinned [NSLOT][NV]: each slot's latest logits row
  const float* slot_logits(uint32_t s) const { return slotlog + (size_t)s * NV; }
  void issue_multi(uint32_t T) {
    PC e{}; e.a[0] = embd.a0; e.a[1] = embd.a1; e.a[2] = embd.a2; e.a[3] = PX; e.u0 = 2; e.u2 = D; dispatch("embed", T, e);
    const uint64_t kvl = kvbytes();
    for (uint32_t l = 0; l < NL; l++) {
      const Layer& y = L[l];
      quant_rows(PX, y.attn_norm, D, T);
      if (y.lin) {  // DeltaNet: one token per row, each row's own slot state (conv / step kernels in their multi form)
        mvb(y.qkv, 0, T, PG); mvb(y.z, 0, T, PQ); mvb(y.beta, 0, T, PB); mvb(y.alpha, 0, T, PB + (uint64_t)UB * NVH * 4);
        PC c{}; c.a[0] = PG; c.a[1] = y.conv_w; c.a[2] = (uint64_t)convst + (uint64_t)y.li * CD * 3 * 4; c.a[3] = PU; c.a[4] = conv_bytes; c.u0 = CD; c.u1 = 1;
        dispatch("gdn_conv_m", (CD + 255) / 256, c, T);
        PC st{}; st.a[0] = PU; st.a[1] = PB; st.a[2] = y.gp; st.a[3] = PQ; st.a[4] = (uint64_t)ssm + (uint64_t)y.li * NVH * 128 * 128 * 4; st.a[5] = PATT;
        st.a[6] = ssm_bytes; st.u0 = T; st.u1 = NKH; st.u2 = UB * NVH; st.f0 = eps;
        dispatch("gdn_step_m", NVH, st, T);
        quant_rows(PATT, 0, VD, T); mvb(y.sout, 1, T, PX);
      } else {
        mvb(y.q, 0, T, PQ); mvb(y.k, 0, T, PK); mvb(y.v, 0, T, PV);
        PC r{}; r.a[0] = PQ; r.a[1] = PK; r.a[2] = PV; r.a[3] = y.q_norm; r.a[4] = y.k_norm; r.a[5] = (uint64_t)kv + (2 * y.li) * kvl; r.a[6] = (uint64_t)kv + (2 * y.li + 1) * kvl;
        r.a[8] = rope_a; r.u0 = NCELL; r.u1 = NH; r.u2 = NKV; r.u3 = (neox ? 1 : 0) | (qknorm ? 2 : 0) | 4; r.f0 = eps; r.f1 = rope_mscale;
        dispatch("qk_rope", NH + 2 * NKV, r, T);
        PC a{}; a.a[0] = PQ; a.a[1] = r.a[5]; a.a[2] = r.a[6]; a.a[3] = opart; a.a[4] = mlpart; a.a[5] = PATT; a.u0 = NCELL; a.u1 = NH; a.u2 = NKV; a.u3 = attn_mc | 1u << 31;
        dispatch("attn_split", NKV * SMAX, a, T);
        a.a[0] = a.a[1] = a.a[2] = 0; a.a[6] = hybrid ? PQ : 0; a.u3 = SMAX; dispatch("attn_merge", NH, a, T);
        quant_rows(PATT, 0, NH * HD, T); mvb(y.o, 1, T, PX);
      }
      quant_rows(PX, y.ffn_norm, D, T); mvb(y.gate, 2, T, PG, &y.up);
      quant_rows(PG, 0, F, T); mvb(y.down, 1, T, PX);
    }
    quant_rows(PX, out_norm, D, T); mvb(head, 0, T, PLOG);
    PC am{}; am.a[0] = PLOG; am.a[1] = vout_a; am.u0 = NV; am.u1 = 1; dispatch("argmax", 1, am, T);
  }
  void prewarm_multi() {  // buffers and the per-T graphs, before any request (no allocation may happen during a capture)
    pf_init(); vinit();
    if (!rtb) CK(cudaHostAlloc(&rtb, RTMAX * 3 * 4, 0));
    mgexec.assign(NSLOT + 1, nullptr);
    if (trace) return;
    for (uint32_t T = 2; T <= NSLOT; T++) {
      CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal)); issue_multi(T);
      cudaGraph_t gr; CK(cudaStreamEndCapture(stream, &gr)); CK(cudaGraphInstantiate(&mgexec[T], gr, 0));
    }
  }
  const uint32_t* multi(const std::vector<uint32_t>& rows, const std::vector<bool>& logits) {
    const uint32_t T = rows.size() / 3; if (T < 2 || T > NSLOT || mgexec.size() <= T) die("multi: 2 .. NSLOT rows (prewarm_multi first)");
    memcpy(rtb, rows.data(), T * 12);
    CK(cudaMemcpyAsync(ptd, rtb, T * 12, cudaMemcpyHostToDevice, stream));
    if (trace) issue_multi(T); else CK(cudaGraphLaunch(mgexec[T], stream));
    for (uint32_t t = 0; t < T; t++)
      if (logits[t]) CK(cudaMemcpyAsync(slotlog + (size_t)rows[3 * t + 2] * NV, (void*)(PLOG + (uint64_t)t * NV * 4), (size_t)NV * 4, cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));
    return vout;
  }
  const float* logits_now() {  // logits of the last decode step or prefill (sampled decoding), into cur_slot's row
    float* o = slotlog + (size_t)cur_slot * NV;
    CK(cudaMemcpyAsync(o, (void*)logits_a, (size_t)NV * 4, cudaMemcpyDeviceToHost, stream)); CK(cudaStreamSynchronize(stream)); return o;
  }
  void set_state(uint32_t word, const uint32_t* w, uint32_t n) {
    memcpy(state + word, w, n * 4);
    if (n == 1) { PC p{}; p.u0 = word; p.u1 = w[0]; dispatch("setw", 1, p); return; }
    CK(cudaMemcpyAsync(dstate + word, state + word, n * 4, cudaMemcpyHostToDevice, stream));
  }
  // Tokens at positions p0..p0+T-1 (T <= UB). last: then the LM head + argmax on the last row, so decode steps() continue
  // from position p0 + T exactly as after feed().
  // DeltaNet conv + recurrence for T tokens: conv input sq [T][CD], beta at sba [ab][NVH] then alpha, z [T][VD], out [T][VD].
  // cv: conv output scratch [T][CD]
  void lin_core(const Layer& y, uint32_t T, uint64_t sq, uint64_t sba, uint32_t ab, uint64_t z, uint64_t out, bool keep, uint64_t cv) {
    PC c{}; c.a[0] = sq; c.a[1] = y.conv_w; c.a[2] = conv_slot() + (uint64_t)y.li * CD * 3 * 4; c.a[3] = cv; c.u0 = CD; c.u1 = T; c.u2 = keep;
    PC st{}; st.a[0] = cv; st.a[1] = sba; st.a[2] = y.gp; st.a[3] = z; st.a[4] = ssm_slot() + (uint64_t)y.li * NVH * 128 * 128 * 4; st.a[5] = out;
    st.u0 = T; st.u1 = NKH; st.u2 = ab * NVH; st.u3 = keep; st.f0 = eps;
    if (T == 1) { dispatch("gdn_conv", (CD + 255) / 256, c); dispatch("gdn_step", NVH, st); return; }  // decode
    dispatch("gdn_conv_b", (CD + 63) / 64, c);
    PC qn{}; qn.a[0] = cv; qn.u0 = CD; qn.f0 = eps; dispatch("gdn_qknorm", 2 * NKH, qn, T);
    dispatch("gdn_step_b", NVH * GDN_BPH, st); dispatch("gdn_norm", NVH, st, T);
  }
  uint8_t* vsave = nullptr;  // Qwen3.5 verify: per DeltaNet layer [VT][CD] conv input, then beta [VT][NVH], alpha [VT][NVH]
  uint64_t vslot(const Layer& y) {
    if (!vsave) CK(cudaMalloc(&vsave, (size_t)NLIN * VT * (CD + 2 * NVH) * 4));
    return (uint64_t)vsave + (uint64_t)y.li * VT * (CD + 2 * NVH) * 4;
  }
  // Qwen3.5 after a verify pass: replay the first n rows (the accepted tokens) of every DeltaNet layer into its state, from
  // the inputs the pass kept. Other models: nothing to do (rejected KV rows are simply overwritten later).
  void commit(uint32_t n) {
    if (!hybrid || !n) return;
    for (const Layer& y : L) if (y.lin) { const uint64_t sq = vslot(y); lin_core(y, n, sq, sq + (uint64_t)VT * CD * 4, VT, PQ, PATT, false, PU); }
    CK(cudaStreamSynchronize(stream));
  }
  // vpass (Qwen3.5 verify pass): DeltaNet states are read, not written; each layer's conv input and beta / alpha go to vsave
  // for commit(). A new sequence (p0 = 0) starts from zero states.
  void prefill_ub(const int32_t* toks, uint32_t T, uint32_t p0, bool last, bool vpass = false) {
    if (hybrid && p0 == 0 && !vpass) zero_state();
    set_state(1, &p0, 1); set_state(2 + p0, (const uint32_t*)toks, T);
    PC e{}; e.a[0] = embd.a0; e.a[1] = embd.a1; e.a[2] = embd.a2; e.a[3] = PX; e.u0 = 1; e.u2 = D; dispatch("embed", T, e);
    const uint64_t kvl = kvbytes();
    for (uint32_t l = 0; l < NL; l++) {
      const Layer& y = L[l];
      quant_rows(PX, y.attn_norm, D, T);
      if (y.lin) {  // DeltaNet over the micro-batch: projections, conv, the recurrence token by token in one launch per layer
        const uint64_t sq = vpass ? vslot(y) : PG, sba = vpass ? sq + (uint64_t)VT * CD * 4 : PB, ab = vpass ? VT : UB;
        gemm(y.qkv, false, T, sq, CD); gemm(y.z, false, T, PQ, VD); gemm(y.beta, false, T, sba, NVH); gemm(y.alpha, false, T, sba + (uint64_t)ab * NVH * 4, NVH);
        lin_core(y, T, sq, sba, ab, PQ, PATT, vpass, PU);
        quant_rows(PATT, 0, VD, T); gemm(y.sout, true, T, PX, D, ksplit);
      } else {
      gemm(y.q, false, T, PQ, QF); gemm(y.k, false, T, PK, NKV * HD); gemm(y.v, false, T, PV, NKV * HD);
      PC r{}; r.a[0] = PQ; r.a[1] = PK; r.a[2] = PV; r.a[3] = y.q_norm; r.a[4] = y.k_norm; r.a[5] = (uint64_t)kv + (2 * y.li) * kvl; r.a[6] = (uint64_t)kv + (2 * y.li + 1) * kvl;
      r.a[8] = rope_a; r.u0 = NCELL; r.u1 = NH; r.u2 = NKV; r.u3 = (neox ? 1 : 0) | (qknorm ? 2 : 0) | cur_slot << 8; r.f0 = eps; r.f1 = rope_mscale;
      dispatch("qk_rope", NH + 2 * NKV, r, T);
      if (!P.count("attn_prefill") || mvrows || getenv("OURS_PF_DECATT")) {  // decode attention over VMAX-row chunks (short Qwen3.5 pieces / verify; debugging)
        for (uint32_t c0 = 0; c0 < T; c0 += VMAX) {
          uint32_t rows = std::min(VMAX, T - c0);
          PC a{}; a.a[0] = PQ + (uint64_t)c0 * QF * 4; a.a[1] = r.a[5]; a.a[2] = r.a[6]; a.a[3] = opart; a.a[4] = mlpart;
          a.a[5] = PATT + (uint64_t)c0 * NH * HD * 4; a.a[8] = c0; a.u0 = NCELL; a.u1 = NH; a.u2 = NKV; a.u3 = attn_mc | cur_slot << 16;
          dispatch("attn_split", NKV * SMAX, a, rows);
          a.a[0] = a.a[1] = a.a[2] = 0; a.a[6] = hybrid ? PQ + (uint64_t)c0 * QF * 4 : 0;  // gated: the q buffer
          a.u3 = SMAX; dispatch("attn_merge", NH, a, rows);  // a0 = 0: no int8 copy (quant_rows below)
        }
      } else {
        PC a{}; a.a[0] = PQ; a.a[1] = r.a[5]; a.a[2] = r.a[6]; a.a[4] = cur_slot; a.a[5] = PATT; a.u0 = NCELL; a.u1 = NH; a.u2 = NKV; a.u3 = T;
        dispatch("attn_prefill", NKV, a, (T + pfrows - 1) / pfrows);
      }
      quant_rows(PATT, 0, NH * HD, T); gemm(y.o, true, T, PX, D, ksplit);
      }
      quant_rows(PX, y.ffn_norm, D, T);
      if (T <= mvrows) { mvb(y.gate, 2, T, PG, &y.up); quant_rows(PG, 0, F, T); gemm(y.down, true, T, PX, D); }
      else if (glu) { glu_ffn(y, T); gemm(y.down, true, T, PX, D, l + 1 < NL ? ksplit : 1, PGLU); }  // the last layer's sum has no quant_rows after it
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
    for (uint32_t c = 0; c < n; c += UB) {
      const uint32_t T = std::min(UB, n - c); mvrows = hybrid && T <= vmvh ? T : 0;  // short pieces (a chat turn's tail)
      prefill_ub(toks + c, T, p0 + c, last && c + UB >= n); mvrows = 0;
    }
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
    if (cudaError_t err = cudaLaunchKernelExC(&cfg, k.f, args); err != cudaSuccess)
      die((n + " (" + std::to_string(groups) + " x " + std::to_string(gy) + " x " + std::to_string(gz) + ", smem " + std::to_string(k.smem) + "): " + cudaGetErrorString(err)).c_str());
    if (trace) { fprintf(stderr, "%s (%u x %u) ...", n.c_str(), groups, gy); CK(cudaStreamSynchronize(stream)); fprintf(stderr, " ok\n"); }
  }
  void quant(uint64_t in, uint64_t normw, uint32_t K, uint32_t rows = 1) {  // -> x8 / xd / xs (normw = 0: no norm)
    if (K % 32) die("k_quant: K must be a multiple of 32");
    PC p{}; p.a[0] = x8; p.a[1] = xd; p.a[2] = xs; p.a[4] = in; p.a[5] = normw; p.u0 = K; p.f0 = eps; dispatch("quant", (K / 32 + 7) / 8, p, rows);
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
    const uint32_t keep = cur_slot; gexecs.assign(NSLOT, nullptr);
    for (cur_slot = 0; cur_slot < NSLOT; cur_slot++) {  // one decode graph per slot: its slot index / state bases are baked in
      CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      issue(readback);
      cudaGraph_t gr; CK(cudaStreamEndCapture(stream, &gr));
      CK(cudaGraphInstantiate(&gexecs[cur_slot], gr, 0));
    }
    cur_slot = keep;
  }
  void issue(bool readback) {
    PC e{}; e.a[0] = embd.a0; e.a[1] = embd.a1; e.a[2] = embd.a2; e.a[3] = x; e.u2 = D; dispatch("embed", 1, e);
    const uint64_t kvl = kvbytes();
    for (uint32_t l = 0; l < NL; l++) {
      const Layer& y = L[l];
      if (y.lin) {
        quant(x, y.attn_norm, D); mv(y.qkv, 0, lqkv); mv(y.z, 0, lz); mv(y.beta, 0, lba); mv(y.alpha, 0, lba + NVH * 4);
        lin_core(y, 1, lqkv, lba, 1, lz, lout, false, lconv);
        quant(lout, 0, VD); mv(y.sout, 1, x);
        quant(x, y.ffn_norm, D); mv(y.gate, 2, ffn, &y.up);
        quant(ffn, 0, F); mv(y.down, 1, x);
        continue;
      }
      quant(x, y.attn_norm, D); mv(y.q, 0, q); mv(y.k, 0, k); mv(y.v, 0, v);
      PC r{}; r.a[0] = q; r.a[1] = k; r.a[2] = v; r.a[3] = y.q_norm; r.a[4] = y.k_norm; r.a[5] = (uint64_t)kv + (2 * y.li) * kvl; r.a[6] = (uint64_t)kv + (2 * y.li + 1) * kvl;
      r.a[8] = rope_a; r.u0 = NCELL; r.u1 = NH; r.u2 = NKV; r.u3 = (neox ? 1 : 0) | (qknorm ? 2 : 0) | cur_slot << 8; r.f0 = eps; r.f1 = rope_mscale;
      dispatch("qk_rope", NH + 2 * NKV, r);
      PC a{}; a.a[0] = q; a.a[1] = r.a[5]; a.a[2] = r.a[6]; a.a[3] = opart; a.a[4] = mlpart; a.a[5] = att; a.u0 = NCELL; a.u1 = NH; a.u2 = NKV; a.u3 = attn_mc | cur_slot << 16;
      dispatch("attn_split", NKV * SMAX, a);
      PC mg = a; mg.a[0] = x8; mg.a[1] = xd; mg.a[2] = xs; mg.a[6] = hybrid ? q : 0; mg.u3 = SMAX; dispatch("attn_merge", NH, mg);
      mv(y.o, 1, x);  // input quantized by attn_merge
      quant(x, y.ffn_norm, D); mv(y.gate, 2, ffn, &y.up);
      quant(ffn, 0, F); mv(y.down, 1, x);
    }
    quant(x, out_norm, D); mv(head, 0, logits_a);
    PC am{}; am.a[0] = logits_a; am.a[2] = hstate_a; am.u0 = NV; dispatch("argmax", 1, am);
    if (readback) CK(cudaMemcpyAsync(logits_h, (void*)logits_a, (size_t)NV * 4, cudaMemcpyDeviceToHost, stream));
  }
  void steps(uint32_t n) {
    for (uint32_t i = 0; i < n; i++) if (trace) issue(rb_); else CK(cudaGraphLaunch(gexecs[cur_slot], stream));
    CK(cudaStreamSynchronize(stream));
  }
  // Qwen3.5 prompt-cache checkpoints: the DeltaNet states (recurrence + conv) to / from pinned host memory (~150 MB, ~6 ms)
  // (cur_slot's)
  void save_state(uint8_t* host) { CK(cudaMemcpyAsync(host, (void*)ssm_slot(), ssm_bytes, cudaMemcpyDeviceToHost, stream)); CK(cudaMemcpyAsync(host + ssm_bytes, (void*)conv_slot(), conv_bytes, cudaMemcpyDeviceToHost, stream)); CK(cudaStreamSynchronize(stream)); }
  void load_state(const uint8_t* host) { CK(cudaMemcpyAsync((void*)ssm_slot(), host, ssm_bytes, cudaMemcpyHostToDevice, stream)); CK(cudaMemcpyAsync((void*)conv_slot(), host + ssm_bytes, conv_bytes, cudaMemcpyHostToDevice, stream)); }
  void zero_state() { CK(cudaMemsetAsync((void*)ssm_slot(), 0, ssm_bytes, stream)); CK(cudaMemsetAsync((void*)conv_slot(), 0, conv_bytes, stream)); }  // a new sequence
  void feed(uint32_t token, uint32_t pos) {  // sets token and position on the GPU, then one decode step
    if (hybrid && pos == 0) zero_state();  // a new sequence
    state[0] = token; state[1] = pos; state[2 + pos] = token;
    CK(cudaMemcpyAsync(dstate, state, 8, cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(dstate + 2 + pos, state + 2 + pos, 4, cudaMemcpyHostToDevice, stream));
    steps(1);
  }
};

// Top-k / top-p / temperature sampling over a logits row (host side).
// llama.cpp's order: top-k, then top-p and min-p on the temperature-1 distribution, then the temperature on what is left.
struct Sampler {
  float temp = 0, top_p = 1, min_p = 0; uint32_t top_k = 0; std::mt19937_64 rng;
  std::vector<std::pair<double, int32_t>> cand;  // (probability, token) of the kept set, highest first
  Sampler(float t, float p, uint32_t k, uint64_t seed, float mp = 0) : temp(t), top_p(p), min_p(mp), top_k(k), rng(seed) {}
  void dist(const float* lo, uint32_t nv) {
    cand.clear(); float mx = -1e30f;
    for (uint32_t v = 0; v < nv; v++) mx = std::max(mx, lo[v]);
    const float cut = 30.0f * std::max(1.0f, temp);  // the rest is < e^-30 of the top token, before and after the temperature
    for (uint32_t v = 0; v < nv; v++) if (lo[v] > mx - cut) cand.push_back({lo[v] - mx, (int32_t)v});
    uint32_t k = top_k ? std::min<uint32_t>(top_k, cand.size()) : cand.size();
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(), [](auto& a, auto& b) { return a.first > b.first; }); cand.resize(k);
    if (top_p < 1) {
      double z = 0; for (auto& c : cand) z += exp(c.first);
      double acc = 0; size_t keep = cand.size();
      for (size_t i = 0; i < cand.size(); i++) { acc += exp(cand[i].first) / z; if (acc >= top_p) { keep = i + 1; break; } }
      cand.resize(keep);
    }
    if (min_p > 0) { const double lm = log(min_p); size_t keep = 1; while (keep < cand.size() && cand[keep].first >= lm) keep++; cand.resize(keep); }
    double z = 0; for (auto& c : cand) z += c.first = exp(c.first / temp);
    for (auto& c : cand) c.first /= z;
  }
  double uni() { return std::uniform_real_distribution<double>(0, 1)(rng); }
  double prob(int32_t x) const { for (auto& c : cand) if (c.second == x) return c.first; return 0; }
  int32_t draw(int32_t excl = -1) {  // from the kept set, excluding excl (renormalized)
    double z = 0; for (auto& c : cand) if (c.second != excl) z += c.first;
    double r = uni() * z, a = 0; int32_t last = cand[0].second;
    for (auto& c : cand) if (c.second != excl) { a += c.first; last = c.second; if (r <= a) return c.second; }
    return last;
  }
};

// (Ported from 6400LLMaxxing.) GPU access for generations. Direct (the tools): every call runs at once. Threaded (the server, up to NSLOT generations
// at once): one worker thread owns the GPU. It runs exclusive jobs (prefill micro-batches, verify passes) one at a time,
// and merges the plain decode steps of all generating slots into one multi-slot pass (each weight read once for all).
struct Sched {
  Engine& e; bool threaded = false;
  std::mutex m; std::condition_variable cv;
  struct Job { uint32_t slot; const std::function<void()>* f; bool done = false; };
  struct Row { uint32_t slot; int32_t tok; uint32_t pos; bool logits; int32_t out = -1; bool done = false; };
  std::deque<Job*> jobs; std::vector<Row*> rows;
  std::vector<char> busy, dec; std::vector<double> lastuse; uint32_t nbusy = 0, ndec = 0;  // dec: in its decode loop
  std::vector<uint64_t> ticket; uint64_t tickets = 0;  // arrival order of the slots' generations: their jobs run oldest first
  std::function<void(uint32_t)> drop;  // forget slot s's cached history (its pages are being taken)
  std::function<uint32_t(uint32_t, const std::vector<int32_t>&)> cached;  // tokens of a prompt that slot s has cached
  std::vector<uint32_t> trimto;  // pending page trims of slots that ended (applied by the GPU thread while the slot is idle)
  explicit Sched(Engine& en) : e(en), busy(en.NSLOT, 0), dec(en.NSLOT, 0), lastuse(en.NSLOT, 0), ticket(en.NSLOT, 0), trimto(en.NSLOT, UINT32_MAX) {}
  // A generation ended (or stopped early): its pages past npos may go back to the pool. Not a job (it would wait behind
  // another slot's long prompt): the GPU thread applies it before its next job and before evicting anything.
  void trim(uint32_t s, uint32_t npos) {
    if (!threaded) { e.release(s, npos); return; }
    std::lock_guard<std::mutex> lk(m); trimto[s] = npos; cv.notify_all();
  }

  void start() { threaded = true; std::thread([this] { worker(); }).detach(); }
  // Runs f with the GPU to itself, as slot s.
  // poll: called on the caller's thread about 10 times a second while the job waits or runs (live progress to a client;
  // the GPU thread never writes to a socket)
  void excl(uint32_t s, const std::function<void()>& f, const std::function<void()>* poll = nullptr) {
    if (!threaded) { e.cur_slot = s; f(); return; }
    Job j{s, &f}; std::unique_lock<std::mutex> lk(m);
    if (dec[s]) ndec--;  // the batched steps don't wait for this slot meanwhile
    jobs.push_back(&j); cv.notify_all();
    if (poll) while (!cv.wait_for(lk, std::chrono::milliseconds(100), [&] { return j.done; })) { lk.unlock(); (*poll)(); lk.lock(); }
    else cv.wait(lk, [&] { return j.done; });
    if (dec[s]) ndec++;
  }
  // Pages for positions < npos of slot s; when the pool is short, those of idle slots (least recently used first) are
  // taken. GPU thread only. false: no room (past the context, or the pool is held by running generations).
  bool reserve(uint32_t s, uint32_t npos) {
    if ((npos + Engine::PAGE - 1) / Engine::PAGE > e.NPMAX) return false;
    if (!e.reserve(s, npos)) { std::unique_lock<std::mutex> lk(m); apply_trims(lk); }
    while (!e.reserve(s, npos)) {
      std::lock_guard<std::mutex> lk(m); int v = -1;
      for (uint32_t i = 0; i < e.NSLOT; i++) if (i != s && !busy[i] && !e.spg[i].empty() && (v < 0 || lastuse[i] < lastuse[v])) v = i;
      if (v < 0) return false;
      if (drop) drop(v);
      e.release(v, 0);
    }
    return true;
  }
  // One decode step of slot s: token tok at position pos. Returns the greedy pick, or with logits 0 and the logits at
  // e.slot_logits(s); -1: no KV room left.
  int32_t step(uint32_t s, int32_t tok, uint32_t pos, bool logits) {
    if (!threaded) { Row r{s, tok, pos, logits}; std::vector<Row*> b{&r}; run(b); return r.out; }
    Row r{s, tok, pos, logits}; std::unique_lock<std::mutex> lk(m);
    rows.push_back(&r); cv.notify_all();
    cv.wait(lk, [&] { return r.done; });
    return r.out;
  }
  // A new generation: waits for an idle slot; takes the one with the longest cached prefix of the prompt, else the one
  // used longest ago.
  uint32_t acquire(const std::vector<int32_t>& prompt) {
    std::unique_lock<std::mutex> lk(m);
    cv.wait(lk, [&] { return nbusy < e.NSLOT; });
    int best = -1; uint32_t bl = 0;
    for (uint32_t i = 0; i < e.NSLOT; i++) if (!busy[i]) {
      uint32_t c = cached ? cached(i, prompt) : 0;
      if (best < 0 || c > bl || (c == bl && lastuse[i] < lastuse[best])) { best = i; bl = c; }
    }
    busy[best] = 1; nbusy++; ticket[best] = ++tickets; trimto[best] = UINT32_MAX;  // its first job trims to the reused prefix itself
    return best;
  }
  void release(uint32_t s) {
    std::lock_guard<std::mutex> lk(m);
    if (dec[s]) { dec[s] = 0; ndec--; }
    busy[s] = 0; nbusy--; lastuse[s] = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); cv.notify_all();
  }
  void mark_decoding(uint32_t s) { std::lock_guard<std::mutex> lk(m); dec[s] = 1; }  // from inside s's job: excl counts it in ndec at the job's end
  void decoding(uint32_t s, bool on) { std::lock_guard<std::mutex> lk(m); if (dec[s] != on) { dec[s] = on; if (on) ndec++; else ndec--; } cv.notify_all(); }
  bool solo() { std::lock_guard<std::mutex> lk(m); return nbusy <= 1; }
  bool others_decoding(uint32_t s) { std::lock_guard<std::mutex> lk(m); for (uint32_t i = 0; i < e.NSLOT; i++) if (i != s && dec[i]) return true; return false; }
  // From inside a job (GPU thread): decode steps of the generating slots for about `share` seconds (at least one), so a
  // long job does not stall them. The caller's slot must be set again after (e.cur_slot).
  // Also runs queued jobs of decoding slots (their verify / Qwen3.5 commit / draft passes: short), so a generation that
  // drafts does not stall behind another slot's long prompt.
  void yield(double share) {
    if (!threaded) return;
    std::unique_lock<std::mutex> lk(m);
    auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(std::max(share, 0.02));
    for (;;) {
      run_dec_jobs(lk);
      if (!ndec) break;
      if (!cv.wait_until(lk, end, [&] { return !rows.empty() || !ndec || dec_job(); })) break;  // (waiting frees m)
      if (!rows.empty()) steps_now(lk);
    }
  }
  // Waits until some generation ends (its pages may be free then).
  void wait_release() { std::unique_lock<std::mutex> lk(m); uint32_t n0 = nbusy; cv.wait_for(lk, std::chrono::milliseconds(200), [&] { return nbusy < n0; }); }

 private:
  bool dec_job() { for (Job* j : jobs) if (dec[j->slot]) return true; return false; }
  void run_dec_jobs(std::unique_lock<std::mutex>& lk) {  // GPU thread, m held
    for (;;) {
      auto it = std::find_if(jobs.begin(), jobs.end(), [&](Job* j) { return dec[j->slot]; });
      if (it == jobs.end()) return;
      Job* j = *it; jobs.erase(it);
      lk.unlock(); e.cur_slot = j->slot; (*j->f)(); lk.lock();
      j->done = true; cv.notify_all();
    }
  }
  void apply_trims(std::unique_lock<std::mutex>& lk) {  // GPU thread, m held: idle slots' pending trims
    for (uint32_t s = 0; s < e.NSLOT; s++) if (trimto[s] != UINT32_MAX && !busy[s]) { const uint32_t n = trimto[s]; trimto[s] = UINT32_MAX; lk.unlock(); e.release(s, n); lk.lock(); }
  }
  void worker() {
    std::unique_lock<std::mutex> lk(m);
    for (;;) {
      cv.wait(lk, [&] { return !jobs.empty() || !rows.empty(); });
      apply_trims(lk);
      steps_now(lk);
      if (!jobs.empty()) {
        // the oldest generation's job first: prompts are taken one after another (first tokens come in arrival order)
        auto it = std::min_element(jobs.begin(), jobs.end(), [&](Job* a, Job* b) { return ticket[a->slot] < ticket[b->slot]; });
        Job* j = *it; jobs.erase(it);
        lk.unlock(); e.cur_slot = j->slot; (*j->f)(); lk.lock();
        j->done = true; cv.notify_all();
      }
    }
  }
  void steps_now(std::unique_lock<std::mutex>& lk) {  // GPU thread, m held: the pending decode steps as one pass
    // the other generating slots' next steps are usually a moment away: wait (briefly) so they share the pass
    if (!rows.empty() && rows.size() < ndec) cv.wait_for(lk, std::chrono::milliseconds(3), [&] { return rows.size() >= ndec; });
    if (rows.empty()) return;
    std::vector<Row*> b; b.swap(rows);
    lk.unlock(); run(b); lk.lock();
    for (Row* r : b) r->done = true;
    cv.notify_all();
  }
  void run(std::vector<Row*>& b) {  // GPU thread: one row alone takes the decode path (its own tuned kernels)
    std::vector<Row*> ok;
    for (Row* r : b) { if (reserve(r->slot, r->pos + 1)) ok.push_back(r); else r->out = -1; }
    if (ok.size() == 1) {
      Row* r = ok[0]; e.cur_slot = r->slot; e.feed(r->tok, r->pos);
      if (r->logits) { e.logits_now(); r->out = 0; } else r->out = e.state[0];
    } else if (ok.size() > 1) {
      std::vector<uint32_t> t; std::vector<bool> lg;
      for (Row* r : ok) { t.insert(t.end(), {(uint32_t)r->tok, r->pos, r->slot}); lg.push_back(r->logits); }
      const uint32_t* o = e.multi(t, lg);
      for (size_t i = 0; i < ok.size(); i++) ok[i]->out = ok[i]->logits ? 0 : (int32_t)o[i];
    }
  }
};

// Generation with speculative decoding (Step 4, ported from 6400LLMaxxing). spec 0: plain; 1: n-gram prompt lookup;
// 2: draft model; 3: n-gram when it matches, else draft model. Keeps the token history between calls (prompt cache).
// OURS_DRAFT = max draft tokens (default 7).
struct Generator {
  Engine& e; Engine* dm = nullptr; uint32_t spec, kmax, nmin, nmax = 4;
  std::vector<int32_t> h;  // tokens; KV of positions < kvn is valid
  uint32_t kvn = 0, dpos = 0;  // dpos: draft model's valid KV positions
  // Qwen3.5: the recurrent state exists only for the whole history, so a prompt that matches it only up to c (a chat's next
  // turn: the template renders the last prompt's generation header differently) would start over. Each prefill saves the
  // state CKBACK tokens before the prompt's end; the next prompt restores it when it matches at least that far.
  static constexpr uint32_t CKBACK = 16;
  uint8_t* ck = nullptr; uint32_t ckpos = 0;  // ckpos 0: no checkpoint
  bool lazy_draft = false;  // server: the draft model catches up on its first draft, after the first token is out
  double alpha[8] = {0, 0.6, 0.4, 0.5, 0.6, 0.6, 0.6, 0.6}, cost[Engine::VT + 1] = {0}, dcost = 0;
  struct Stats { uint32_t made = 0, steps = 0, vsteps = 0, drafted = 0, accepted = 0, cached = 0; double prefill_s = 0, decode_s = 0; bool oom = false, cancelled = false; };
  Sched* S; std::unique_ptr<Sched> own; uint32_t slot = 0;  // GPU access (server: shared by the slots' generators); this one's slot
  // Live view of the running generation (server: timings on every chunk, prompt progress). live / pt0 / dt0 are written
  // and read on the request's thread; pdone (positions read so far) by the GPU thread too.
  Stats live; double pt0 = 0, dt0 = 0; std::atomic<uint32_t> pdone{0};

  Generator(Engine& en, uint32_t sp, const char* draft_model, Sched* sch = nullptr, uint32_t sl = 0) : e(en), spec(sp), S(sch), slot(sl) {
    if (!S) { own.reset(new Sched(e)); S = own.get(); }
    if (e.hybrid) CK(cudaHostAlloc(&ck, e.ssm_bytes + e.conv_bytes, 0));  // pinning ~150 MB takes ~0.1 s: once, at start
    kmax = std::min<uint32_t>(getenv("OURS_DRAFT") ? atoi(getenv("OURS_DRAFT")) : Engine::VT - 1, Engine::VT - 1);
    nmin = getenv("OURS_NGRAM_MIN") ? atoi(getenv("OURS_NGRAM_MIN")) : 2;
    if (spec >= 2) {
      if (!draft_model) die("spec 2/3 need a draft model (OURS_DRAFT_MODEL)");
      dm = new Engine; dm->load(draft_model, e.maxctx); dm->pipelines(); dm->record();
      if (dm->hybrid) die("a Qwen3.5 draft model is not supported (its recurrent state cannot roll back)");
      if (dm->NV != e.NV) fprintf(stderr, "note: draft vocab %u, target %u\n", dm->NV, e.NV);
    }
  }
  // Draft = the tokens that followed the most recent earlier occurrence of the longest matching suffix (n = nmax..nmin).
  int lookup(std::vector<int32_t>& d, uint32_t k) {
    d.clear();
    for (int n = nmax; n >= (int)nmin; n--) {
      if (h.size() < (size_t)n + 1) continue;
      const int32_t* suf = &h[h.size() - n];
      for (int i = (int)h.size() - n - 1; i >= 0; i--)
        if (std::equal(suf, suf + n, &h[i])) { size_t st = i + n; d.assign(h.begin() + st, h.begin() + std::min(h.size(), st + k)); return n; }
    }
    return 0;
  }
  // Adaptive draft length: alpha[src] = running chance that a draft token is accepted given the ones before it were
  // (src 2..4: n-gram match length, 1: draft model); cost[T] = running wall time of a verify pass over T tokens,
  // dcost = per draft-model token. Pick the length with the best expected tokens per second (0 = plain decode step).
  uint32_t pick(int src, uint32_t avail, double per, double* rate = nullptr) {
    if (rate) *rate = cost[1] ? 1.0 / cost[1] : 0;
    if (!cost[1]) return std::min(avail, 1u);
    uint32_t best = 0; double bestr = 1.0 / cost[1], ex = 0, a = 1;
    for (uint32_t k = 1; k <= avail; k++) {
      a *= alpha[src]; ex += a;
      double c = (cost[k + 1] ? cost[k + 1] : cost[1] * (1 + 0.15 * k)) + per * k;
      if ((1 + ex) / c > bestr) { bestr = (1 + ex) / c; best = k; }
    }
    if (rate) *rate = bestr;
    return best;
  }
  static void ema(double& v, double x, double w) { v = v ? v + w * (x - v) : x; }
  // Draft model: catch up on h[dpos..pos] (accepted tokens it has not seen, then the current token), then k greedy tokens.
  void draft(std::vector<int32_t>& d, uint32_t pos, uint32_t k) {
    double t0 = now(); uint32_t m = pos + 1 - dpos; int32_t d1;
    if (m == 1) { dm->feed(h[pos], pos); d1 = dm->state[0]; }
    else if (m <= Engine::VT) d1 = dm->verify(&h[dpos], m, dpos)[m - 1];
    else { dm->prefill(&h[dpos], m, dpos); d1 = dm->state[0]; }
    d.assign(1, d1);
    if (k > 1) { dm->feed(d1, pos + 1); if (k > 2) dm->steps(k - 2); for (uint32_t i = 2; i <= k; i++) d.push_back(dm->state[2 + pos + i]); }
    dpos = pos + k;  // it has now seen h[..pos] and d1..d(k-1)
    if (m <= Engine::VT) ema(dcost, (now() - t0) / k, 0.2);  // a long catch-up is a one-off, not a per-token cost
  }
  // One pass per draft length before the first generation (KV rows written past the history are rewritten before use).
  void calibrate(int32_t tok, uint32_t pos, int reps = 2) {
    std::vector<int32_t> cal(Engine::VT, tok);
    for (int r = 0; r < reps; r++) {
      double t1 = now(); e.feed(tok, pos); cost[1] = now() - t1;
      for (uint32_t T = 2; T <= kmax + 1; T++) { t1 = now(); e.verify(cal.data(), T, pos); cost[T] = now() - t1; }
      if (dm) { t1 = now(); dm->feed(tok, pos); dm->steps(3); dcost = (now() - t1) / 4; }
    }
  }
  // Tokens of prompt whose KV (and, Qwen3.5, recurrent state: the whole history or the checkpoint) this generator holds.
  uint32_t cached(const std::vector<int32_t>& prompt) const {
    uint32_t np = prompt.size(), c = 0; while (c < kvn && c + 1 < np && c < h.size() && h[c] == prompt[c]) c++;
    if (!e.hybrid || c == kvn) return c;
    return ckpos && ckpos <= c ? ckpos : 0;
  }
  void forget() { h.clear(); kvn = dpos = 0; ckpos = 0; }  // its pages were taken (server)
  // Generates up to n tokens after prompt; emit(token) gets each one (false: stop after it). Greedy, or sampled with sp.
  // Sampled speculation: drafts are deterministic proposals, so draft token x is accepted with probability p(x), and on
  // rejection the token is drawn from p without x: exactly p's distribution. reuse false: the whole prompt is processed
  // again (llama-server's cache_prompt false). cancel: checked before each prompt piece (the client went away).
  // Server (Sched threaded): GPU work runs in S->excl jobs on the worker thread; shared buffers (state[0], vout, the
  // verify logits) are read inside the job; every Engine call syncs its stream before returning.
  // poll: called about 10 times a second on this thread while the prompt is read (see Sched::excl)
  template <class Emit> Stats generate(const std::vector<int32_t>& prompt, uint32_t n, Emit emit, Sampler* sp = nullptr, bool reuse = true,
                                       const std::function<bool()>* cancel = nullptr, const std::function<void()>* poll = nullptr) {
    live = Stats(); Stats& st = live; uint32_t np = prompt.size();
    if (!np || np + n + Engine::VT > e.maxctx) die("prompt empty or longer than the context");
    uint32_t c = reuse ? cached(prompt) : 0;
    const bool restore = e.hybrid && c && c < kvn;  // back to the checkpoint (c == ckpos)
    if (c < ckpos) ckpos = 0;  // no longer a prefix of this prompt
    if (getenv("OURS_CACHEDBG")) fprintf(stderr, "cache: slot %u, prompt %u, history %zu, kv %u, reuse %u%s\n", slot, np, h.size(), kvn, c, restore ? " (checkpoint)" : "");
    st.cached = c; h.assign(prompt.begin(), prompt.end()); kvn = c; pdone = c; pt0 = now(); dt0 = 0;
    // Qwen3.5: calibration's decode step writes the recurrent state, so it runs first, at position 0 (the prefill then starts over)
    if (spec && !cost[1] && e.hybrid) {
      S->excl(slot, [&] { e.cur_slot = slot; if (S->reserve(slot, Engine::VT + 1)) calibrate(prompt[0], 0); });
      c = 0; st.cached = 0; kvn = 0; ckpos = 0;
    }
    auto draw = [&](const float* lo) { sp->dist(lo, e.NV); return sp->draw(); };
    // The prompt in pieces, one GPU job (prompts are taken in arrival order); other slots' decode steps run between pieces.
    // Pieces are cut at the checkpoint (np - CKBACK), which is saved inside the job. Pool full: wait for others to end.
    const uint32_t cp = e.hybrid && np > CKBACK ? np - CKBACK : 0;
    double tp = now(); int32_t tok = 0; bool first = true;
    for (uint32_t c0 = c; c0 < np;) {
      bool room = true;
      S->excl(slot, [&] {
        e.cur_slot = slot;
        if (first) {
          first = false;
          e.release(slot, c0);  // pages past the reused prefix (an earlier, longer sequence) go back to the pool
          // the window now if free pages allow (no eviction; at most one user's share, so a request without max_tokens does
          // not take the whole pool), else piece by piece below
          e.reserve(slot, std::min({np + n + Engine::VT, std::max(np + Engine::VT, e.maxctx / e.NSLOT), e.maxctx}));
          if (restore) e.load_state(ck);
        }
        while (c0 < np) {
          if (cancel && (*cancel)()) { st.cancelled = true; return; }
          uint32_t T = std::min(S->others_decoding(slot) ? 128u : Engine::UB, np - c0);
          if (cp > c0 && c0 + T > cp) T = cp - c0;
          const bool last = c0 + T >= np;
          if (!(room = S->reserve(slot, c0 + T))) return;
          double t1 = now(); e.cur_slot = slot; e.prefill(h.data() + c0, T, c0, last);
          if (last) { if (sp) e.logits_now(); else tok = e.state[0]; S->mark_decoding(slot); }  // decoding from here: in the job, so a
                                                                                                 // job queued behind this one sees it
          c0 += T; kvn = c0; pdone = c0;
          if (cp && c0 == cp) { e.save_state(ck); ckpos = cp; }
          if (c0 < np) S->yield(0.5 * (now() - t1));  // generating slots get a third of the GPU meanwhile
        }
      }, poll);
      if (st.cancelled) { st.prefill_s = now() - tp; S->trim(slot, kvn + 1); return st; }
      if (!room) {
        if (S->others_decoding(slot)) { S->wait_release(); continue; }
        st.oom = true; st.prefill_s = now() - tp; S->trim(slot, kvn + 1); return st;
      }
    }
    if (dm) { dpos = std::min(dpos, c); if (!lazy_draft) { S->excl(slot, [&] { dm->prefill(h.data() + dpos, np - dpos, dpos, false); }); dpos = np; } }
    st.prefill_s = now() - tp;
    if (sp) tok = draw(e.slot_logits(slot));
    uint32_t pos = np;
    if (spec && !cost[1]) S->excl(slot, [&] { e.cur_slot = slot; if (S->reserve(slot, pos + kmax + 1)) calibrate(tok, pos); });
    std::vector<int32_t> d, in; std::vector<uint32_t> vo;
    S->decoding(slot, true);
    double t = now(); bool go = true; dt0 = t;
    while (go && st.made < n) {
      h.push_back(tok); st.made++; kvn = pos;  // h[pos] = tok
      if (!emit(tok) || st.made >= n) break;
      uint32_t avail = std::min(kmax, n - st.made); int src = 0;
      const bool alone = S->solo();  // drafts only while this is the only generation: with others, steps share one batched pass
      double rn = 0, rd = 0; uint32_t kn = 0, kd = 0;
      if (alone && (spec == 1 || spec == 3)) { src = lookup(d, avail); if (src) { kn = pick(src, d.size(), 0, &rn); if (!kn) { alpha[src] += (0.5 - alpha[src]) * 0.03; src = 0; } } }
      if (alone && dm) { kd = pick(1, avail, dcost ? dcost : 0.2 * (cost[1] ? cost[1] : 0.02), &rd); if (!kd) alpha[1] += (0.7 - alpha[1]) * 0.03; }
      if (src && (!kd || rn >= rd)) d.resize(kn);
      else if (kd) { S->excl(slot, [&] { draft(d, pos, kd); }); src = 1; }
      else src = 0;
      if (!src) d.clear();
      st.steps++;
      double ts = now(); const float* L = nullptr;
      if (!d.empty()) {
        in.assign(1, tok); in.insert(in.end(), d.begin(), d.end()); bool room = true;
        S->excl(slot, [&] {
          e.cur_slot = slot;
          if (!(room = S->reserve(slot, pos + in.size()))) return;
          const uint32_t* o = e.verify(in.data(), in.size(), pos); vo.assign(o, o + in.size());
          if (sp) L = e.verify_logits(in.size());  // shared buffer: safe, drafts only run solo
        });
        if (!room) d.clear();  // near the end of the room: a plain step instead
      }
      if (d.empty()) {
        int32_t g = S->step(slot, tok, pos, sp != nullptr);
        if (g < 0) { st.oom = true; break; }
        pos++; tok = sp ? draw(e.slot_logits(slot)) : g;
        if (alone) ema(cost[1], now() - ts, 0.1);
        continue;
      }
      uint32_t a = 0; int32_t next;
      if (!sp) { while (a < d.size() && vo[a] == (uint32_t)d[a]) a++; next = vo[a]; }
      else {
        next = -1;
        for (; a < d.size(); a++) {
          sp->dist(L + (size_t)a * e.NV, e.NV);
          if (sp->uni() >= sp->prob(d[a])) { next = sp->draw(d[a]); break; }
        }
        if (next < 0) next = draw(L + (size_t)a * e.NV);
      }
      if (getenv("OURS_SPECDBG")) { fprintf(stderr, "pos %u src %d:", pos, src); for (size_t i = 0; i < d.size(); i++) fprintf(stderr, " %d/%u", d[i], vo[i]); fprintf(stderr, " -> %u\n", a); }
      for (uint32_t i = 0; i < std::min<uint32_t>(a + 1, d.size()); i++) alpha[src] += ((i < a ? 1.0 : 0.0) - alpha[src]) * 0.1;
      st.vsteps++; st.drafted += d.size(); st.accepted += a;
      uint32_t base = pos;
      for (uint32_t i = 0; i < a && go && st.made < n; i++) { h.push_back(d[i]); st.made++; kvn = base + 1 + i; go = emit(d[i]); }
      bool stop = !go || st.made >= n;
      const uint32_t keep = stop ? std::min<uint32_t>(kvn + 1, base + a + 1) : base + a + 1;  // KV holds the accepted drafts too
      // Qwen3.5: the recurrent state takes exactly the kept tokens. The verify inputs (vsave) are one shared buffer: safe
      // because drafts run only solo and this slot stays busy until the commit
      if (e.hybrid) S->excl(slot, [&] { e.cur_slot = slot; e.commit(keep - base); });
      ema(cost[in.size()], now() - ts, 0.2);
      if (stop) { kvn = keep; break; }
      pos += a + 1; tok = next;
      if (dm) dpos = std::min(dpos, pos);  // draft KV past the accepted tokens holds rejected ones
    }
    // pages reserved for the window / rejected drafts. The decoding flag stays until Sched::release (the slot is freed):
    // until then a request short of pages waits for this one instead of failing
    S->trim(slot, kvn + 1); if (!S->threaded) S->decoding(slot, false);
    st.decode_s = now() - t;
    return st;
  }
};

#ifdef OURS_SERVER
#include "server.inc"
#endif

// ours samptest: the speculative accept/reject rule reproduces the sampler's distribution (no GPU, no model).
static int samptest() {
  const uint32_t NV = 50; std::vector<float> lo(NV); std::mt19937 g(7);
  for (auto& v : lo) v = std::normal_distribution<float>(0, 0.7f)(g);
  Sampler s(1.0f, 0.9f, 20, 3); s.dist(lo.data(), NV);
  std::vector<double> p(NV, 0), cnt(NV, 0); for (auto& c : s.cand) p[c.second] = c.first;
  const int N = 400000; int32_t drafts[3] = {s.cand[0].second, s.cand.back().second, (int32_t)NV};  // likely, unlikely, outside the kept set
  double worst = 0;
  for (int32_t x : drafts) {
    std::fill(cnt.begin(), cnt.end(), 0);
    for (int i = 0; i < N; i++) cnt[s.uni() < s.prob(x) ? x : s.draw(x)]++;
    for (uint32_t v = 0; v < NV; v++) worst = std::max(worst, fabs(cnt[v] / N - p[v]));
  }
  printf("samptest: kept %zu tokens, worst |empirical - p| = %.4f\n", s.cand.size(), worst);
  return worst < 0.005 ? 0 : 1;
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "samptest") return samptest();
  if (argc < 3 || (argc < 4 && std::string(argv[1]) != "serve" && std::string(argv[1]) != "multitest")) die("usage: ours check|pp|bench|gen|vbench|pfcmp <model> ... | ours-server serve <model> [options]");
  std::string cmd = argv[1];
  CK(cudaSetDevice(0)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0)); nsm = pr.multiProcessorCount;
  if (!strstr(pr.name, "5060 Ti")) fprintf(stderr, "warning: tuned for the RTX 5060 Ti, running on %s\n", pr.name);
  Engine e; double t0 = now();
  for (int i = 3; i + 1 < argc; i++) if (std::string(argv[i]) == "--parallel") e.NSLOT = std::max(1, atoi(argv[i + 1]));  // read before load
  if (cmd == "multitest") e.NSLOT = getenv("OURS_MT_N") ? atoi(getenv("OURS_MT_N")) : 3;
  if (cmd == "multibench") e.NSLOT = atoi(argv[4]);
  if (e.NSLOT > Engine::RTMAX) die("--parallel: at most 16");
  // OURS_CTX: the context per user; one sequence may use the whole pool (OURS_CTX * NSLOT positions), as llama-server -kvu
  e.load(argv[2], (getenv("OURS_CTX") ? atoi(getenv("OURS_CTX")) : 4096) * e.NSLOT); e.pipelines(); e.record(cmd == "check" || cmd == "pfcmp");  // with the logits copy to the host
  fprintf(stderr, "loaded in %.2f s\n", now() - t0);
  if (cmd == "serve") {
#ifdef OURS_SERVER
    return serve(e, argc, argv);
#else
    die("this binary has no server: use ours-server");
#endif
  }

  if (cmd == "check") {
    FILE* f = fopen(argv[3], "rb"); if (!f) die("no ref file");
    int32_t n, nv; fread(&n, 4, 1, f); fread(&nv, 4, 1, f);
    std::vector<int32_t> toks(n); fread(toks.data(), 4, n, f);
    std::vector<float> ref((size_t)n * nv); fread(ref.data(), 4, ref.size(), f); fclose(f);
    int top1 = 0; double kl_sum = 0, kl_max = 0, maxdiff = 0;
    FILE* dump = getenv("OURS_DUMP") ? fopen(getenv("OURS_DUMP"), "wb") : nullptr;  // our logits rows, for exact before / after comparisons
    // OURS_PREFILL=k: positions 0..k-1 through the batched prefill (logits of its last micro-batch), the rest decode steps
    int npf = getenv("OURS_PREFILL") ? std::min(n, atoi(getenv("OURS_PREFILL"))) : 0, lb = npf > 0 ? (npf - 1) / Engine::UB * Engine::UB : 0, skipped = 0;
    if (npf > 0) e.prefill(toks.data(), npf, 0, false);
    const float* slice = nullptr; const float* vslice = nullptr; const uint32_t* vo = nullptr; int v0 = 0;
    const int vt = getenv("OURS_VERIFY") ? std::min<int>(Engine::VT, atoi(getenv("OURS_VERIFY"))) : 0;
    for (int i = 0; i < n; i++) {
      const float* o;
      if (i < lb) { skipped++; continue; }
      if (i < npf) { int rr = i - lb; if (rr % Engine::LOGROWS == 0) slice = e.pf_logits(rr, std::min((int)Engine::LOGROWS, npf - i)); o = slice + (size_t)(rr % Engine::LOGROWS) * e.NV; }
      else if (vt) {  // OURS_VERIFY=vt: the rest through verify passes of vt tokens (each row's logits and GPU argmax)
        if ((i - npf) % vt == 0) { int T = std::min(vt, n - i); vo = e.verify(&toks[i], T, i); vslice = e.verify_logits(T); e.commit(T); v0 = i; }
        o = vslice + (size_t)(i - v0) * e.NV;
      }
      else { e.feed(toks[i], i); o = e.logits_h; }
      const float* r = &ref[(size_t)i * nv];
      if (dump) fwrite(o, 4, nv, dump);
      int ar = 0, ao = 0; double mr = -1e30, mo = -1e30;
      for (int v = 0; v < nv; v++) { if (r[v] > r[ar]) ar = v; if (o[v] > o[ao]) ao = v; mr = std::max(mr, (double)r[v]); mo = std::max(mo, (double)o[v]); maxdiff = std::max(maxdiff, (double)fabs(r[v] - o[v])); }
      double zr = 0, zo = 0; for (int v = 0; v < nv; v++) { zr += exp(r[v] - mr); zo += exp(o[v] - mo); }
      double kl = 0; for (int v = 0; v < nv; v++) { double lpr = r[v] - mr - log(zr), lpo = o[v] - mo - log(zo); kl += exp(lpr) * (lpr - lpo); }
      kl_sum += kl; kl_max = std::max(kl_max, kl); top1 += ar == ao;
      if (i >= npf && !vt && (int)e.state[0] != ao) fprintf(stderr, "pos %d: GPU argmax %u != CPU argmax %d\n", i, e.state[0], ao);
      if (i >= npf && vt && (int)vo[i - v0] != ao) fprintf(stderr, "pos %d: GPU verify argmax %u != CPU argmax %d\n", i, vo[i - v0], ao);
      if (i < 3 || ar != ao) fprintf(stderr, "pos %d: ref top %d (%.3f) ours %d (%.3f) KL %.5f\n", i, ar, r[ar], ao, o[ao], kl);
    }
    n -= skipped; if (dump) fclose(dump);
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
  } else if (cmd == "gen") {  // ours gen <model> <prompt.tok> <n_gen> [spec]: generation from a token-id file
    // spec 1: n-gram drafts; 2: draft model (OURS_DRAFT_MODEL); 3: n-gram when it matches, else draft model.
    std::vector<int32_t> prompt; { FILE* f = fopen(argv[3], "r"); if (!f) die("no prompt file"); int t; while (fscanf(f, "%d", &t) == 1) prompt.push_back(t); fclose(f); }
    uint32_t ng = atoi(argv[4]), spec = argc > 5 ? atoi(argv[5]) : 0;
    Generator G(e, spec, getenv("OURS_DRAFT_MODEL"));
    std::vector<int32_t> out;
    float temp = getenv("OURS_TEMP") ? atof(getenv("OURS_TEMP")) : 0;  // > 0: sampled (OURS_TOP_P, OURS_TOP_K, OURS_SEED)
    Sampler smp(temp, getenv("OURS_TOP_P") ? atof(getenv("OURS_TOP_P")) : 1.0f, getenv("OURS_TOP_K") ? atoi(getenv("OURS_TOP_K")) : 0, getenv("OURS_SEED") ? atoll(getenv("OURS_SEED")) : 1,
                getenv("OURS_MIN_P") ? atof(getenv("OURS_MIN_P")) : 0.0f);
    auto st = G.generate(prompt, ng, [&](int32_t t) { out.push_back(t); return !(getenv("OURS_NO_EOS") == nullptr && t == e.eos); }, temp > 0 ? &smp : nullptr);
    if (const char* of = getenv("OURS_OUT")) { FILE* f = fopen(of, "w"); for (int32_t t : out) fprintf(f, "%d\n", t); fclose(f); }
    printf("{\"n_prompt\": %zu, \"n_gen\": %u, \"prefill_s\": %.4f, \"seconds\": %.4f, \"tok_s\": %.2f, \"steps\": %u, \"verify_steps\": %u, \"drafted\": %u, \"accepted\": %u}\n",
           prompt.size(), st.made, st.prefill_s, st.decode_s, (st.made - 1) / st.decode_s, st.steps, st.vsteps, st.drafted, st.accepted);
  } else if (cmd == "vbench") {  // ours vbench <model> <ctx>: time of one verify pass per token count (vs one decode step)
    uint32_t np = atoi(argv[3]); std::vector<int32_t> toks(np + Engine::VT); for (uint32_t i = 0; i < toks.size(); i++) toks[i] = (i * 7919u + 13u) % (e.NV - 1000);
    e.prefill(toks.data(), np, 0);
    const uint32_t only = argc > 4 ? atoi(argv[4]) : 0;  // ours vbench <model> <ctx> [T]: just this token count
    for (uint32_t T = only ? only : 1; T <= (only ? only : Engine::VT); T++) {
      std::vector<double> ts;
      for (int r = 0; r < 12; r++) { double t = now(); if (T == 1) e.feed(toks[np], np); else e.verify(&toks[np], T, np); ts.push_back(now() - t); }
      std::sort(ts.begin(), ts.end());
      printf("T=%u  %.2f ms\n", T, ts[ts.size() / 2] * 1e3);
    }
  } else if (cmd == "multitest") {
    // ours multitest <model> [ref.bin]: several sequences at once (server --parallel). Each slot alone (prefill + K decode
    // steps, teacher-forced) is the reference; (1) the same decode steps interleaved across slots must give bit-identical
    // logits; (2) K multi passes (all slots' rows, rotating order) must match the reference: GPU argmax == CPU argmax of the
    // multi logits on every row, mean KL < 0.005. OURS_MT_BAD=1 swaps two rows' slots (negative control: must fail).
    // OURS_MT_N slots (default 3), OURS_PAGE_SHUFFLE=1 scatters pages, OURS_MT_K steps (default 40).
    const uint32_t N = e.NSLOT, K = getenv("OURS_MT_K") ? atoi(getenv("OURS_MT_K")) : 40, nv = e.NV;
    std::vector<int32_t> real;
    if (argc > 3) { FILE* f = fopen(argv[3], "rb"); if (!f) die("no ref file"); int32_t n, x; fread(&n, 4, 1, f); fread(&x, 4, 1, f); real.resize(n); fread(real.data(), 4, n, f); fclose(f); }
    std::vector<std::vector<int32_t>> seq(N); std::vector<uint32_t> L(N);
    for (uint32_t s = 0; s < N; s++) {
      L[s] = std::min<uint32_t>(240 + 230 * s, e.maxctx - K - 8);
      for (uint32_t i = 0; i < L[s] + K; i++) seq[s].push_back(real.size() ? real[(i + 97 * s) % real.size()] : (int32_t)((i * 7919u + 13u + 1000u * s) % (nv - 1000)));
      if (!e.reserve(s, L[s] + K + 1)) die("multitest: pool too small");
    }
    fprintf(stderr, "multitest: %u slots, %s tokens, first %d %d %d\n", N, real.size() ? "real" : "synthetic", seq[0][0], seq[0][1], seq[1][0]);
    e.prewarm_multi();
    auto pre = [&](uint32_t s) { e.cur_slot = s; e.prefill(seq[s].data(), L[s], 0, false); };
    std::vector<std::vector<float>> ref(N, std::vector<float>((size_t)K * nv)), il = ref, mu = ref;
    for (uint32_t s = 0; s < N; s++) { pre(s); for (uint32_t k = 0; k < K; k++) { e.feed(seq[s][L[s] + k], L[s] + k); memcpy(&ref[s][(size_t)k * nv], e.logits_now(), (size_t)nv * 4); } }
    for (uint32_t s = 0; s < N; s++) pre(s);
    for (uint32_t k = 0; k < K; k++) for (uint32_t s = 0; s < N; s++) { e.cur_slot = s; e.feed(seq[s][L[s] + k], L[s] + k); memcpy(&il[s][(size_t)k * nv], e.logits_now(), (size_t)nv * 4); }
    uint32_t same = 0; for (uint32_t s = 0; s < N; s++) same += memcmp(il[s].data(), ref[s].data(), il[s].size() * 4) == 0;
    for (uint32_t s = 0; s < N; s++) pre(s);
    const bool bad = getenv("OURS_MT_BAD") != nullptr; uint32_t gpu_ok = 0, top1 = 0; double kl_sum = 0, kl_max = 0;
    for (uint32_t k = 0; k < K; k++) {
      std::vector<uint32_t> rows; std::vector<bool> lg(N, true); std::vector<uint32_t> order;
      for (uint32_t j = 0; j < N; j++) { uint32_t s = (j + k) % N; order.push_back(s); rows.insert(rows.end(), {(uint32_t)seq[s][L[s] + k], L[s] + k, s}); }
      if (bad) std::swap(rows[2], rows[5]);
      const uint32_t* o = e.multi(rows, lg);
      for (uint32_t j = 0; j < N; j++) {
        const uint32_t s = order[j], ls = bad ? rows[3 * j + 2] : s; const float* m = e.slot_logits(ls);
        memcpy(&mu[s][(size_t)k * nv], m, (size_t)nv * 4);
        int am = 0; for (uint32_t v = 0; v < nv; v++) if (m[v] > m[am]) am = v;
        gpu_ok += (int)o[j] == am;
      }
    }
    for (uint32_t s = 0; s < N; s++) for (uint32_t k = 0; k < K; k++) {
      const float *r = &ref[s][(size_t)k * nv], *m = &mu[s][(size_t)k * nv];
      int ar = 0, am = 0; double mr = -1e30, mm = -1e30;
      for (uint32_t v = 0; v < nv; v++) { if (r[v] > r[ar]) ar = v; if (m[v] > m[am]) am = v; mr = std::max(mr, (double)r[v]); mm = std::max(mm, (double)m[v]); }
      double zr = 0, zm = 0; for (uint32_t v = 0; v < nv; v++) { zr += exp(r[v] - mr); zm += exp(m[v] - mm); }
      double kl = 0; for (uint32_t v = 0; v < nv; v++) { double a = r[v] - mr - log(zr), b = m[v] - mm - log(zm); kl += exp(a) * (a - b); }
      kl_sum += kl; kl_max = std::max(kl_max, kl); top1 += ar == am;
    }
    const double mkl = kl_sum / (N * K); const bool pass = same == N && gpu_ok == N * K && mkl < 0.005;
    printf("{\"slots\": %u, \"steps\": %u, \"interleaved_exact\": \"%u/%u\", \"gpu_argmax_ok\": \"%u/%u\", \"top1_agree\": %.4f, \"mean_kl\": %.6f, \"max_kl\": %.6f, \"pass\": %s}\n",
           N, K, same, N, gpu_ok, N * K, (double)top1 / (N * K), mkl, kl_max, pass ? "true" : "false");
    return pass ? 0 : 1;
  } else if (cmd == "multibench") {  // ours multibench <model> <depth> <slots>: ms of one decode step vs one multi pass of T = 2..slots rows
    const uint32_t d = atoi(argv[3]), N = e.NSLOT; std::vector<int32_t> toks(d + 64); for (uint32_t i = 0; i < toks.size(); i++) toks[i] = (i * 7919u + 13u) % (e.NV - 1000);
    for (uint32_t s = 0; s < N; s++) { if (!e.reserve(s, d + 64)) die("pool too small"); e.cur_slot = s; e.prefill(toks.data(), d, 0, false); }
    e.prewarm_multi();
    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    std::vector<double> ts; e.cur_slot = 0;
    for (int r = 0; r < 12; r++) { double t = now(); e.feed(toks[d], d); ts.push_back(now() - t); }
    printf("T=1 (decode step)  %.2f ms\n", med(ts) * 1e3);
    for (uint32_t T = 2; T <= N; T++) {
      std::vector<uint32_t> rows; std::vector<bool> lg(T, false); for (uint32_t s = 0; s < T; s++) rows.insert(rows.end(), {(uint32_t)toks[d], d, s});
      ts.clear(); for (int r = 0; r < 12; r++) { double t = now(); e.multi(rows, lg); ts.push_back(now() - t); }
      printf("T=%u (multi)  %.2f ms  -> %.1f tok/s total\n", T, med(ts) * 1e3, T / med(ts));
    }
  } else if (cmd == "mvsynth") {  // ours mvsynth <model> <type> <mode>: DRAM-streaming GB/s of one matvec shape per K (weights: any bytes of the model)
    const uint32_t ty = atoi(argv[3]); const int mode = atoi(argv[4]); e.quant(e.x, 0, 16384);
    const double bpw = ty == GGML_Q1_0 ? 1.125 : ty == GGML_Q2_0 ? 2.25 : ty == GGML_Q6_K ? 6.5625 : ty == GGML_Q3_K ? 3.4375 : 4.5;
    for (uint32_t K : {2048u, 4096u, 5120u, 6144u, 12288u, 17408u}) {
      const uint32_t rows = (uint32_t)(0.9e9 * 8 / bpw / K / (mode == 2 ? 2 : 1)) / 64 * 64;
      Mat m{ty, rows, K, (uint64_t)e.dw, (uint64_t)e.dw + (uint64_t)(e.used / 2), (uint64_t)e.dw + (uint64_t)(e.used * 3 / 4)}, m2 = m;
      m2.a0 = (uint64_t)e.dw + (uint64_t)(e.used / 4);
      e.P[Engine::key(ty, K, mode)] = mv_table(ty, mode, K, 8);
      void* out; CK(cudaMalloc(&out, (size_t)rows * 4));
      double best = 1e9;
      for (int r = 0; r < 5; r++) {
        CK(cudaStreamSynchronize(e.stream)); double t = now();
        e.mv(m, mode, (uint64_t)out, mode == 2 ? &m2 : nullptr); CK(cudaStreamSynchronize(e.stream)); best = std::min(best, now() - t);
      }
      CK(cudaFree(out));
      printf("K %5u rows %7u  %7.1f us  %6.1f GB/s\n", K, rows, best * 1e6, rows * (double)K * bpw / 8 * (mode == 2 ? 2 : 1) / best / 1e9);
    }
  } else if (cmd == "mvbench") {  // ours mvbench <model> <layer>: GB/s of each matvec of one layer (+ the LM head), back-to-back launches
    const Layer& y = e.L[atoi(argv[3])]; e.quant(e.x, 0, std::max({e.D, e.F, e.VD, e.NH * e.HD}));
    std::vector<std::pair<const char*, const Mat*>> ms = y.lin ? std::vector<std::pair<const char*, const Mat*>>{{"qkv", &y.qkv}, {"z", &y.z}, {"beta", &y.beta}, {"sout", &y.sout}}
                                                               : std::vector<std::pair<const char*, const Mat*>>{{"q", &y.q}, {"k", &y.k}, {"o", &y.o}};
    ms.push_back({"gate+up", &y.gate}); ms.push_back({"down", &y.down}); ms.push_back({"head", &e.head});
    for (auto& [nm, m] : ms) {
      const int mode = m == &y.gate ? 2 : (m == &y.down || m == &y.sout || m == &y.o) ? 1 : 0, N = 200;
      for (int r = 0; r < 2; r++) {
        CK(cudaStreamSynchronize(e.stream)); double t = now();
        for (int i = 0; i < N; i++) e.mv(*m, mode, mode == 1 ? e.att : e.logits_a, mode == 2 ? &y.up : nullptr);
        CK(cudaStreamSynchronize(e.stream)); double dt = (now() - t) / N;
        const double bytes = (double)m->rows * m->K * (m->type == GGML_Q1_0 ? 1.125 : m->type == GGML_Q2_0 ? 2.25 : m->type == GGML_Q6_K ? 6.5625 : m->type == GGML_Q3_K ? 3.4375 : 4.5) / 8 * (mode == 2 ? 2 : 1);
        if (r) printf("%-8s rows %6u K %5u  %7.1f us  %6.1f GB/s\n", nm, m->rows, m->K, dt * 1e6, bytes / dt / 1e9);
      }
    }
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
