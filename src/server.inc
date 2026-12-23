// OpenAI-compatible HTTP server (Step 6, ported from 6400LLMaxxing's). Built into ours-server only (OURS_SERVER), included by engine.cu.
// Tokenizer from libllama (vocabulary only, no weights), chat template from libllama-common (Jinja, as llama-server; the
// rendered prompt is tokenized as one string with special tokens, as llama-server does); HTTP is cpp-httplib, JSON nlohmann.
//   ours-server serve <model.gguf> [--host 127.0.0.1] [--port 8090] [--spec 0-3] [--draft D.gguf] [--alias name]
//   (--spec default: 1 n-gram, or 3 n-gram + draft model when --draft is given)
//   [--reasoning-format deepseek|none] (default deepseek: a <think> block goes to reasoning_content, as llama-server does)
//   [--mtp drafter.gguf]: Gemma 4's MTP drafter as a draft source too (with --spec 1 or 3)
//   [--cache-ram MiB] (default 8192, -1: no limit, 0: off; as llama-server): a sequence whose KV pages are taken, or whose
//   slot goes to another prompt, is kept in host RAM; a later prompt that continues it gets it back instead of a prefill
//   [--mmproj file.gguf] [--mmproj-threads 6] [--image-min-tokens N] [--image-max-tokens N]: image input (chat content parts {"type": "image_url", "image_url": {"url":
//   "data:image/...;base64,..."}}), encoded by llama.cpp's mtmd on the CPU (the card keeps its memory for the text model). Gemma 4 only.
//   [--parallel N] (default 1, read by main before load) generations at once, sharing one KV pool of OURS_CTX x N positions;
//   one sequence may use the whole pool (llama-server -kvu). [--kv-pool tokens] is accepted and ignored. Their decode steps
//   run as one batched pass, with a few n-gram / MTP draft tokens per slot riding along (not Qwen3.5). A request waits while all
//   slots are busy.
// Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions (stream or not), POST /completion
// (llama-server's own: prompt as a string or token ids, n_predict, cache_prompt, ignore_eos; its response and timings).
// Sampling as llama-server: request fields temperature / top_k / top_p / min_p / seed, defaults from the command line
// (--temp 0.8 --top-k 40 --top-p 0.95 --min-p 0.05, llama-server's own, or the GGUF's general.sampling.* when it has them);
// temperature 0: greedy. Speculative decoding in both.
// A request goes to the idle slot holding the longest prefix of its prompt (prompt cache); idle slots' caches give way when
// the pool runs short.
#include "httplib.h"
#include <nlohmann/json.hpp>
#include "llama.h"
#include "chat.h"  // llama.cpp common: the model's Jinja chat template, rendered exactly as llama-server does
#include "sampling.h"  // its grammar pieces (response_format / json_schema / grammar), applied by Constraint below
#include "reasoning-budget.h"
#include "mtmd.h"  // llama.cpp's multimodal library: image -> the model's input embedding rows (vision encoder, on the CPU)
#include "mtmd-helper.h"
#undef die  // common.h's macro would shadow the engine's die()
#include <mutex>
#include <fstream>
#include <csignal>
#include <thread>
#include <sys/socket.h>
#include <netinet/in.h>

// Port hygiene for engine swaps on one port: SIGTERM / SIGINT reset the server's open connections (linger 0: no TIME_WAIT
// left on the port, so the next server binds at once) and exit. A self-pipe wakes a watcher thread (CUDA threads exist
// before ours, so the signal may land on any thread).
static int g_sigpipe[2] = {-1, -1};
static void on_stop_signal(int) { char c = 1; if (write(g_sigpipe[1], &c, 1) < 0) {} }
static void reset_port_and_exit(int port) {
  for (int fd = 3; fd < 4096; fd++) {
    sockaddr_storage a{}; socklen_t n = sizeof a;
    if (getsockname(fd, (sockaddr*)&a, &n) != 0) continue;
    const int p = a.ss_family == AF_INET ? ntohs(((sockaddr_in*)&a)->sin_port) : a.ss_family == AF_INET6 ? ntohs(((sockaddr_in6*)&a)->sin6_port) : -1;
    if (p != port) continue;
    sockaddr_storage peer{}; socklen_t pn = sizeof peer;
    if (getpeername(fd, (sockaddr*)&peer, &pn) == 0) { linger l{1, 0}; setsockopt(fd, SOL_SOCKET, SO_LINGER, &l, sizeof l); }
    close(fd);
  }
  _exit(0);
}
using json = nlohmann::json;

struct Vocab {
  llama_model* m = nullptr; const llama_vocab* v = nullptr; std::string tmpl;
  explicit Vocab(const char* path, const std::string& tmpl_override = "") {
    llama_backend_init();
    llama_model_params p = llama_model_default_params(); p.vocab_only = true;
    m = llama_model_load_from_file(path, p); if (!m) die("tokenizer: cannot load vocabulary");
    v = llama_model_get_vocab(m);
    const char* t = llama_model_chat_template(m, nullptr); tmpl = !tmpl_override.empty() ? tmpl_override : (t ? t : "chatml");
    tmpls = common_chat_templates_init(m, tmpl_override);  // once, here: request threads only read it
  }
  std::vector<int32_t> tokenize(const std::string& s, bool add_special = true, bool parse_special = true) {
    int n = -llama_tokenize(v, s.data(), s.size(), nullptr, 0, add_special, parse_special);
    std::vector<int32_t> t(std::max(n, 0));
    if (n > 0 && llama_tokenize(v, s.data(), s.size(), t.data(), n, add_special, parse_special) != n) throw std::runtime_error("tokenize failed");
    return t;
  }
  std::string tmpl_source() { if (!tmpls) tmpls = common_chat_templates_init(m, ""); return common_chat_templates_source(tmpls.get(), ""); }
  std::string piece(int32_t t, bool special = false) {  // special: render control tokens (llama-server's /detokenize does)
    char buf[256]; int n = llama_token_to_piece(v, t, buf, sizeof buf, 0, special);
    return n > 0 ? std::string(buf, n) : std::string();
  }
  common_chat_templates_ptr tmpls;
  // A chat request as llama-server takes it (llama.cpp's own parsers and chat session): messages (incl. tool results and
  // assistant tool_calls), tools / tool_choice / parallel_tool_calls, chat_template_kwargs (each key to the template;
  // enable_thinking bool), reasoning_effort (checked against the template's levels, "none" = no thinking). Returns the
  // prompt tokens; sess parses the reply. Throws on bad input.
  // fmt: set when the request constrains the answer (response_format json_object / json_schema, json_schema, grammar)
  std::vector<int32_t> chat(const json& body, common_reasoning_format rf, std::shared_ptr<common_chat_session>& sess, std::vector<Media>& media, bool& fmt) {
    if (!tmpls) tmpls = common_chat_templates_init(m, "");
    const auto caps = common_chat_templates_get_caps(tmpls.get());
    common_chat_templates_inputs in; in.use_jinja = true; in.add_generation_prompt = true; in.enable_thinking = true; in.reasoning_format = rf;
    {  // as llama-server (server-common.cpp): the chat handler turns the schema into a grammar for the answer part
      json js = body.contains("json_schema") ? body["json_schema"] : json(); const std::string gr = body.value("grammar", std::string());
      if (!js.is_null() && !gr.empty()) throw std::runtime_error("Cannot use both json_schema and grammar");
      if (body.contains("response_format")) {
        const json rfm = body["response_format"]; if (!rfm.is_object()) throw std::runtime_error("response_format must be an object");
        const std::string ty = rfm.value("type", std::string());
        if (ty == "json_object") { if (rfm.contains("schema") || js.empty()) js = rfm.value("schema", json::object()); }
        else if (ty == "json_schema") js = rfm.contains("json_schema") ? rfm["json_schema"].value("schema", json::object()) : rfm.value("schema", json::object());
        else if (!ty.empty() && ty != "text") throw std::runtime_error("response_format type must be one of \"text\", \"json_object\" or \"json_schema\", but got: " + ty);
      }
      if (js.is_object() && js.empty()) js["type"] = "object";  // an absent or empty schema means any object
      if (!js.is_null() && !js.is_object() && !js.is_boolean()) throw std::runtime_error("the JSON schema must be an object");
      in.json_schema = js.is_null() ? "" : js.dump(); in.grammar = gr;
      fmt = !in.json_schema.empty() || !in.grammar.empty();
    }
    if (!body.contains("messages") || !body["messages"].is_array()) throw std::runtime_error("messages must be an array");
    std::vector<std::vector<unsigned char>> files;
    in.messages = common_chat_msgs_parse_oaicompat(common_json::parse(take_images(body["messages"], files).dump()));
    const json tools = body.value("tools", json());
    if (tools.is_array() && !tools.empty()) in.tools = common_chat_tools_parse_oaicompat(common_json::parse(tools.dump()));
    in.tool_choice = common_chat_tool_choice_parse_oaicompat(common_json::parse(body.value("tool_choice", json("auto")).dump()), in.tools);
    in.parallel_tool_calls = body.contains("parallel_tool_calls") ? body["parallel_tool_calls"].get<bool>() : caps.at("supports_parallel_tool_calls").get<bool>();
    if (body.contains("chat_template_kwargs")) {
      if (!body["chat_template_kwargs"].is_object()) throw std::runtime_error("chat_template_kwargs must be an object");
      for (auto& it : body["chat_template_kwargs"].items()) in.chat_template_kwargs[it.key()] = it.value().dump();
    }
    if (in.chat_template_kwargs.count("enable_thinking")) {
      const std::string v = in.chat_template_kwargs["enable_thinking"];
      if (v == "true") in.enable_thinking = true; else if (v == "false") in.enable_thinking = false;
      else throw std::runtime_error("invalid type for \"enable_thinking\" (expected boolean)");
    }
    if (body.contains("reasoning_effort")) {
      if (!body["reasoning_effort"].is_string()) throw std::runtime_error("reasoning_effort must be a string");
      const std::string eff = body["reasoning_effort"].get<std::string>();
      const auto levels = caps.at("reasoning_effort_levels").get<std::vector<std::string>>(), rejected = caps.at("reasoning_effort_rejected").get<std::vector<std::string>>();
      if (eff == "none") {
        in.enable_thinking = false;
        if (std::find(levels.begin(), levels.end(), eff) != levels.end()) in.chat_template_kwargs["reasoning_effort"] = json(eff).dump();
        else in.chat_template_kwargs.erase("reasoning_effort");
      } else if (!eff.empty()) {
        if (std::find(rejected.begin(), rejected.end(), eff) != rejected.end()) {
          std::string l; for (auto& x : levels) l += (l.empty() ? "" : ", ") + x;
          throw std::runtime_error("reasoning_effort \"" + eff + "\" is not supported by the chat template, supported levels: " + l);
        }
        in.chat_template_kwargs["reasoning_effort"] = json(eff).dump();
      }
    }
    sess = std::make_shared<common_chat_session>(tmpls.get(), v, in);
    // as llama-server: the rendered prompt as one string, special tokens parsed (templates may build a tag from pieces,
    // e.g. Phi-3's '<|' + role + '|>', so the template / input split cannot decide what is special)
    if (!files.empty()) return with_images(*sess, files, media);
    return tokenize(sess->prompt().str(), true, true);
  }
  bool eog(int32_t t) { return llama_vocab_is_eog(v, t); }
  // Images (--mmproj): each image_url part becomes a marker in the template's text; the prompt is then split into text and
  // image chunks by mtmd (with the model's image start / end tokens), and each image is encoded into embedding rows.
  mtmd_context* mctx = nullptr; std::mutex mmu; uint32_t n_embd = 0;  // mmu: one encode at a time (mtmd keeps its output in the context)
  std::map<std::string, std::pair<uint64_t, std::vector<float>>> enc;  // encoded images by id (hash), with their last use; kept: 16
  uint64_t enc_tick = 0;
  static constexpr const char* MARKER = "<__ours_media_5c1f__>";
  void load_mmproj(const std::string& path, uint32_t d, int threads, int min_tok, int max_tok) {
    mtmd_context_params p = mtmd_context_params_default(); p.use_gpu = false; p.n_threads = threads; p.print_timings = false; p.media_marker = MARKER;
    p.image_min_tokens = min_tok; p.image_max_tokens = max_tok;  // -1: llama.cpp's default per model (Gemma 4: 280 of up to 1120)
    mctx = mtmd_init_from_file(path.c_str(), m, p);
    if (!mctx) die("--mmproj: cannot load the vision model");
    if (!mtmd_support_vision(mctx)) die("--mmproj: the file has no vision encoder");
    if (mtmd_decode_use_mrope(mctx)) die("--mmproj: models with M-RoPE image positions are not supported");
    n_embd = d;
  }
  // Content parts of every message: image_url (data: URL or raw base64) -> marker text part, its bytes to files.
  json take_images(json msgs, std::vector<std::vector<unsigned char>>& files) {
    for (auto& msg : msgs) {
      if (!msg.is_object() || !msg.contains("content") || !msg["content"].is_array()) continue;
      for (auto& part : msg["content"]) {
        const std::string type = part.is_object() ? part.value("type", "") : "";
        if (type == "input_audio" || type == "input_video" || type == "video_url") throw std::runtime_error("audio / video input is not supported");
        if (type != "image_url") continue;
        if (!mctx) throw std::runtime_error("image input is not supported - hint: if this is unexpected, you may need to provide the mmproj");
        const json& iu = part.value("image_url", json::object());
        std::string url = iu.is_object() ? iu.value("url", "") : iu.is_string() ? iu.get<std::string>() : "";
        if (url.rfind("data:", 0) == 0) {
          size_t comma = url.find(',');
          if (comma == std::string::npos || url.compare(5, 6, "image/") != 0 || url.substr(0, comma).find("base64") == std::string::npos)
            throw std::runtime_error("image_url: only base64 data:image/... URLs are accepted");
          url = url.substr(comma + 1);
        } else if (url.rfind("http", 0) == 0 || url.rfind("file:", 0) == 0) throw std::runtime_error("image_url: only base64 data URLs are accepted");
        files.push_back(b64(url));
        if (files.back().empty()) throw std::runtime_error("image_url: invalid base64");
        part = json{{"type", "media_marker"}, {"text", MARKER}};
      }
    }
    return msgs;
  }
  static std::vector<unsigned char> b64(const std::string& s) {
    struct Tab { int8_t v[256]; Tab() { memset(v, -1, sizeof v); const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"; for (int i = 0; i < 64; i++) v[(unsigned char)a[i]] = i; v['-'] = 62; v['_'] = 63; } };
    static const Tab t;
    std::vector<unsigned char> out; uint32_t acc = 0; int bits = 0;
    for (unsigned char c : s) {
      if (c == '=' ) break;
      if (t.v[c] < 0) { if (isspace(c)) continue; return {}; }
      acc = (acc << 6) | t.v[c]; bits += 6;
      if (bits >= 8) { bits -= 8; out.push_back((acc >> bits) & 0xFF); }
    }
    return out;
  }
  // The prompt parts with images: tokens, with negative ids (from the image's hash) on image rows, and each image's rows.
  std::vector<int32_t> with_images(const common_chat_session& sess, const std::vector<std::vector<unsigned char>>& files, std::vector<Media>& media) {
    std::vector<std::unique_ptr<mtmd_bitmap, void (*)(mtmd_bitmap*)>> bms;
    for (auto& f : files) {
      mtmd_helper_bitmap_wrapper w = mtmd_helper_bitmap_init_from_buf(mctx, f.data(), f.size(), false, mtmd_helper_init_opt_default());
      if (!w.bitmap) throw std::runtime_error("image_url: cannot decode the image");
      bms.emplace_back(w.bitmap, mtmd_bitmap_free);
    }
    std::vector<mtmd_input_text> texts; std::vector<mtmd_input_part> parts; std::vector<std::string> keep;
    std::vector<std::pair<int, size_t>> order;  // (0 text index | 1 bitmap index)
    size_t nb = 0; const std::string mk = MARKER, all = sess.prompt().str();  // as llama-server: one string, special tokens parsed
    for (size_t p = 0;;) {
      size_t q = all.find(mk, p);
      std::string seg = all.substr(p, q == std::string::npos ? std::string::npos : q - p);
      if (!seg.empty()) { keep.push_back(seg); texts.push_back({nullptr, 0, true, true}); order.push_back({0, texts.size() - 1}); }
      if (q == std::string::npos) break;
      if (nb >= bms.size()) throw std::runtime_error("more image markers than images");
      order.push_back({1, nb++}); p = q + mk.size();
    }
    if (nb != bms.size()) throw std::runtime_error("the chat template dropped an image");
    for (size_t i = 0; i < texts.size(); i++) { texts[i].text = keep[i].c_str(); texts[i].text_len = keep[i].size(); }
    for (auto& [kind, i] : order) parts.push_back(kind == 0 ? mtmd_input_part{&texts[i], nullptr} : mtmd_input_part{nullptr, bms[i].get()});
    std::vector<const mtmd_input_part*> pp; for (auto& x : parts) pp.push_back(&x);
    std::unique_ptr<mtmd_input_chunks, void (*)(mtmd_input_chunks*)> chunks(mtmd_input_chunks_init(), mtmd_input_chunks_free);
    if (mtmd_tokenize_from_parts(mctx, chunks.get(), pp.data(), pp.size(), true) != 0) throw std::runtime_error("cannot tokenize the prompt with its images");
    std::vector<int32_t> toks;
    for (size_t c = 0; c < mtmd_input_chunks_size(chunks.get()); c++) {
      const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks.get(), c);
      if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
        size_t n = 0; const llama_token* t = mtmd_input_chunk_get_tokens_text(ch, &n); toks.insert(toks.end(), t, t + n); continue;
      }
      if (mtmd_input_chunk_get_type(ch) != MTMD_INPUT_CHUNK_TYPE_IMAGE) throw std::runtime_error("only image input is supported");
      const size_t n = mtmd_input_chunk_get_n_tokens(ch);
      if ((size_t)mtmd_input_chunk_get_n_pos(ch) != n) throw std::runtime_error("image positions differ from its token count: not supported");
      Media md; md.pos = toks.size(); md.n = n; md.emb.resize(n * n_embd);
      {  // the same image again (a follow-up turn): its rows from the cache, not the CPU encoder
        std::lock_guard<std::mutex> lk(mmu);
        const char* cid = mtmd_input_chunk_get_id(ch); const std::string id = cid ? cid : "";
        auto it = id.empty() ? enc.end() : enc.find(id);
        if (it != enc.end() && it->second.second.size() == md.emb.size()) { md.emb = it->second.second; it->second.first = ++enc_tick; }
        else {
          if (mtmd_encode_chunk(mctx, ch) != 0) throw std::runtime_error("image encoding failed");
          memcpy(md.emb.data(), mtmd_get_output_embd(mctx), md.emb.size() * 4);
          if (!id.empty()) {
            if (enc.size() >= 16) enc.erase(std::min_element(enc.begin(), enc.end(), [](auto& a, auto& b) { return a.second.first < b.second.first; }));
            enc[id] = {++enc_tick, md.emb};
          }
        }
      }
      uint64_t hsh = 1469598103934665603ull; for (const char* q = mtmd_input_chunk_get_id(ch); q && *q; q++) hsh = (hsh ^ (unsigned char)*q) * 1099511628211ull;
      for (size_t i = 0; i < n; i++) toks.push_back(-1 - (int32_t)((hsh + i * 0x9E3779B97F4A7C15ull) >> 34));  // the same image: the same ids (prompt cache)
      media.push_back(std::move(md));
    }
    return toks;
  }
};

// response_format / json_schema / grammar: the chat session's grammar applied as llama.cpp's common_sampler applies it
// (lazy triggers, the generation prompt fed first, a thinking block left free while the reasoning tracker says it is
// open), on our logits: the plain pick is checked against the grammar; only a rejected pick filters the whole vocabulary
// and is picked again. One per request (its own grammar state).
struct Constraint {
  llama_sampler *grmr = nullptr, *rb = nullptr; bool lazy = false;
  std::vector<llama_token_data> cand; std::vector<float> masked;
  Constraint(const common_chat_session& s, const llama_vocab* v) {
    common_params_sampling sp; s.apply_sampling(sp);
    const std::string& g = common_grammar_value(sp.grammar);
    if (g.empty()) throw std::runtime_error("the chat template gives no grammar for it");
    lazy = sp.grammar_lazy;
    std::vector<std::string> pats; std::vector<llama_token> toks;
    for (const auto& t : sp.grammar_triggers) switch (t.type) {
      case COMMON_GRAMMAR_TRIGGER_TYPE_WORD: pats.push_back(regex_escape(t.value)); break;
      case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN: pats.push_back(t.value); break;
      case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL: pats.push_back(t.value.empty() ? "^$" : (t.value.front() != '^' ? "^" : "") + t.value + (t.value.back() != '$' ? "$" : "")); break;
      case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN: toks.push_back(t.token); break;
      default: throw std::runtime_error("unknown grammar trigger type");
    }
    std::vector<const char*> pc; for (auto& x : pats) pc.push_back(x.c_str());
    grmr = lazy ? llama_sampler_init_grammar_lazy_patterns(v, g.c_str(), "root", pc.data(), pc.size(), toks.data(), toks.size())
                : llama_sampler_init_grammar(v, g.c_str(), "root");
    if (!grmr) throw std::runtime_error("cannot build a grammar from this schema / grammar");
    std::vector<llama_token> pre;  // the generation prompt's tokens (the template already placed them)
    if (!sp.generation_prompt.empty()) {
      const auto tk = common_tokenize(v, sp.generation_prompt, false, true);
      for (size_t i = 0; i < tk.size(); i++) {
        const std::string piece = common_token_to_piece(v, tk[i], true);
        if (i == 0 && !piece.empty() && std::isspace((unsigned char)piece[0]) && !std::isspace((unsigned char)sp.generation_prompt[0])) continue;
        pre.push_back(tk[i]);
      }
    }
    try { if (!lazy && common_grammar_needs_prefill(sp.grammar)) for (auto t : pre) llama_sampler_accept(grmr, t); }
    catch (const std::exception& ex) { throw std::runtime_error(std::string("grammar vs the generation prompt: ") + ex.what()); }
    if (getenv("OURS_DEBUG_GRAMMAR")) {
      fprintf(stderr, "grammar: lazy %d, %zu triggers, prefill %zu tokens, generation prompt '%s', thinking '%s' / %zu ends\n%s\n", lazy, sp.grammar_triggers.size(), pre.size(), sp.generation_prompt.c_str(), s.thinking_start_tag().c_str(), s.thinking_end_tags().size(), g.c_str());
      for (auto& t : sp.grammar_triggers) fprintf(stderr, "  trigger %d '%s' %d\n", (int)t.type, t.value.c_str(), t.token);
    }
    if (lazy && !s.thinking_end_tags().empty() && !s.thinking_start_tag().empty()) {  // as llama-server: the thinking block stays free
      std::vector<llama_tokens> ends; for (auto& e2 : s.thinking_end_tags()) ends.push_back(common_tokenize(v, e2, false, true));
      rb = common_reasoning_budget_init(v, {common_tokenize(v, s.thinking_start_tag(), false, true)}, ends, {}, INT_MAX);
      for (auto t : pre) llama_sampler_accept(rb, t);
    }
  }
  ~Constraint() { if (grmr) llama_sampler_free(grmr); if (rb) llama_sampler_free(rb); }
  bool active() const {
    if (!rb || !lazy) return true;
    const auto st = common_reasoning_budget_get_state(rb); return st == REASONING_BUDGET_IDLE || st == REASONING_BUDGET_DONE;
  }
  void accept(llama_token t) {  // as common_sampler_accept
    const bool ag = active();
    try {
      if (rb) {
        llama_sampler_accept(rb, t);
        if (!ag && common_reasoning_budget_get_state(rb) == REASONING_BUDGET_DONE)
          if (const llama_tokens* es = common_reasoning_budget_get_end_match(rb)) for (auto x : *es) llama_sampler_accept(grmr, x);
      }
      if (ag) llama_sampler_accept(grmr, t);
    } catch (...) {}  // an end token after a finished grammar: the generation stops there anyway
  }
  int32_t pick(Sampler& sp, const float* lo, uint32_t nv) {
    int32_t t = sp.pick(lo, nv);
    if (active()) {
      llama_token_data one{t, 1.0f, 0.0f}; llama_token_data_array a1{&one, 1, -1, false};
      llama_sampler_apply(grmr, &a1);
      if (one.logit == -INFINITY) {  // rejected: the grammar over the whole vocabulary, then the pick again
        cand.resize(nv); for (uint32_t i = 0; i < nv; i++) cand[i] = {(llama_token)i, lo[i], 0.0f};
        llama_token_data_array a{cand.data(), nv, -1, false};
        llama_sampler_apply(grmr, &a);
        masked.assign(nv, -INFINITY); bool any = false;
        for (size_t i = 0; i < a.size; i++) if (a.data[i].logit != -INFINITY) { masked[a.data[i].id] = lo[a.data[i].id]; any = true; }
        if (any) t = sp.pick(masked.data(), nv);  // (none allowed cannot happen with a valid grammar: keep the plain pick)
      }
    }
    accept(t);
    return t;
  }
};

// Length of the longest prefix of s that ends on a whole UTF-8 character (a token can end mid-character).
static size_t utf8_whole(const std::string& s) {
  size_t n = s.size(), i = n;
  for (int back = 0; back < 4 && i > 0; back++) {
    unsigned char c = s[--i];
    if ((c & 0xC0) == 0x80) continue;  // continuation byte: keep looking for the lead byte
    size_t need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    return i + need <= n ? n : i;
  }
  return n;
}

// The KV pool or the context ran out (llama-server's error): a stream's last event, or a 500 body.
static const std::string ctx_full = R"({"error":{"code":500,"message":"Context size has been exceeded.","type":"server_error"}})";

static int serve(Engine& e, int argc, char** argv) {
  std::string host = "127.0.0.1", alias = e.name, draft, rformat = "deepseek", mmproj, chat_tmpl_file; int port = 8090; int spec = -1, mm_threads = 6, img_min = -1, img_max = -1; long long cache_ram = 8192;  // 6: llama-server's default (physical cores)
  double d_temp = 0.8, d_top_p = 0.95, d_min_p = 0.05; int d_top_k = 40; long long d_seed = -1;  // llama-server's defaults
  // as llama-server: the model's own recommendations (GGUF general.sampling.*) replace those defaults; the command line wins
  auto meta = [&](const char* k, double& v) { auto it = e.g.num.find(std::string("general.sampling.") + k); if (it != e.g.num.end()) v = it->second; };
  { double tk = d_top_k; meta("temp", d_temp); meta("top_p", d_top_p); meta("min_p", d_min_p); meta("top_k", tk); d_top_k = (int)tk; }
  for (int i = 3; i + 1 < argc; i += 2) {
    std::string k = argv[i], v = argv[i + 1];
    if (k == "--host") host = v; else if (k == "--port") port = atoi(v.c_str()); else if (k == "--spec") spec = atoi(v.c_str());
    else if (k == "--draft") draft = v; else if (k == "--alias") alias = v;
    else if (k == "--parallel" || k == "--kv-pool" || k == "--mtp") {}  // read at load (main)
    else if (k == "--mmproj") mmproj = v; else if (k == "--mmproj-threads") mm_threads = std::max(1, atoi(v.c_str()));
    else if (k == "--image-min-tokens") img_min = atoi(v.c_str()); else if (k == "--image-max-tokens") img_max = atoi(v.c_str());
    else if (k == "--cache-ram" || k == "-cram") cache_ram = atoll(v.c_str());
    else if (k == "--temp" || k == "--temperature") d_temp = atof(v.c_str()); else if (k == "--top-p") d_top_p = atof(v.c_str());
    else if (k == "--top-k") d_top_k = atoi(v.c_str()); else if (k == "--min-p") d_min_p = atof(v.c_str()); else if (k == "--seed") d_seed = atoll(v.c_str());
    else if (k == "--reasoning-format") { rformat = v; if (v != "deepseek" && v != "none" && v != "auto") die("--reasoning-format: deepseek, auto or none"); }
    else if (k == "--chat-template-file") chat_tmpl_file = v;
    else die(("unknown option " + k).c_str());
  }
  if (spec < 0) spec = draft.empty() ? 1 : 3;  // default: n-gram drafts, plus the draft model when one is given
  if (spec >= 2 && draft.empty()) die("--spec 2/3 need --draft");
  if (!draft.empty() && e.NSLOT > 1) die("--draft needs --parallel 1");
  std::string tmpl_override;
  if (!chat_tmpl_file.empty()) {
    std::ifstream tf(chat_tmpl_file);
    if (!tf) die(("cannot open --chat-template-file " + chat_tmpl_file).c_str());
    tmpl_override.assign((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
  }
  Vocab vocab(argv[2], tmpl_override);
  if (!mmproj.empty()) {
    if (!e.gemma) die("--mmproj: image input is implemented for Gemma 4 only");
    if (!draft.empty()) die("--mmproj: not with --draft (the draft model cannot read image rows)");
    vocab.load_mmproj(mmproj, e.D, mm_threads, img_min, img_max); fprintf(stderr, "vision: %s (CPU, %d threads)\n", mmproj.c_str(), mm_threads);
  }
  Sched S(e);  // one generator per slot, sharing the GPU through S
  std::vector<std::unique_ptr<Generator>> gens;
  for (uint32_t i = 0; i < e.NSLOT; i++) { gens.emplace_back(new Generator(e, spec, draft.empty() ? nullptr : draft.c_str(), &S, i)); gens[i]->lazy_draft = true; }  // lazy: first token before the draft model's catch-up
  Generator& G = *gens[0];
  spec = G.spec;
  if (spec) {  // pass costs measured now, not inside the first request (on slot 0's pages, given back after)
    e.cur_slot = 0;
    if (!S.reserve(0, Engine::VT + 1)) die("KV pool too small");
    G.calibrate(0, 0, 1); e.release(0, 0);
    for (auto& g : gens) { if (g.get() == &G) continue; std::copy(std::begin(G.cost), std::end(G.cost), g->cost); std::copy(std::begin(G.xcost), std::end(G.xcost), g->xcost); std::copy(std::begin(G.alpha), std::end(G.alpha), g->alpha); g->dcost = G.dcost; g->mcost = G.mcost; }
  }
  if (e.NSLOT > 1) { e.prewarm_multi(); if (spec) S.calibrate_multi(); }  // multi-slot passes recorded (no allocation may happen once requests run), timed
  S.drop = [&](uint32_t s) { gens[s]->forget(); };
  S.park = [&](uint32_t s, Parked& p) { return gens[s]->park_save(p); };
  S.park_cap = cache_ram < 0 ? SIZE_MAX : (size_t)cache_ram << 20;  // MiB, as llama-server (-1: no limit, 0: off)
  S.cached = [&](uint32_t s, const std::vector<int32_t>& p) { return gens[s]->cached(p); };
  S.start();
  httplib::Server srv;
  // SO_REUSEADDR (httplib only sets SO_REUSEPORT): start even while the port has TIME_WAIT connections from the last server
  srv.set_socket_options([](socket_t sock) {
    int one = 1; setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one); setsockopt(sock, SOL_SOCKET, SO_REUSEPORT, &one, sizeof one);
  });
  // idle keep-alive connections are left for the client to close (the closing side keeps the TIME_WAIT), so the pool
  // has room for a client's whole connection pool
  srv.set_keep_alive_timeout(3600); srv.set_keep_alive_max_count(1000000);
  srv.new_task_queue = [] { return new httplib::ThreadPool(64); };
  if (pipe(g_sigpipe) == 0) {
    struct sigaction sa{}; sa.sa_handler = on_stop_signal; sigaction(SIGTERM, &sa, nullptr); sigaction(SIGINT, &sa, nullptr);
    std::thread([port] { char c; while (read(g_sigpipe[0], &c, 1) < 0) {} fprintf(stderr, "stopping\n"); reset_port_and_exit(port); }).detach();
  }

  srv.Get("/health", [](const httplib::Request&, httplib::Response& res) { res.set_content("{\"status\":\"ok\"}", "application/json"); });
  // llama-server compatible: POST /tokenize {"content": string | [string | id, ...], "add_special" (false), "parse_special"
  // (true), "with_pieces" (false)} -> {"tokens": [...]}; POST /detokenize {"tokens": [...]} -> {"content": ...}
  auto bad = [](httplib::Response& res, const std::string& m) {
    res.status = 400; res.set_content(json{{"error", {{"message", m}, {"type", "invalid_request_error"}}}}.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
  };
  srv.Post("/tokenize", [&](const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = json::parse(req.body); json out = json::array();
      if (body.contains("content")) {
        const bool add = body.value("add_special", false), parse = body.value("parse_special", true), pieces = body.value("with_pieces", false);
        std::vector<int32_t> toks; const json& c = body["content"];
        if (c.is_string()) toks = vocab.tokenize(c.get<std::string>(), add, parse);
        else if (c.is_array()) {
          bool first = true;
          for (auto& x : c) {
            if (x.is_string()) { auto t = vocab.tokenize(x.get<std::string>(), add && first, parse); toks.insert(toks.end(), t.begin(), t.end()); }
            else if (x.is_number_integer()) toks.push_back(x.get<int32_t>());
            else throw std::runtime_error("content array items must be strings or token ids");
            first = false;
          }
        } else throw std::runtime_error("content must be a string or an array");
        for (int32_t t : toks) {
          if (!pieces) { out.push_back(t); continue; }
          const std::string p = vocab.piece(t); json pj;
          if (utf8_whole(p) == p.size()) pj = p; else { pj = json::array(); for (unsigned char ch : p) pj.push_back((int)ch); }
          out.push_back({{"id", t}, {"piece", pj}});
        }
      }
      res.set_content(json{{"tokens", out}}.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) { bad(res, std::string("bad request: ") + ex.what()); }
  });
  srv.Post("/detokenize", [&](const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = json::parse(req.body); std::string out;
      if (body.contains("tokens")) for (auto& t : body["tokens"]) { const int32_t id = t.get<int32_t>(); if (id < 0 || id >= (int32_t)e.NV) throw std::runtime_error("token id out of range"); out += vocab.piece(id, true); }
      res.set_content(json{{"content", out}}.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) { bad(res, std::string("bad request: ") + ex.what()); }
  });
  // GET /props (llama-server's fields that apply here): which model is loaded, context, slots, template, modalities
  const std::string model_path = argv[2];
  srv.Get("/props", [&, model_path](const httplib::Request&, httplib::Response& res) {
    json j = {{"default_generation_settings", {{"n_ctx", e.maxctx}, {"params", {{"temperature", d_temp}, {"top_p", d_top_p}, {"top_k", d_top_k}, {"min_p", d_min_p}, {"seed", d_seed}}}}},
              {"total_slots", e.NSLOT}, {"model_alias", alias}, {"model_path", model_path},
              {"modalities", {{"vision", vocab.mctx != nullptr}, {"video", false}, {"audio", false}}},
              {"chat_template", vocab.tmpl_source()}, {"build_info", "ours (5060Ti-Inferencemaxxing)"}, {"response_format", json::array({"json_object", "json_schema"})}, {"is_sleeping", false}};
    res.set_content(j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
  });
  srv.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
    json j = {{"object", "list"}, {"data", json::array({{{"id", alias}, {"object", "model"}, {"created", (long)time(nullptr)}, {"owned_by", "ours"}}})}};
    res.set_content(j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
  });

  // A completion prompt as llama-server takes it: a string (tokenized with BOS and special tokens) or an array of token
  // ids and strings.
  auto prompt_tokens = [&](const json& p) {
    std::vector<int32_t> toks;
    if (p.is_string()) return vocab.tokenize(p.get<std::string>());
    if (!p.is_array()) throw std::runtime_error("prompt must be a string or an array of tokens / strings");
    bool first = true;
    for (auto& x : p) {
      if (x.is_number_integer()) { int64_t t = x.get<int64_t>(); if (t < 0 || t >= (int64_t)e.NV) throw std::runtime_error("token id out of range"); toks.push_back((int32_t)t); }
      else if (x.is_string()) { auto t = vocab.tokenize(x.get<std::string>(), first); toks.insert(toks.end(), t.begin(), t.end()); }
      else throw std::runtime_error("prompt array items must be token ids or strings");
      first = false;
    }
    return toks;
  };
  // chat: /v1/chat/completions; else /v1/completions, or llama-server's own /completion (native: n_predict, its response
  // and stream shape). All take cache_prompt (false: no prefix reuse) and ignore_eos.
  auto handle = [&](const httplib::Request& req, httplib::Response& res, bool chat, bool native = false) {
    auto fail = [&](int code, const std::string& msg) {
      res.status = code; res.set_content(json{{"error", {{"message", msg}, {"type", "invalid_request_error"}}}}.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    };
    json body; std::vector<int32_t> prompt; std::shared_ptr<common_chat_session> sess; std::vector<Media> media; bool fmt = false;
    try {
      body = json::parse(req.body);
      if (chat) prompt = vocab.chat(body, common_reasoning_format_from_name(rformat), sess, media, fmt);
      else {
        if (body.contains("response_format") || body.contains("json_schema") || body.contains("grammar")) throw std::runtime_error("response_format / json_schema / grammar: chat completions only");
        prompt = prompt_tokens(body.at("prompt"));
      }
    } catch (const std::exception& ex) { return fail(400, std::string("bad request: ") + ex.what()); }
    if (getenv("OURS_DEBUG_PROMPT")) { fprintf(stderr, "prompt (%zu):", prompt.size()); for (int32_t t : prompt) fprintf(stderr, " %d:%s", t, t >= 0 ? vocab.piece(t, true).c_str() : "<img>"); fprintf(stderr, "\n"); }
    uint32_t room = e.maxctx > prompt.size() + Engine::VT ? e.maxctx - prompt.size() - Engine::VT : 0;
    if (prompt.empty() || room == 0) return fail(400, "prompt is empty or does not fit the context (" + std::to_string(e.maxctx) + " tokens)");
    std::shared_ptr<Constraint> con;  // the answer constrained to the request's JSON schema / grammar
    if (fmt) {
      try { con = std::make_shared<Constraint>(*sess, vocab.v); } catch (const std::exception& ex) { return fail(400, std::string("response_format: ") + ex.what()); }
    }
    uint32_t maxt = room;
    try {
      json mt = body.contains("n_predict") ? body["n_predict"] : body.contains("max_completion_tokens") ? body["max_completion_tokens"] : body.value("max_tokens", json());  // llama-server's order
      if (mt.is_number_integer()) {
        long v = mt.get<long>();
        if (v < 0 && body.contains("n_predict") && !body.contains("max_tokens")) v = room;  // n_predict -1: until the context ends
        if (v < 1) return fail(400, "max_tokens must be >= 1"); maxt = std::min<long>(v, room);
      }
    } catch (...) { return fail(400, "bad max_tokens"); }
    float temp, top_p, min_p; int top_k; long long sd;
    try {
      auto num = [&](const char* k, double d) { return body.contains(k) && !body[k].is_null() ? body[k].get<double>() : d; };
      temp = num("temperature", d_temp); top_p = num("top_p", d_top_p); min_p = num("min_p", d_min_p); top_k = (int)num("top_k", d_top_k); sd = (long long)num("seed", (double)d_seed);
    } catch (...) { return fail(400, "temperature / top_p / top_k / min_p / seed must be numbers"); }
    if (temp < 0) temp = 0;  // llama.cpp: <= 0 is greedy
    if (temp > 5 || top_p <= 0 || top_p > 1 || min_p < 0 || min_p >= 1) return fail(400, "temperature must be <= 5, top_p in (0, 1], min_p in [0, 1)");
    const uint32_t top_k_u = top_k > 0 ? top_k : 0; const uint64_t seed = sd >= 0 ? (uint64_t)sd : (uint64_t)std::random_device{}();
    std::vector<std::string> stops;
    if (body.contains("stop")) {
      if (body["stop"].is_string() && !body["stop"].get<std::string>().empty()) stops.push_back(body["stop"]);
      else if (body["stop"].is_array()) for (auto& x : body["stop"]) if (x.is_string() && !x.get<std::string>().empty()) stops.push_back(x);
    }
    if (sess) for (auto& x : sess->additional_stops()) if (!x.empty()) stops.push_back(x);
    bool reuse = true, ignore_eos = false;
    try { reuse = body.value("cache_prompt", true); ignore_eos = body.value("ignore_eos", false); } catch (...) { return fail(400, "cache_prompt / ignore_eos must be booleans"); }
    bool stream = body.value("stream", false), usage_chunk = stream && body.value("stream_options", json::object()).value("include_usage", false);
    const bool tpt = stream && body.value("timings_per_token", false), progress = stream && body.value("return_progress", false);
    std::string id = (chat ? "chatcmpl-" : "cmpl-") + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    long created = time(nullptr);

    // Runs the generation; out0(delta) gets OpenAI deltas as text becomes final (false = client gone); fin = the final
    // message (chat: content / reasoning_content / tool_calls parsed by the chat session, as llama-server does).
    // The stream provider runs after this handler returns: request state is copied, only server-lifetime objects are referenced.
    // cancel: true once the client is gone (checked before each prompt piece). st.oom / st.cancelled: fin is not set.
    auto usage = [=](const Generator::Stats& st) {
      return json{{"prompt_tokens", prompt.size()}, {"completion_tokens", st.made}, {"total_tokens", prompt.size() + st.made},
                  {"prompt_tokens_details", {{"cached_tokens", st.cached}}}};
    };
    auto timings = [=](const Generator::Stats& st) {  // llama-server's fields (decode rate: tokens after the first)
      const double pn = prompt.size() - st.cached, pms = st.prefill_s * 1e3, dms = st.decode_s * 1e3;
      return json{{"cache_n", st.cached}, {"prompt_n", (int64_t)pn}, {"prompt_ms", pms}, {"prompt_per_token_ms", pn > 0 ? pms / pn : 0.0},
                  {"prompt_per_second", pms > 0 ? pn * 1e3 / pms : 0.0}, {"predicted_n", st.made}, {"predicted_ms", dms},
                  {"predicted_per_token_ms", st.made ? dms / st.made : 0.0}, {"predicted_per_second", st.made > 1 ? (st.made - 1) / st.decode_s : 0.0},
                  {"draft_n", st.drafted}, {"draft_n_accepted", st.accepted}};
    };
    // live (llama-server's timings_per_token / return_progress, which the site sends): every content piece carries the
    // running timings (as "__timings", moved to the chunk's top level by chunk()); side gets prompt_progress chunks
    auto run = [=, &S, &gens, &vocab](const std::function<bool(const json&)>& out0, json& fin, std::string& finish, Generator::Stats& st,
                                      const std::function<bool()>* cancel, bool live = false, const std::function<bool(const json&)>* side = nullptr) {
      common_chat_msg prev; prev.role = "assistant"; std::string all; bool ok2 = true; std::vector<std::string> ids;  // tool call ids by index
      Generator* cur = nullptr;  // this request's generator, once it has a slot
      auto out1 = [&](json d) {
        if (live && cur) { Generator::Stats s = cur->live; s.decode_s = cur->dt0 ? now() - cur->dt0 : 0; d["__timings"] = timings(s); }
        return out0(d);
      };
      auto gen_id = [] {  // as llama-server: 32 random alphanumerics for a tool call the model gave no id
        static const char* a = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"; std::mt19937 g(std::random_device{}());
        std::string r(32, ' '); for (auto& c : r) c = a[g() % 62]; return r;
      };
      auto deltas = [&](common_chat_msg now) {
        if (now.empty()) return;
        now.set_tool_call_ids(ids, gen_id);
        for (auto& d : common_chat_msg_diff::compute_diffs(prev, now)) {
          json delta = json::object();
          if (!d.reasoning_content_delta.empty()) delta["reasoning_content"] = d.reasoning_content_delta;
          if (!d.content_delta.empty()) delta["content"] = d.content_delta;
          if (d.tool_call_index != std::string::npos) {
            json tc = {{"index", d.tool_call_index}};
            if (!d.tool_call_delta.id.empty()) { tc["id"] = d.tool_call_delta.id; tc["type"] = "function"; }
            json fn = json::object();
            if (!d.tool_call_delta.name.empty()) fn["name"] = d.tool_call_delta.name;
            if (!d.tool_call_delta.arguments.empty()) fn["arguments"] = d.tool_call_delta.arguments;
            if (!fn.empty()) tc["function"] = fn;
            delta["tool_calls"] = json::array({tc});
          }
          if (!delta.empty() && !out1(delta)) ok2 = false;
        }
        prev = now;
      };
      auto out = [&](const common_chat_input& d) {  // text with each piece's token id at its first byte (the parser matches tokens)
        if (!sess) { all += d.text; return out1(json{{"content", d.text}}); }
        if (!d.empty()) deltas(sess->feed(d));
        return ok2;
      };
      common_chat_input pend; size_t hold = 0; for (auto& s2 : stops) hold = std::max(hold, s2.size() - 1);
      finish = "length"; bool alive = true, eos = false; std::string sword;
      auto emit0 = [&](int32_t t) {
        // shortcut: ignore_eos keeps going past an end token (llama-server bans them from sampling); enough for load tests
        if (vocab.eog(t) && !ignore_eos) { finish = "stop"; eos = true; return false; }
        pend.append(vocab.piece(t), t);
        for (auto& s2 : stops) { size_t f = pend.text.find(s2); if (f != std::string::npos) { pend.truncate(f); finish = "stop"; sword = s2; } }
        size_t ok = utf8_whole(pend.text);
        if (finish != "stop") ok = ok > hold ? utf8_whole(pend.text.substr(0, ok - hold)) : 0;  // keep a possible stop-string start
        if (ok) { common_chat_input d = pend.substr(0, ok); pend = pend.substr(ok); if (!out(d)) alive = false; }
        return finish != "stop" && alive;
      };
      // a throw while sending (chat parser, a write) must not skip generate's ending (Qwen3.5 commit, page release): stop
      // the generation cleanly, then rethrow
      std::exception_ptr eerr;
      auto emit = [&](int32_t t) { try { return emit0(t); } catch (...) { eerr = std::current_exception(); return false; } };
      Sampler smp(temp, top_p, top_k_u, seed, min_p);
      if (con) smp.custom = [con](Sampler& s, const float* lo, uint32_t nv) { return con->pick(s, lo, nv); };
      {
        struct SlotGuard { Sched& S; uint32_t s; ~SlotGuard() { S.release(s); } } g{S, S.acquire(prompt)};  // waits for a free slot
        cur = gens[g.s].get(); uint32_t shown = UINT32_MAX;
        const std::function<void()> poll = [&] {  // "Reading... N%": how much of the prompt is processed, about 10 times a second
          const uint32_t d = cur->pdone; if (d == shown || !side) return; shown = d;
          (*side)(json{{"prompt_progress", {{"total", prompt.size()}, {"cache", cur->live.cached}, {"processed", d}, {"time_ms", (int64_t)((now() - cur->pt0) * 1e3)}}}});
        };
        st = cur->generate(prompt, maxt, emit, temp > 0 || con ? &smp : nullptr, reuse, cancel, side ? &poll : nullptr, &media);
      }
      if (eerr) std::rethrow_exception(eerr);
      if (st.oom || st.cancelled) return;
      if (!sess) {
        if (alive && !pend.empty()) out(pend);
        fin = json{{"text", all}, {"stop_type", eos ? "eos" : !sword.empty() ? "word" : "limit"}, {"stopping_word", sword}}; return;
      }
      common_chat_msg last = sess->finish(alive ? pend : common_chat_input());
      last.set_tool_call_ids(ids, gen_id);
      if (alive) deltas(last);
      fin = json::parse(last.to_json_oaicompat().dump());
      if (!last.tool_calls.empty() && finish == "stop") finish = "tool_calls";
    };
    auto native_final = [=](const json& fin, const Generator::Stats& st, const std::string& content) {  // llama-server /completion
      return json{{"index", 0}, {"content", content}, {"tokens", json::array()}, {"id_slot", 0}, {"stop", true}, {"model", alias},
                  {"tokens_predicted", st.made}, {"tokens_evaluated", prompt.size()}, {"tokens_cached", st.cached},
                  {"generation_settings", {{"n_predict", maxt}, {"temperature", temp}, {"top_k", top_k}, {"top_p", top_p}, {"min_p", min_p}, {"ignore_eos", ignore_eos}}},
                  {"has_new_line", content.find('\n') != std::string::npos}, {"truncated", false},
                  {"stop_type", fin.value("stop_type", "limit")}, {"stopping_word", fin.value("stopping_word", "")}, {"timings", timings(st)}};
    };
    auto chunk = [=](json delta, const json& fin) {
      json c = {{"id", id}, {"object", chat ? "chat.completion.chunk" : "text_completion"}, {"created", created}, {"model", alias}};
      if (delta.contains("__timings")) { c["timings"] = delta["__timings"]; delta.erase("__timings"); }
      c["choices"] = json::array({chat ? json{{"index", 0}, {"delta", delta}, {"finish_reason", fin}}
                                       : json{{"index", 0}, {"text", delta.value("content", "")}, {"finish_reason", fin}}});
      return "data: " + c.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
    };

    // non-stream: stopped (oom: 500) instead of answered
    auto ended = [&](const Generator::Stats& st) { if (st.oom) { res.status = 500; res.set_content(ctx_full, "application/json"); } return st.oom || st.cancelled; };
    if (native && !stream) {
      json fin; std::string finish; Generator::Stats st;
      run([](const json&) { return true; }, fin, finish, st, &req.is_connection_closed);
      if (ended(st)) return;
      res.set_content(native_final(fin, st, fin.value("text", "")).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
      return;
    }
    if (native) {  // llama-server's stream: {"content", "stop": false} pieces, then the final object (no [DONE])
      res.set_header("Cache-Control", "no-cache");
      res.set_chunked_content_provider("text/event-stream", [=](size_t, httplib::DataSink& sink) {
        auto send = [&](const json& j) { std::string s2 = "data: " + j.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n"; return sink.write(s2.data(), s2.size()); };
        json fin; std::string finish; Generator::Stats st; const std::function<bool()> gone = [&] { return !sink.is_writable(); };
        const std::function<bool(const json&)> side = [&](const json& j) { return send(j); };
        try { run([&](const json& d) { json c = {{"index", 0}, {"content", d.value("content", "")}, {"tokens", json::array()}, {"stop", false}, {"id_slot", 0}};
                                       if (d.contains("__timings")) c["timings"] = d["__timings"]; return send(c); }, fin, finish, st, &gone, tpt, progress ? &side : nullptr); }
        catch (const std::exception& ex) { send(json{{"error", {{"code", 500}, {"message", ex.what()}, {"type", "server_error"}}}}); sink.done(); return true; }
        if (st.oom) send(json::parse(ctx_full));
        if (st.oom || st.cancelled) { sink.done(); return true; }
        send(native_final(fin, st, "")); sink.done();
        return true;
      });
      return;
    }
    if (!stream) {
      json fin; std::string finish; Generator::Stats st;
      run([](const json&) { return true; }, fin, finish, st, &req.is_connection_closed);
      if (ended(st)) return;
      json j = {{"id", id}, {"object", chat ? "chat.completion" : "text_completion"}, {"created", created}, {"model", alias},
                {"usage", usage(st)}, {"timings", timings(st)}};
      j["choices"] = json::array({chat ? json{{"index", 0}, {"message", fin}, {"finish_reason", finish}}
                                       : json{{"index", 0}, {"text", fin["text"]}, {"finish_reason", finish}}});
      res.set_content(j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
      return;
    }
    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider("text/event-stream", [=](size_t, httplib::DataSink& sink) {
      auto send = [&](const std::string& s2) { return sink.write(s2.data(), s2.size()); };
      if (chat && !send(chunk({{"role", "assistant"}, {"content", ""}}, nullptr))) { sink.done(); return true; }
      json fin; std::string finish; Generator::Stats st; const std::function<bool()> gone = [&] { return !sink.is_writable(); };
      // a throw here (e.g. the chat parser on output cut mid tool call) would only drop the connection: an error event instead
      const std::function<bool(const json&)> side = [&](const json& j) {
        json c = {{"id", id}, {"object", chat ? "chat.completion.chunk" : "text_completion"}, {"created", created}, {"model", alias}, {"choices", json::array()}};
        c.update(j); return send("data: " + c.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n");
      };
      try { run([&](const json& d) { return send(chunk(d, nullptr)); }, fin, finish, st, &gone, tpt, progress ? &side : nullptr); }
      catch (const std::exception& ex) {
        send("data: " + json{{"error", {{"code", 500}, {"message", ex.what()}, {"type", "server_error"}}}}.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n");
        sink.done(); return true;
      }
      if (st.oom) send("data: " + ctx_full + "\n\n");
      if (st.oom || st.cancelled) { sink.done(); return true; }
      send(chunk(json::object(), finish));
      if (usage_chunk) {
        json u = {{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", alias}, {"choices", json::array()},
                  {"usage", usage(st)}, {"timings", timings(st)}};
        send("data: " + u.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n");
      }
      send("data: [DONE]\n\n"); sink.done();
      return true;
    });
  };
  srv.Post("/v1/chat/completions", [&](const httplib::Request& q, httplib::Response& r) { handle(q, r, true); });
  srv.Post("/v1/completions", [&](const httplib::Request& q, httplib::Response& r) { handle(q, r, false); });
  for (const char* path : {"/completion", "/completions"}) srv.Post(path, [&](const httplib::Request& q, httplib::Response& r) { handle(q, r, false, true); });
  srv.set_payload_max_length(8 << 20);
  fprintf(stderr, "listening on http://%s:%d (model %s, spec %d, ctx %u, %u slots)\n", host.c_str(), port, alias.c_str(), spec, e.maxctx, e.NSLOT);
  if (!srv.listen(host, port)) die("cannot listen");
  return 0;
}
