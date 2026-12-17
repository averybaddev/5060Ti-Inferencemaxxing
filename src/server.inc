// OpenAI-compatible HTTP server (Step 6, ported from 6400LLMaxxing's, minus images). Built into ours-server only (OURS_SERVER), included by engine.cu.
// Tokenizer from libllama (vocabulary only, no weights), chat template from libllama-common (Jinja, as llama-server; the
// rendered prompt is tokenized as one string with special tokens, as llama-server does); HTTP is cpp-httplib, JSON nlohmann.
//   ours-server serve <model.gguf> [--host 127.0.0.1] [--port 8090] [--spec 0-3] [--draft D.gguf] [--alias name]
//   (--spec default: 1 n-gram, or 3 n-gram + draft model when --draft is given)
//   [--reasoning-format deepseek|none] (default deepseek: a <think> block goes to reasoning_content, as llama-server does)
//   No image input: --mmproj is refused at start, image / audio / video content parts with a 400.
//   [--parallel N] (default 1, read by main before load) generations at once, sharing one KV pool of OURS_CTX x N positions;
//   one sequence may use the whole pool (llama-server -kvu). [--kv-pool tokens] is accepted and ignored. Their decode steps
//   run as one batched pass; speculation only while one runs. A request waits while all slots are busy.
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
#undef die  // common.h's macro would shadow the engine's die()
#include <mutex>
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
  explicit Vocab(const char* path) {
    llama_backend_init();
    llama_model_params p = llama_model_default_params(); p.vocab_only = true;
    m = llama_model_load_from_file(path, p); if (!m) die("tokenizer: cannot load vocabulary");
    v = llama_model_get_vocab(m);
    const char* t = llama_model_chat_template(m, nullptr); tmpl = t ? t : "chatml";
    tmpls = common_chat_templates_init(m, "");  // once, here: request threads only read it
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
  std::vector<int32_t> chat(const json& body, common_reasoning_format rf, std::shared_ptr<common_chat_session>& sess) {
    if (!tmpls) tmpls = common_chat_templates_init(m, "");
    const auto caps = common_chat_templates_get_caps(tmpls.get());
    common_chat_templates_inputs in; in.use_jinja = true; in.add_generation_prompt = true; in.enable_thinking = true; in.reasoning_format = rf;
    if (!body.contains("messages") || !body["messages"].is_array()) throw std::runtime_error("messages must be an array");
    no_media(body["messages"]);
    in.messages = common_chat_msgs_parse_oaicompat(common_json::parse(body["messages"].dump()));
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
    return tokenize(sess->prompt().str(), true, true);
  }
  bool eog(int32_t t) { return llama_vocab_is_eog(v, t); }
  // No image / audio / video input in this engine: such content parts are a clear 400 (llama-server's wording).
  static void no_media(const json& msgs) {
    for (auto& msg : msgs) {
      if (!msg.is_object() || !msg.contains("content") || !msg["content"].is_array()) continue;
      for (auto& part : msg["content"]) {
        const std::string type = part.is_object() ? part.value("type", "") : "";
        if (type == "input_audio" || type == "input_video" || type == "video_url") throw std::runtime_error("audio / video input is not supported");
        if (type == "image_url") throw std::runtime_error("image input is not supported - hint: if this is unexpected, you may need to provide the mmproj");
      }
    }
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
  std::string host = "127.0.0.1", alias = e.name, draft, rformat = "deepseek"; int port = 8090; int spec = -1;
  double d_temp = 0.8, d_top_p = 0.95, d_min_p = 0.05; int d_top_k = 40; long long d_seed = -1;  // llama-server's defaults
  // as llama-server: the model's own recommendations (GGUF general.sampling.*) replace those defaults; the command line wins
  auto meta = [&](const char* k, double& v) { auto it = e.g.num.find(std::string("general.sampling.") + k); if (it != e.g.num.end()) v = it->second; };
  { double tk = d_top_k; meta("temp", d_temp); meta("top_p", d_top_p); meta("min_p", d_min_p); meta("top_k", tk); d_top_k = (int)tk; }
  for (int i = 3; i + 1 < argc; i += 2) {
    std::string k = argv[i], v = argv[i + 1];
    if (k == "--host") host = v; else if (k == "--port") port = atoi(v.c_str()); else if (k == "--spec") spec = atoi(v.c_str());
    else if (k == "--draft") draft = v; else if (k == "--alias") alias = v;
    else if (k == "--parallel" || k == "--kv-pool" || k == "--mtp") {}  // read at load (main)
    else if (k == "--mmproj") die("--mmproj: image input is not supported by this engine");
    else if (k == "--mmproj-threads" || k == "--image-min-tokens" || k == "--image-max-tokens") {}  // only mean something with --mmproj
    else if (k == "--temp" || k == "--temperature") d_temp = atof(v.c_str()); else if (k == "--top-p") d_top_p = atof(v.c_str());
    else if (k == "--top-k") d_top_k = atoi(v.c_str()); else if (k == "--min-p") d_min_p = atof(v.c_str()); else if (k == "--seed") d_seed = atoll(v.c_str());
    else if (k == "--reasoning-format") { rformat = v; if (v != "deepseek" && v != "none" && v != "auto") die("--reasoning-format: deepseek, auto or none"); }
    else die(("unknown option " + k).c_str());
  }
  if (spec < 0) spec = draft.empty() ? 1 : 3;  // default: n-gram drafts, plus the draft model when one is given
  if (spec >= 2 && draft.empty()) die("--spec 2/3 need --draft");
  if (!draft.empty() && e.NSLOT > 1) die("--draft needs --parallel 1");
  Vocab vocab(argv[2]);
  Sched S(e);  // one generator per slot, sharing the GPU through S
  std::vector<std::unique_ptr<Generator>> gens;
  for (uint32_t i = 0; i < e.NSLOT; i++) { gens.emplace_back(new Generator(e, spec, draft.empty() ? nullptr : draft.c_str(), &S, i)); gens[i]->lazy_draft = true; }  // lazy: first token before the draft model's catch-up
  Generator& G = *gens[0];
  spec = G.spec;
  if (spec) {  // pass costs measured now, not inside the first request (on slot 0's pages, given back after)
    e.cur_slot = 0;
    if (!S.reserve(0, Engine::VT + 1)) die("KV pool too small");
    G.calibrate(0, 0, 1); e.release(0, 0);
    for (auto& g : gens) { if (g.get() == &G) continue; std::copy(std::begin(G.cost), std::end(G.cost), g->cost); std::copy(std::begin(G.alpha), std::end(G.alpha), g->alpha); g->dcost = G.dcost; }
  }
  if (e.NSLOT > 1) e.prewarm_multi();  // multi-slot passes recorded now (no allocation may happen once requests run)
  S.drop = [&](uint32_t s) { gens[s]->forget(); };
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
              {"modalities", {{"vision", false}, {"video", false}, {"audio", false}}},
              {"chat_template", vocab.tmpl_source()}, {"build_info", "ours (5060Ti-Inferencemaxxing)"}, {"is_sleeping", false}};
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
    json body; std::vector<int32_t> prompt; std::shared_ptr<common_chat_session> sess;
    try {
      body = json::parse(req.body);
      if (chat) prompt = vocab.chat(body, common_reasoning_format_from_name(rformat), sess); else prompt = prompt_tokens(body.at("prompt"));
    } catch (const std::exception& ex) { return fail(400, std::string("bad request: ") + ex.what()); }
    if (getenv("OURS_DEBUG_PROMPT")) { fprintf(stderr, "prompt (%zu):", prompt.size()); for (int32_t t : prompt) fprintf(stderr, " %d:%s", t, vocab.piece(t, true).c_str()); fprintf(stderr, "\n"); }
    uint32_t room = e.maxctx > prompt.size() + Engine::VT ? e.maxctx - prompt.size() - Engine::VT : 0;
    if (prompt.empty() || room == 0) return fail(400, "prompt is empty or does not fit the context (" + std::to_string(e.maxctx) + " tokens)");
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
      if (body["stop"].is_string()) stops.push_back(body["stop"]);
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
      {
        struct SlotGuard { Sched& S; uint32_t s; ~SlotGuard() { S.release(s); } } g{S, S.acquire(prompt)};  // waits for a free slot
        cur = gens[g.s].get(); uint32_t shown = UINT32_MAX;
        const std::function<void()> poll = [&] {  // "Reading... N%": how much of the prompt is processed, about 10 times a second
          const uint32_t d = cur->pdone; if (d == shown || !side) return; shown = d;
          (*side)(json{{"prompt_progress", {{"total", prompt.size()}, {"cache", cur->live.cached}, {"processed", d}, {"time_ms", (int64_t)((now() - cur->pt0) * 1e3)}}}});
        };
        st = cur->generate(prompt, maxt, emit, temp > 0 ? &smp : nullptr, reuse, cancel, side ? &poll : nullptr);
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
