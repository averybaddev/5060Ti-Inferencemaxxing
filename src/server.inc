// OpenAI-compatible HTTP server (Step 6, ported from 6400LLMaxxing). Built into ours-server only (OURS_SERVER), included by engine.cu.
// Tokenizer from libllama (vocabulary only, no weights), chat template from libllama-common (Jinja, as llama-server; template
// text is tokenized with special tokens, user text without); HTTP is cpp-httplib, JSON nlohmann.
//   ours-server serve <model.gguf> [--host 127.0.0.1] [--port 8090] [--spec 0-3] [--draft D.gguf] [--alias name]
//   (--spec default: 1 n-gram, or 3 n-gram + draft model when --draft is given)
//   [--reasoning-format deepseek|none] (default deepseek: a <think> block goes to reasoning_content, as llama-server does)
// Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions (stream or not).
// Sampling as llama-server: request fields temperature / top_k / top_p / min_p / seed, defaults from the command line
// (--temp 0.8 --top-k 40 --top-p 0.95 --min-p 0.05, llama-server's own); temperature 0: greedy. Speculative decoding in both.
// One generation at a time; consecutive requests reuse the KV cache for their common prefix.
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
  // Renders body.messages with the model's chat template and tokenizes it; text = the rendered prompt. Template options as
  // llama-server takes them: every chat_template_kwargs key goes to the template; enable_thinking (bool) switches thinking;
  // reasoning_effort (OpenAI field) goes to the template, checked against its levels, "none" = no thinking.
  // Throws on bad input (caught -> 400).
  std::vector<int32_t> chat(const json& body, std::string& text) {
    if (!tmpls) tmpls = common_chat_templates_init(m, "");
    const json& msgs = body.at("messages");
    common_chat_templates_inputs in; in.use_jinja = true; in.add_generation_prompt = true; in.enable_thinking = true;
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
      const auto caps = common_chat_templates_get_caps(tmpls.get());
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
    if (!msgs.is_array()) throw std::runtime_error("messages must be an array");
    for (auto& mm : msgs) {
      common_chat_msg cm; cm.role = mm.at("role").get<std::string>();
      const json& c = mm.at("content");
      if (c.is_string()) cm.content = c.get<std::string>();
      else if (c.is_array()) { for (auto& part : c) if (part.value("type", "") == "text") cm.content += part.value("text", ""); }
      else if (!c.is_null()) throw std::runtime_error("content must be a string or an array of parts");
      in.messages.push_back(cm);
    }
    common_chat_params p = common_chat_templates_apply(tmpls.get(), in);
    std::vector<int32_t> toks; text.clear(); bool first = true;
    for (auto& part : p.prompt.parts) {
      text += part.text;
      int n = -llama_tokenize(v, part.text.data(), part.text.size(), nullptr, 0, first, !part.is_input);
      std::vector<int32_t> t(std::max(n, 0));
      if (n > 0 && llama_tokenize(v, part.text.data(), part.text.size(), t.data(), n, first, !part.is_input) != n) throw std::runtime_error("tokenize failed");
      toks.insert(toks.end(), t.begin(), t.end()); first = false;
    }
    return toks;
  }
  bool eog(int32_t t) { return llama_vocab_is_eog(v, t); }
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

// Splits a reply into reasoning (<think> ... </think>) and content, as llama-server's --reasoning-format deepseek does.
// Pieces arrive in order; a possible tag start is held back until the next piece decides it.
struct ThinkSplit {
  bool think, started = false, lstrip = false; std::string buf;  // lstrip: drop newlines right after </think>
  explicit ThinkSplit(bool open) : think(open) {}  // open: the prompt already opened the block (Qwen3 / Qwen3.5 templates)
  template <class Out> void put(const std::string& d, Out out, bool last = false) {  // out(text, reasoning?)
    buf += d;
    for (;;) {
      if (!started && !think) {  // the reply itself may open the block (after leading whitespace)
        size_t w = buf.find_first_not_of(" \n"); if (w == std::string::npos) { if (last) break; return; }
        std::string r = buf.substr(w);
        if (r.compare(0, 7, "<think>") == 0) { buf = r.substr(7); think = true; started = true; continue; }
        if (!last && std::string("<think>").compare(0, r.size(), r) == 0) return;  // could still become the tag
        started = true;
      }
      if (think) {
        size_t f = buf.find("</think>");
        if (f != std::string::npos) {
          if (f) out(buf.substr(0, f), true);
          buf.erase(0, f + 8); think = false; started = true; lstrip = true;
          continue;
        }
        size_t keep = last ? 0 : std::min<size_t>(7, buf.size()), n = utf8_whole(buf.substr(0, buf.size() - keep));
        if (n) { out(buf.substr(0, n), true); buf.erase(0, n); }
        return;
      }
      break;
    }
    if (lstrip) { size_t w = buf.find_first_not_of('\n'); if (w == std::string::npos) { buf.clear(); return; } buf.erase(0, w); lstrip = false; }
    if (!buf.empty()) { out(buf, false); buf.clear(); }
  }
};

// ours-server thinktest: ThinkSplit gives the same split however the reply is cut into pieces.
static int thinktest() {
  struct Case { bool open; std::string in, r, c; };
  std::vector<Case> cs = {{true, "plan it\n</think>\n\nAnswer: 42", "plan it\n", "Answer: 42"},
                          {false, "\n<think>why</think>Yes", "why", "Yes"},
                          {false, "No tags here <think> inline", "", "No tags here <think> inline"},
                          {true, "unfinished thought", "unfinished thought", ""},
                          {false, "<thi", "", "<thi"}};
  int bad = 0;
  for (auto& c : cs)
    for (size_t a = 0; a <= c.in.size(); a++) for (size_t b = a; b <= c.in.size(); b++) {
      ThinkSplit ts(c.open); std::string r, t;
      auto o = [&](const std::string& x, bool isr) { (isr ? r : t) += x; };
      ts.put(c.in.substr(0, a), o); ts.put(c.in.substr(a, b - a), o); ts.put(c.in.substr(b), o, true);
      if (r != c.r || t != c.c) { if (!bad++) fprintf(stderr, "thinktest: '%s' cut %zu/%zu -> r='%s' c='%s'\n", c.in.c_str(), a, b, r.c_str(), t.c_str()); }
    }
  printf("thinktest: %s\n", bad ? "FAIL" : "ok");
  return bad ? 1 : 0;
}

static int serve(Engine& e, int argc, char** argv) {
  std::string host = "127.0.0.1", alias = e.name, draft, rformat = "deepseek"; int port = 8090; int spec = -1;
  double d_temp = 0.8, d_top_p = 0.95, d_min_p = 0.05; int d_top_k = 40; long long d_seed = -1;  // llama-server's defaults
  for (int i = 3; i + 1 < argc; i += 2) {
    std::string k = argv[i], v = argv[i + 1];
    if (k == "--host") host = v; else if (k == "--port") port = atoi(v.c_str()); else if (k == "--spec") spec = atoi(v.c_str());
    else if (k == "--draft") draft = v; else if (k == "--alias") alias = v;
    else if (k == "--temp" || k == "--temperature") d_temp = atof(v.c_str()); else if (k == "--top-p") d_top_p = atof(v.c_str());
    else if (k == "--top-k") d_top_k = atoi(v.c_str()); else if (k == "--min-p") d_min_p = atof(v.c_str()); else if (k == "--seed") d_seed = atoll(v.c_str());
    else if (k == "--reasoning-format") { rformat = v; if (v != "deepseek" && v != "none") die("--reasoning-format: deepseek or none"); }
    else die(("unknown option " + k).c_str());
  }
  if (spec < 0) spec = draft.empty() ? 1 : 3;  // default: n-gram drafts, plus the draft model when one is given
  if (spec >= 2 && draft.empty()) die("--spec 2/3 need --draft");
  Vocab vocab(argv[2]);
  Generator G(e, spec, draft.empty() ? nullptr : draft.c_str());
  G.lazy_draft = true;  // first token before the draft model's catch-up
  if (spec) G.calibrate(0, 0, 1);  // pass costs measured now, not inside the first request (the KV cache is empty)
  std::mutex mu;  // one generation at a time (one GPU, one KV cache)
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
    res.status = 400; res.set_content(json{{"error", {{"message", m}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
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
      res.set_content(json{{"tokens", out}}.dump(), "application/json");
    } catch (const std::exception& ex) { bad(res, std::string("bad request: ") + ex.what()); }
  });
  srv.Post("/detokenize", [&](const httplib::Request& req, httplib::Response& res) {
    try {
      const json body = json::parse(req.body); std::string out;
      if (body.contains("tokens")) for (auto& t : body["tokens"]) { const int32_t id = t.get<int32_t>(); if (id < 0 || id >= (int32_t)e.NV) throw std::runtime_error("token id out of range"); out += vocab.piece(id, true); }
      res.set_content(json{{"content", out}}.dump(), "application/json");
    } catch (const std::exception& ex) { bad(res, std::string("bad request: ") + ex.what()); }
  });
  // GET /props (llama-server's fields that apply here): which model is loaded, context, slots, template, modalities
  const std::string model_path = argv[2];
  srv.Get("/props", [&, model_path](const httplib::Request&, httplib::Response& res) {
    json j = {{"default_generation_settings", {{"n_ctx", e.maxctx}, {"params", {{"temperature", d_temp}, {"top_p", d_top_p}, {"top_k", d_top_k}, {"min_p", d_min_p}, {"seed", d_seed}}}}},
              {"total_slots", 1}, {"model_alias", alias}, {"model_path", model_path},
              {"modalities", {{"vision", false}, {"video", false}, {"audio", false}}},
              {"chat_template", vocab.tmpl_source()}, {"build_info", "ours (5060Ti-Inferencemaxxing)"}, {"is_sleeping", false}};
    res.set_content(j.dump(), "application/json");
  });
  srv.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
    json j = {{"object", "list"}, {"data", json::array({{{"id", alias}, {"object", "model"}, {"created", (long)time(nullptr)}, {"owned_by", "ours"}}})}};
    res.set_content(j.dump(), "application/json");
  });

  auto handle = [&](const httplib::Request& req, httplib::Response& res, bool chat) {
    auto fail = [&](int code, const std::string& msg) {
      res.status = code; res.set_content(json{{"error", {{"message", msg}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
    };
    json body; std::string text; std::vector<int32_t> prompt;
    try {
      body = json::parse(req.body);
      if (chat) prompt = vocab.chat(body, text); else { text = body.at("prompt").get<std::string>(); prompt = vocab.tokenize(text); }
    } catch (const std::exception& ex) { return fail(400, std::string("bad request: ") + ex.what()); }
    uint32_t room = e.maxctx > prompt.size() + Engine::VT ? e.maxctx - prompt.size() - Engine::VT : 0;
    if (prompt.empty() || room == 0) return fail(400, "prompt is empty or does not fit the context (" + std::to_string(e.maxctx) + " tokens)");
    uint32_t maxt = room;
    try {
      json mt = body.contains("max_completion_tokens") ? body["max_completion_tokens"] : body.value("max_tokens", json());
      if (mt.is_number_integer()) { long v = mt.get<long>(); if (v < 1) return fail(400, "max_tokens must be >= 1"); maxt = std::min<long>(v, room); }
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
    bool stream = body.value("stream", false), usage_chunk = stream && body.value("stream_options", json::object()).value("include_usage", false);
    std::string id = (chat ? "chatcmpl-" : "cmpl-") + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    long created = time(nullptr);

    // Runs the generation; out(delta) gets text pieces as they become final (false = client gone).
    // the stream provider runs after this handler returns: request state is copied, only server-lifetime objects are referenced
    // chat with --reasoning-format deepseek: the <think> block goes to out(text, true) (reasoning_content), the rest to out(text, false)
    std::string tail = text.substr(text.size() > 16 ? text.size() - 16 : 0); while (!tail.empty() && (tail.back() == '\n' || tail.back() == ' ')) tail.pop_back();
    bool split = chat && rformat == "deepseek", opened = tail.size() >= 7 && tail.compare(tail.size() - 7, 7, "<think>") == 0;
    auto run = [=, &mu, &G, &vocab](const std::function<bool(const std::string&, bool)>& out0, std::string& all, std::string& rall, std::string& finish, Generator::Stats& st) {
      ThinkSplit ts(opened); bool ok2 = true;
      auto out = [&](const std::string& d, bool last = false) {
        if (!split) { all += d; return out0(d, false); }
        ts.put(d, [&](const std::string& x, bool r) { (r ? rall : all) += x; if (!out0(x, r)) ok2 = false; }, last);
        return ok2;
      };
      std::lock_guard<std::mutex> lk(mu);
      std::string pend; size_t hold = 0; for (auto& s2 : stops) hold = std::max(hold, s2.size() - 1);
      finish = "length"; bool alive = true;
      auto emit = [&](int32_t t) {
        if (vocab.eog(t)) { finish = "stop"; return false; }
        pend += vocab.piece(t);
        for (auto& s2 : stops) { size_t f = pend.find(s2); if (f != std::string::npos) { pend.resize(f); finish = "stop"; } }
        size_t ok = utf8_whole(pend);
        if (finish != "stop") ok = ok > hold ? utf8_whole(pend.substr(0, ok - hold)) : 0;  // keep a possible stop-string start
        if (ok) { std::string d = pend.substr(0, ok); pend.erase(0, ok); if (!out(d)) alive = false; }
        return finish != "stop" && alive;
      };
      Sampler smp(temp, top_p, top_k_u, seed, min_p);
      st = G.generate(prompt, maxt, emit, temp > 0 ? &smp : nullptr);
      if (alive) out(pend, true);  // the rest, and whatever the splitter held back
    };
    auto usage = [=](const Generator::Stats& st) {
      return json{{"prompt_tokens", prompt.size()}, {"completion_tokens", st.made}, {"total_tokens", prompt.size() + st.made},
                  {"prompt_tokens_details", {{"cached_tokens", st.cached}}}};
    };
    auto timings = [=](const Generator::Stats& st) {
      return json{{"prompt_n", prompt.size() - st.cached}, {"prompt_ms", st.prefill_s * 1e3}, {"predicted_n", st.made},
                  {"predicted_ms", st.decode_s * 1e3}, {"predicted_per_second", st.made > 1 ? (st.made - 1) / st.decode_s : 0.0},
                  {"draft_n", st.drafted}, {"draft_n_accepted", st.accepted}};
    };
    auto chunk = [=](const json& delta, const json& fin) {
      json c = {{"id", id}, {"object", chat ? "chat.completion.chunk" : "text_completion"}, {"created", created}, {"model", alias}};
      c["choices"] = json::array({chat ? json{{"index", 0}, {"delta", delta}, {"finish_reason", fin}}
                                       : json{{"index", 0}, {"text", delta.value("content", "")}, {"finish_reason", fin}}});
      return "data: " + c.dump() + "\n\n";
    };

    if (!stream) {
      std::string all, rall, finish; Generator::Stats st;
      run([](const std::string&, bool) { return true; }, all, rall, finish, st);
      json j = {{"id", id}, {"object", chat ? "chat.completion" : "text_completion"}, {"created", created}, {"model", alias},
                {"usage", usage(st)}, {"timings", timings(st)}};
      j["choices"] = json::array({chat ? json{{"index", 0}, {"message", rall.empty() ? json{{"role", "assistant"}, {"content", all}} : json{{"role", "assistant"}, {"content", all}, {"reasoning_content", rall}}}, {"finish_reason", finish}}
                                       : json{{"index", 0}, {"text", all}, {"finish_reason", finish}}});
      res.set_content(j.dump(), "application/json");
      return;
    }
    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider("text/event-stream", [=](size_t, httplib::DataSink& sink) {
      auto send = [&](const std::string& s2) { return sink.write(s2.data(), s2.size()); };
      if (chat && !send(chunk({{"role", "assistant"}, {"content", ""}}, nullptr))) { sink.done(); return true; }
      std::string all, rall, finish; Generator::Stats st;
      run([&](const std::string& d, bool r) { return send(chunk({{r ? "reasoning_content" : "content", d}}, nullptr)); }, all, rall, finish, st);
      send(chunk(json::object(), finish));
      if (usage_chunk) {
        json u = {{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", alias}, {"choices", json::array()},
                  {"usage", usage(st)}, {"timings", timings(st)}};
        send("data: " + u.dump() + "\n\n");
      }
      send("data: [DONE]\n\n"); sink.done();
      return true;
    });
  };
  srv.Post("/v1/chat/completions", [&](const httplib::Request& q, httplib::Response& r) { handle(q, r, true); });
  srv.Post("/v1/completions", [&](const httplib::Request& q, httplib::Response& r) { handle(q, r, false); });
  srv.set_payload_max_length(8 << 20);
  fprintf(stderr, "listening on http://%s:%d (model %s, spec %d, ctx %u)\n", host.c_str(), port, alias.c_str(), spec, e.maxctx);
  if (!srv.listen(host, port)) die("cannot listen");
  return 0;
}
