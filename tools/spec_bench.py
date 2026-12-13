#!/usr/bin/env python3
"""Speculative decoding: ours (`build/ours gen`, spec modes) vs llama-server (its speculative types), greedy, same
prompt tokens (tools/prompts/*.tok, Qwen3 tokenizer), median of --reps runs, fresh llama-server per config.
  tools/spec_bench.py --model M.gguf --draft D.gguf [--prompts code_edit,summarize,story] [--n 256] [--reps 3]"""
import argparse, json, os, socket, statistics, subprocess, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LLAMA = Path.home() / "llama.cpp-b12845/build-cuda13/bin/llama-server"


def ours(a, spec, prompt):
    env = dict(os.environ, OURS_CTX="3072", OURS_DRAFT_MODEL=a.draft)
    p = subprocess.run([str(ROOT / "build/ours"), "gen", a.model, str(ROOT / f"tools/prompts/{prompt}.tok"), str(a.n), spec],
                       capture_output=True, text=True, env=env, check=True)
    r = json.loads(p.stdout.strip().splitlines()[-1])
    return r["tok_s"], r["n_gen"], f'{r["accepted"]}/{r["drafted"]}'


class Server:
    def __init__(self, a, extra):
        s = socket.socket(); s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]; s.close()
        self.p = subprocess.Popen([str(LLAMA), "-m", a.model, "-ngl", "99", "-fa", "on", "-c", "3072", "-np", "1", "--host", "127.0.0.1",
                                   "--port", str(self.port), *extra], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(240):
            try:
                if json.load(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2)).get("status") == "ok": return
            except Exception: pass
            if self.p.poll() is not None: raise RuntimeError("llama-server exited")
            time.sleep(0.5)
        raise RuntimeError("llama-server did not start")

    def gen(self, prompt, n):
        toks = [int(t) for t in (ROOT / f"tools/prompts/{prompt}.tok").read_text().split()]
        body = json.dumps({"prompt": toks, "n_predict": n, "cache_prompt": False, "temperature": 0, "top_k": 1}).encode()
        r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{self.port}/completion", body, {"Content-Type": "application/json"}), timeout=600))
        t = r["timings"]
        return t["predicted_per_second"], t["predicted_n"], f'{t.get("draft_n_accepted", 0)}/{t.get("draft_n", 0)}'

    def close(self):
        self.p.terminate(); self.p.wait(30)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--draft", required=True)
    ap.add_argument("--prompts", default="code_edit,summarize,story"); ap.add_argument("--n", type=int, default=256); ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--only", default=""); a = ap.parse_args()
    d = ["-md", a.draft, "-ngld", "99", "--spec-type", "draft-simple"]
    llama = {"plain": [], "ngram-simple": ["--spec-type", "ngram-simple"], "ngram-mod": ["--spec-type", "ngram-mod"], "draft": d}
    mine = {"plain": "0", "ngram": "1", "draft": "2", "ngram+draft": "3"}
    prompts = a.prompts.split(",")
    for name, extra in llama.items():
        if a.only and a.only != "ours" and name not in a.only.split(","): continue
        if a.only == "ours": break
        for pr in prompts:  # a fresh server per run: ngram-mod keeps its n-gram table across requests (would replay the last output)
            rs = []
            for _ in range(a.reps):
                srv = Server(a, extra)
                try: srv.gen(pr, 1); rs.append(srv.gen(pr, a.n))  # warm-up: one token
                finally: srv.close()
            print(f"llama.cpp {name:13s} {pr:10s} {statistics.median(r[0] for r in rs):8.1f} tok/s  n={rs[0][1]} acc={rs[-1][2]}", flush=True)
    for name, spec in mine.items():
        if a.only and a.only != "ours" and ("ours-" + name) not in a.only.split(","): continue
        for pr in prompts:
            rs = [ours(a, spec, pr) for _ in range(a.reps)]
            print(f"ours      {name:13s} {pr:10s} {statistics.median(r[0] for r in rs):8.1f} tok/s  n={rs[0][1]} acc={rs[-1][2]}", flush=True)


if __name__ == "__main__":
    main()
