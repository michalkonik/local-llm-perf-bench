#!/usr/bin/env python3
"""bench_stream.py MODEL TEMP TOP_P TOP_K [OUT.json]  -- engine-neutral decode benchmark.
   bench_stream.py --compare BASE.json NEW.json       -- compare two saved runs.

Works with any OpenAI-compatible server (llama-server, vLLM, radiance, llama-swap in front of them),
because it measures on the client side from the stream instead of reading engine-specific timings:
decode tok/s = (completion_tokens - 1) / (time of last token - time of first token).

Two prompts, each run twice by default (the first run after a model start is usually slower - warm-up):
  chat     short question, ~700 tokens of prose (thinking models: mostly reasoning)
  code16k  ~14k-token source file + "rewrite the longest function" (agent-like long context)
Use the model vendor's sampling (TEMP/TOP_P/TOP_K): speculative decoding accepts far more draft
tokens at temperature 0, so greedy numbers overstate what real chats get.

Environment variables:
  BENCH_URL         Server base URL (default http://localhost:8080)
  BENCH_API_KEY     Optional Bearer token for Authorization header
  BENCH_N           Comma-separated concurrency levels (default "1,4")
  BENCH_REPS        Repetitions per (prompt, concurrency) cell (default "2")
  BENCH_MAX_TOKENS  Max completion tokens per request (default "700")
  BENCH_PROMPTS     Comma-separated prompt names from {chat,code16k} (default "chat,code16k")
  BENCH_CODE_FILE   Source file for code16k prompt (default: Python's argparse.py)"""
import argparse, json, os, sys, threading, time, urllib.request


def compare(base_path, new_path):
    base = json.load(open(base_path))
    new = json.load(open(new_path))
    def index(data):
        by_key = {}
        for r in data.get("results", []):
            key = (r["prompt"], r["conc"])
            by_key.setdefault(key, []).append(r)
        return by_key
    b_idx, n_idx = index(base), index(new)
    keys = sorted(set(b_idx) & set(n_idx), key=lambda k: (k[1], k[0]))
    print(f"Compare: {base_path} ({base.get('model')}) -> {new_path} ({new.get('model')})")
    print(f"{'prompt':8s} {'conc':>4s} | {'base per':>9s} {'new per':>9s} {'delta':>8s} | {'base tot':>9s} {'new tot':>9s} | {'base ttft':>9s} {'new ttft':>9s}")
    print("-" * 88)
    for prompt, conc in keys:
        # Use best (warm) rep if multiple reps exist, matching rep >= 1 when available.
        b_rows = b_idx[(prompt, conc)]
        n_rows = n_idx[(prompt, conc)]
        b_per = max(r["per_stream"] for r in b_rows)
        n_per = max(r["per_stream"] for r in n_rows)
        b_tot = max(r["total"] for r in b_rows)
        n_tot = max(r["total"] for r in n_rows)
        b_ttft = min(r["ttft"] for r in b_rows)
        n_ttft = min(r["ttft"] for r in n_rows)
        pct = ((n_per - b_per) / b_per * 100.0) if b_per else 0.0
        print(f"{prompt:8s} {conc:4d} | {b_per:9.1f} {n_per:9.1f} {pct:+7.1f}% | {b_tot:9.1f} {n_tot:9.1f} | {b_ttft:8.2f}s {n_ttft:8.2f}s")


if len(sys.argv) >= 2 and sys.argv[1] == "--compare":
    if len(sys.argv) != 4:
        sys.exit("Usage: bench_stream.py --compare BASE.json NEW.json")
    compare(sys.argv[2], sys.argv[3])
    sys.exit(0)

if len(sys.argv) < 5:
    sys.exit("Usage: bench_stream.py MODEL TEMP TOP_P TOP_K [OUT.json]\n       bench_stream.py --compare BASE.json NEW.json")

model, temp, top_p, top_k = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
out_path = sys.argv[5] if len(sys.argv) > 5 else None
url = os.environ.get("BENCH_URL", "http://localhost:8080").rstrip("/")
api_key = os.environ.get("BENCH_API_KEY", "")
levels = [int(x) for x in os.environ.get("BENCH_N", "1,4").split(",") if x.strip()]
reps = int(os.environ.get("BENCH_REPS", "2"))
max_tokens = int(os.environ.get("BENCH_MAX_TOKENS", "700"))
selected = [x.strip() for x in os.environ.get("BENCH_PROMPTS", "chat,code16k").split(",") if x.strip()]
code = open(os.environ.get("BENCH_CODE_FILE", argparse.__file__)).read()[:52000]
ALL_PROMPTS = {
    "chat": [{"role": "user", "content": "Explain how TCP congestion control works (slow start, congestion avoidance, fast retransmit, CUBIC vs BBR). Be thorough, use sections."}],
    "code16k": [{"role": "system", "content": "You are a senior reviewer."},
                {"role": "user", "content": "Here is a source file:\n\n```\n" + code + "\n```\n\nPick the longest function in this file and rewrite it fully with better structure and comments. Output only code."}],
}
PROMPTS = {k: ALL_PROMPTS[k] for k in selected if k in ALL_PROMPTS}
if not PROMPTS:
    sys.exit(f"No valid prompts selected from {selected}; choose from {list(ALL_PROMPTS)}")

def stream(msgs, out, errors):
    body = dict(model=model, messages=msgs, max_tokens=max_tokens, temperature=temp, top_p=top_p, top_k=top_k,
                stream=True, stream_options={"include_usage": True})
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), headers)
    t0, first, last, usage, chunks = time.time(), None, None, None, 0
    try:
        for line in urllib.request.urlopen(req, timeout=1800):
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            j = json.loads(line[5:])
            usage = j.get("usage") or usage
            d = (j.get("choices") or [{}])[0].get("delta", {})
            if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                last = time.time(); first = first or last; chunks += 1
    except Exception as exc:
        errors.append(str(exc))
        return
    n = (usage or {}).get("completion_tokens") or chunks
    prompt_toks = (usage or {}).get("prompt_tokens") or 0
    dt = (last - first) if (first is not None and last is not None and last > first) else 0.0
    tps = (n - 1) / dt if (dt > 0 and n > 1) else 0.0
    ttft = (first - t0) if first is not None else (time.time() - t0)
    out.append(dict(tps=tps, ttft=ttft, gen=n, prompt=prompt_toks))

results = []
for conc in levels:
    for name, msgs in PROMPTS.items():
        for rep in range(reps):
            out, errors = [], []
            th = [threading.Thread(target=stream, args=(msgs, out, errors)) for _ in range(conc)]
            [t.start() for t in th]; [t.join() for t in th]
            if errors or not out:
                sys.exit(f"Request failed ({model} {name} conc={conc} rep={rep}): {'; '.join(errors) or 'no output'}")
            per = sum(o["tps"] for o in out) / len(out)
            ttft = out[0]["ttft"]
            ptoks = out[0]["prompt"]
            prefill_tps = round(ptoks / ttft, 1) if (ptoks > 0 and ttft > 0) else 0.0
            r = dict(model=model, prompt=name, conc=conc, rep=rep, per_stream=round(per, 1), total=round(per * conc, 1),
                     ttft=round(ttft, 2), prefill_tps=prefill_tps, gen=out[0]["gen"], prompt_tokens=ptoks)
            results.append(r)
            print(f"{model:32s} {name:8s} conc {conc:2d} rep {rep}: {per:6.1f} tok/s per stream, {per*conc:6.1f} total, "
                  f"ttft {r['ttft']:5.2f}s ({prefill_tps:6.0f} pp/s), prompt {r['prompt_tokens']}", flush=True)
if out_path:
    json.dump(dict(model=model, sampling=dict(temperature=temp, top_p=top_p, top_k=top_k), url=url,
                   date=time.strftime("%Y-%m-%d %H:%M"), results=results), open(out_path, "w"), indent=1)
