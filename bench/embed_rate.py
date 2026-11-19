#!/usr/bin/env python3
"""Embedding throughput and control vector of a llama-server (Qwen3-Embedding), standalone version of kp-docsearch
scripts/embed_bench.py for other machines (no kpds package, no gpu-lock, standard library only).

Method as embed_bench.py: server flags of kp-docsearch (-c 8192 -np 4 -b 512 -ub 512 -fa on, pooling last), 32 texts
per /v1/embeddings request, fragments of ~1200 characters from a fixed corpus (corpus.json from embed_bench.py), each
prefixed with a unique number (no prompt-cache hits); fragments per hour over --minutes. Control: the CONTROL_TEXT
vector against reference vectors (embed_control.json: {"cpu": [...], "gen9": [...], ...}), cosine.

  embed_rate.py --server ~/src/llama.cpp/build-cpu/bin/llama-server --model Q.gguf --corpus corpus.json \
      --control embed_control.json --mode gen12 --backend libggml-gen9.so [--minutes 5] [--out result.json]
  modes: cpu (-ngl 0), gen12 / gen9 (GGML_BACKEND_PATH=--backend, -ngl 0 and the -ot rule of kp-docsearch),
         vulkan (-ngl 99 on a Vulkan build).
"""
import argparse, json, math, os, socket, subprocess, sys, time, urllib.request

CONTROL_TEXT = "Wektor kontrolny kp-docsearch: umowa najmu, faktura VAT i protokół zebrania wspólnoty."
EOS_ID = 151643


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) or 1)


def post(port, path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def embed(port, texts):
    d = post(port, "/v1/embeddings", {"input": texts, "encoding_format": "float"})["data"]
    return [x["embedding"] for x in sorted(d, key=lambda x: x["index"])]


def cpu_seconds(pid):
    s = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(s[11]) + int(s[12])) / os.sysconf("SC_CLK_TCK")


def gpu_freq():
    for p in ("/sys/class/drm/card0/gt_act_freq_mhz", "/sys/class/drm/card1/gt_act_freq_mhz"):
        try:
            return int(open(p).read())
        except OSError:
            pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", required=True); ap.add_argument("--control", required=True)
    ap.add_argument("--mode", required=True); ap.add_argument("--backend", default="")
    ap.add_argument("--minutes", type=float, default=5); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch-texts", type=int, default=32); ap.add_argument("--out", default="")
    ap.add_argument("--log", default="/tmp/embed_rate_server.log")
    a = ap.parse_args()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cmd = [a.server, "-m", a.model, "--embedding", "--pooling", "last", "-t", str(a.threads), "-c", "8192", "-np", "4",
           "-b", "512", "-ub", "512", "-fa", "on", "--no-webui", "--host", "127.0.0.1", "--port", str(port)]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "GEN9", "KCL_"))}
    env.update({k: v for k, v in os.environ.items() if k.startswith(("GEN9", "KCL_"))})   # explicit settings stay
    if a.mode == "vulkan":
        cmd += ["-ngl", "99"]
    else:
        cmd += ["-ngl", "0"]
        if a.mode != "cpu":
            cmd += ["-ot", "^gen9_load_backends_only$=CPU"]
            env["GGML_BACKEND_PATH"] = a.backend
    log = open(a.log, "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    res = {"mode": a.mode, "cmd": " ".join(os.path.basename(c) if c in (a.server, a.model) else c for c in cmd[1:])}
    try:
        t_start = time.monotonic()
        while True:
            if proc.poll() is not None:
                sys.exit(f"llama-server exited at start ({proc.returncode}), see {a.log}")
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                    break
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        res["startup_s"] = round(time.monotonic() - t_start, 1)
        res["eos_appended"] = post(port, "/tokenize", {"content": "Ala ma kota.", "add_special": True})["tokens"][-1:] == [EOS_ID]
        refs = json.load(open(a.control))
        ctrl = embed(port, [CONTROL_TEXT])[0]
        res["control_cos"] = {k: round(cosine(ctrl, v), 6) for k, v in refs.items()}
        res["control_vec"] = ctrl
        chunks = json.load(open(a.corpus))
        ntok = {}
        n = toks = batches = 0
        ctrl_min, freqs = 1.0, []
        cpu0, t0 = cpu_seconds(proc.pid), time.monotonic()
        end = t0 + a.minutes * 60
        while time.monotonic() < end:
            bs = a.batch_texts
            batch = [f"[{n + i}] {chunks[(n + i) % len(chunks)]}" for i in range(bs)]
            for i in range(bs):
                k = (n + i) % len(chunks)
                if k not in ntok:
                    ntok[k] = len(post(port, "/tokenize", {"content": chunks[k], "add_special": True})["tokens"])
                toks += ntok[k] + 4
            tb = time.monotonic()
            vecs = embed(port, batch)
            if batches == 0:
                res["first_batch_s"] = round(time.monotonic() - tb, 2)
            bad = sum(1 for v in vecs if len(v) != 1024 or not all(math.isfinite(x) for x in v))
            res["bad_vectors"] = res.get("bad_vectors", 0) + bad
            n += bs; batches += 1
            f = gpu_freq()
            if f is not None:
                freqs.append(f)
            if batches % 10 == 0:
                ctrl_min = min(ctrl_min, cosine(embed(port, [CONTROL_TEXT])[0], ctrl))
        dt = time.monotonic() - t0
        cpu = cpu_seconds(proc.pid) - cpu0
        res.update(chunks=n, seconds=round(dt, 1), chunks_per_h=round(n / dt * 3600), tok_per_s=round(toks / dt, 1),
                   avg_tok=round(toks / n, 1), cpu_cores=round(cpu / dt, 2), control_min_cos_during=round(ctrl_min, 6),
                   gpu_mhz_mean=round(sum(freqs) / len(freqs)) if freqs else None, gpu_mhz_min=min(freqs) if freqs else None)
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
    short = {k: v for k, v in res.items() if k != "control_vec"}
    print(json.dumps(short, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
