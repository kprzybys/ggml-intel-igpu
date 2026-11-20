#!/usr/bin/env python3
"""Embedding agreement between two llama-server configurations (e.g. the GEN9 FP16 path and the DP4a path), on the
kp-docsearch test corpus: per-fragment cosine and top-10 retrieval overlap.

  embed:   embed_quality.py embed --server llama-server --model Q.gguf --corpus corpus.json --backend libggml-gen9.so \
               [--mode gen12|cpu] [--threads 1] [--limit N] [--batch 32] --out vecs.npz
           (GEN9* / KCL_* variables of the environment are passed to the server, e.g. GEN9BLAS_DP4A=1)
  compare: embed_quality.py compare ref.npz new.npz
Queries use kp-docsearch's instruction format (kpds/embed.py: "Instruct: {TASK}\\nQuery:{q}"); documents are sent as
they are. Retrieval: cosine top-10 of each query over all corpus fragments; overlap = |top10_ref & top10_x| / 10 for
  new/new      queries and documents from the new configuration,
  new q, ref d queries from the new configuration against an index built with the reference one,
  mixed index  queries new, every second document from the new configuration (an index re-embedded half way).
"""
import argparse, json, os, socket, subprocess, sys, time, urllib.request
import numpy as np

TASK = "Given a search query, retrieve relevant passages from personal documents"
QUERIES = [
    "how is the library built and installed", "kernel tables and ocloc version", "attention kernel on the GPU",
    "Tiger Lake Gen12 port", "FP16 GEMM accuracy and error", "packed weights cache in the ggml backend",
    "whisper speech recognition on the integrated GPU", "power consumption and energy per token",
    "preemption timeout and GPU reset", "userptr zero-copy memory", "OpenVINO comparison", "llama.cpp backend setup",
    "Vulkan backend speed", "quantized weights Q4_K dequantization", "test suites and golden results",
    "release notes and changelog", "speaker diarization pipeline", "embedding throughput fragments per hour",
    "command stream and batch buffer", "register spills in kernels", "jak zbudować bibliotekę",
    "wyniki pomiarów na laptopie", "rozpoznawanie mowy po polsku", "licencja i cytowanie",
    "problemy ze sterownikiem i915", "porównanie z procesorem", "pamięć współdzielona GPU i CPU",
    "dokładność obliczeń w FP16", "plan prac i kolejne kroki", "instalacja na Debianie",
]


def post(port, path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def embed(port, texts, batch=32):
    out = []
    for i in range(0, len(texts), batch):
        r = post(port, "/v1/embeddings", {"input": texts[i:i + batch]})
        out += [d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"])]
    return np.array(out, dtype=np.float64)


def cmd_embed(a):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cmd = [a.server, "-m", a.model, "--embedding", "--pooling", "last", "-t", str(a.threads), "-c", "8192", "-np", "4",
           "-b", "512", "-ub", "512", "-fa", "on", "--no-webui", "--host", "127.0.0.1", "--port", str(port), "-ngl", "0"]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "GEN9", "KCL_"))}
    env.update({k: v for k, v in os.environ.items() if k.startswith(("GEN9", "KCL_"))})
    if a.mode != "cpu":
        cmd += ["-ot", "^gen9_load_backends_only$=CPU"]
        env["GGML_BACKEND_PATH"] = a.backend
    proc = subprocess.Popen(cmd, stdout=open(a.log, "wb"), stderr=subprocess.STDOUT, env=env)
    try:
        while True:
            if proc.poll() is not None:
                sys.exit(f"llama-server exited at start ({proc.returncode}), see {a.log}")
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                    break
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        docs = json.load(open(a.corpus))[:a.limit or None]
        t = time.monotonic()
        D = embed(port, docs, a.batch)
        Q = embed(port, [f"Instruct: {TASK}\nQuery:{q}" for q in QUERIES])
        np.savez(a.out, docs=D, queries=Q)
        print(f"{a.out}: {len(docs)} documents, {len(QUERIES)} queries, {time.monotonic() - t:.1f} s, "
              f"non-finite {int((~np.isfinite(D)).sum() + (~np.isfinite(Q)).sum())}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def topk(Q, D, k=10):
    return np.argsort(-(unit(Q) @ unit(D).T), axis=1)[:, :k]


def cmd_compare(a):
    r, n = np.load(a.ref), np.load(a.new)
    Dr, Dn, Qr, Qn = unit(r["docs"]), unit(n["docs"]), unit(r["queries"]), unit(n["queries"])
    c = np.sum(Dr * Dn, axis=1)
    cq = np.sum(Qr * Qn, axis=1)
    print(f"documents {len(c)}: cosine new vs ref  min {c.min():.6f}  p1 {np.percentile(c, 1):.6f}  "
          f"p5 {np.percentile(c, 5):.6f}  mean {c.mean():.6f}  max {c.max():.6f}  below 0.999: {int((c < 0.999).sum())}")
    print(f"queries {len(cq)}: cosine new vs ref  min {cq.min():.6f}  mean {cq.mean():.6f}")
    ref = topk(Qr, Dr)
    Dm = Dr.copy(); Dm[1::2] = Dn[1::2]
    for name, Q, D in (("new/new", Qn, Dn), ("new q, ref d", Qn, Dr), ("mixed index", Qn, Dm)):
        t = topk(Q, D)
        ov = np.array([len(set(ref[i]) & set(t[i])) / 10 for i in range(len(ref))])
        top1 = np.mean(ref[:, 0] == t[:, 0])
        print(f"top-10 overlap {name:13s}: mean {ov.mean():.3f}  min {ov.min():.1f}  queries with 10/10: "
              f"{int((ov == 1).sum())}/{len(ov)}  same top-1: {top1:.2f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--server", required=True); e.add_argument("--model", required=True)
    e.add_argument("--corpus", required=True); e.add_argument("--backend", default="")
    e.add_argument("--mode", default="gen12"); e.add_argument("--threads", type=int, default=1)
    e.add_argument("--limit", type=int, default=0); e.add_argument("--batch", type=int, default=32); e.add_argument("--out", required=True); e.add_argument("--log", default="/tmp/embed_quality_server.log")
    c = sub.add_parser("compare")
    c.add_argument("ref"); c.add_argument("new")
    a = ap.parse_args()
    cmd_embed(a) if a.cmd == "embed" else cmd_compare(a)


if __name__ == "__main__":
    main()
