#!/usr/bin/env python3
"""PaddleOCR-VL page throughput and text agreement through llama-server, with kp-docsearch's request and server
parameters (kpds/paddle.py: chat completion with the page PNG and "OCR:", temperature 0, max_tokens 2500, streamed,
LoopGuard; server -np SLOTS -c SLOTS*4096 -b 2048 -ub 512 -fa on -ngl 0 -ot gen9 rule -mmdev GEN9 --temp 0).

  run:     ocr_pages.py run --server llama-server --model text.gguf --mmproj mmproj.gguf --backend libggml-gen9.so \
               --pages DIR [--slots 12] [--threads 1] [--mode gen9|cpu] --out result.json
           (GEN9* / KCL_* variables of the environment are passed to the server)
  compare: ocr_pages.py compare a.json b.json [--truth DIR]
           per-page text similarity (difflib ratio and character error rate) between two runs, and of each run
           against the set text (page_NN.txt) when --truth is given.
"""
import argparse, base64, difflib, json, os, socket, subprocess, sys, time, urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class LoopGuard:   # kp-docsearch kpds/paddle.py (same rules and constants)
    SPAN, MAXP, WIN, REP, STUB_WIN, STUB_LEN = 300, 150, 40, 10, 150, 8

    def __init__(self, every=50):
        self.every, self.checked = every, 0

    def periodic(self, t):
        if len(t) < self.SPAN + 4:
            return False
        tail = t[-self.SPAN:]
        return any(tail == t[-self.SPAN - p:-p] for p in range(1, min(self.MAXP, len(t) - self.SPAN) + 1))

    def repeated_lines(self, t):
        lines = [x.strip() for x in t.splitlines() if x.strip()][-self.WIN:]
        return len(lines) >= self.REP and Counter(lines).most_common(1)[0][1] >= self.REP

    def letterless(self, t):
        lines = [x.strip() for x in t.splitlines() if x.strip()][-self.STUB_WIN:]
        return len(lines) >= self.STUB_WIN and all(len(x) <= self.STUB_LEN and not any(c.isalpha() for c in x) for x in lines)

    def looping(self, t):
        if len(t) - self.checked < self.every:
            return False
        self.checked = len(t)
        return self.periodic(t) or self.repeated_lines(t) or self.letterless(t)


def ocr_one(port, png, max_tokens=2500, timeout_s=900):
    body = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
        {"type": "text", "text": "OCR:"}]}], "temperature": 0, "max_tokens": max_tokens, "stream": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    guard, text, t0, status = LoopGuard(), "", time.monotonic(), "ok"
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        for raw in r:
            line = raw.strip()
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            ch = json.loads(line[6:])["choices"][0]
            text += ch.get("delta", {}).get("content") or ""
            if guard.looping(text):
                status = "loop"; break
            if ch.get("finish_reason") == "length":
                status = "length"; break
            if time.monotonic() - t0 > timeout_s:
                status = "timeout"; break
    return {"text": text, "status": status, "seconds": round(time.monotonic() - t0, 1)}


def cmd_run(a):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cmd = [a.server, "-m", a.model, "--mmproj", a.mmproj, "-t", str(a.threads), "-c", str(a.slots * 4096),
           "-np", str(a.slots), "-b", "2048", "-ub", "512", "-fa", "on", "-ngl", "0", "--temp", "0", "--no-webui",
           "--host", "127.0.0.1", "--port", str(port)]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "GEN9", "KCL_"))}
    env.update({k: v for k, v in os.environ.items() if k.startswith(("GEN9", "KCL_"))})
    if a.mode != "cpu":
        cmd += ["-ot", "^gen9_load_backends_only$=CPU", "-mmdev", "GEN9"]
        env["GGML_BACKEND_PATH"] = a.backend
        env.setdefault("GEN9_ATTN", "1")
    pages = sorted(Path(a.pages).glob("page_*.png"))[:a.limit or None]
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
        t0 = time.monotonic()
        with ThreadPoolExecutor(a.slots) as ex:
            res = list(ex.map(lambda p: ocr_one(port, p.read_bytes()), pages))
        wall = time.monotonic() - t0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
    out = {"pages": {p.name: r for p, r in zip(pages, res)}, "wall_s": round(wall, 1), "s_per_page": round(wall / len(pages), 2),
           "slots": a.slots, "threads": a.threads, "mode": a.mode,
           "env": {k: v for k, v in env.items() if k.startswith(("GEN9", "KCL_"))}}
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
    st = Counter(r["status"] for r in res)
    print(f"{a.out}: {len(pages)} pages, {wall:.1f} s, {wall / len(pages):.2f} s/page, status {dict(st)}, "
          f"chars {sum(len(r['text']) for r in res)}")


def norm(t):
    return " ".join(t.replace("|", " ").split())


def cer(ref, hyp):   # character error rate (Levenshtein / len(ref)) on whitespace-normalized text
    a, b = norm(ref), norm(hyp)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1] / max(1, len(a))


def cmd_compare(a):
    A, B = json.load(open(a.a)), json.load(open(a.b))
    names = sorted(set(A["pages"]) & set(B["pages"]))
    rows = []
    for n in names:
        ta, tb = A["pages"][n]["text"], B["pages"][n]["text"]
        r = {"page": n, "ratio": difflib.SequenceMatcher(None, norm(ta), norm(tb), autojunk=False).ratio(),
             "cer_ab": cer(ta, tb), "status": (A["pages"][n]["status"], B["pages"][n]["status"])}
        if a.truth:
            truth = (Path(a.truth) / n.replace(".png", ".txt")).read_text()
            r["cer_a"], r["cer_b"] = cer(truth, ta), cer(truth, tb)
        rows.append(r)
        print(f"{n}  ratio {r['ratio']:.4f}  CER a-b {r['cer_ab']:.4f}" +
              (f"  CER vs set text: a {r['cer_a']:.4f} b {r['cer_b']:.4f}" if a.truth else "") + f"  {r['status']}")
    rat = [r["ratio"] for r in rows]
    print(f"pages {len(rows)}: ratio min {min(rat):.4f} mean {sum(rat) / len(rat):.4f}; identical "
          f"{sum(A['pages'][n]['text'] == B['pages'][n]['text'] for n in names)}/{len(rows)}; "
          f"CER a-b max {max(r['cer_ab'] for r in rows):.4f} mean {sum(r['cer_ab'] for r in rows) / len(rows):.4f}")
    if a.truth:
        for k in ("cer_a", "cer_b"):
            v = [r[k] for r in rows]
            print(f"{k} vs set text: mean {sum(v) / len(v):.4f} max {max(v):.4f}")
    print(f"s/page: a {A['s_per_page']} b {B['s_per_page']}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    for k in ("server", "model", "mmproj", "pages", "out"):
        r.add_argument("--" + k, required=True)
    r.add_argument("--backend", default=""); r.add_argument("--mode", default="gen9")
    r.add_argument("--slots", type=int, default=12); r.add_argument("--threads", type=int, default=1)
    r.add_argument("--limit", type=int, default=0); r.add_argument("--log", default="/tmp/ocr_pages_server.log")
    c = sub.add_parser("compare")
    c.add_argument("a"); c.add_argument("b"); c.add_argument("--truth", default="")
    a = ap.parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_compare(a)


if __name__ == "__main__":
    main()
