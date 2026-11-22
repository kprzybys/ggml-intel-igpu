"""One OCR config: llama-server + 1 page, 2 requests (2nd measured). Usage: run_ocr.py <ovis|paddle> <tag> <image> [env K=V ...]
Writes <tag>.json (timings, text) and <tag>.log (server stderr, incl. the gen9 counters printed at exit)."""
import base64, json, os, signal, subprocess, sys, time, urllib.request
H = os.path.expanduser
model, tag, img = sys.argv[1], sys.argv[2], sys.argv[3]
extra = dict(a.split("=", 1) for a in sys.argv[4:])
B = H("~/src/llama.cpp/build-cpu/bin")
OVIS_PROMPT = ("Read all the text in the image. Directly output the content.\n\nRules:\n1. Preserve the original text exactly without "
               "translation, paraphrasing, correction, or completion.\n2. Follow the natural human reading order.\n3. Output plain text "
               "only. Use spaces and line breaks only to preserve text separation and reading order.\n4. Do not output Markdown, HTML, "
               "JSON, bounding boxes, category labels, explanations, or code fences.")
if model == "ovis":
    args = ["-m", H("~/models/ocr/ovisocr3/OvisOCR3-Q8_0.gguf"), "--mmproj", H("~/models/ocr/ovisocr3/mmproj-OvisOCR3-F16.gguf"),
            "--jinja", "-c", "16384", "--chat-template-kwargs", '{"enable_thinking": false}']
    prompt, max_tokens = OVIS_PROMPT, 2500
else:
    args = ["-m", H("~/models/ocr/paddleocr-vl-1.6/paddle-text-q8_0.gguf"), "--mmproj", H("~/models/ocr/paddleocr-vl-1.6/paddle-mmproj-q8_0.gguf"),
            "-c", "4096"]
    prompt, max_tokens = "OCR:", 2500
port = 47000 + os.getpid() % 1000
cpu = extra.pop("CPU", "0") == "1"
env = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "GEN9", "KCL_"))}
env.update({"KCL_CTX_PRIORITY": "-512", "GEN9BLAS_MAX_LAUNCH_MS": "30"})
if not cpu:
    env["GGML_BACKEND_PATH"] = extra.pop("BACKEND", H("~/gen9-gdn/build-be/libggml-gen9.so"))
    args += ["-ot", "^gen9_load_backends_only$=CPU", "-mmdev", "GEN9"]
env.update(extra)
cmd = [f"{B}/llama-server", *args, "-t", "4", "-np", "1", "-b", "2048", "-ub", "512", "-fa", "on", "-ngl", "0", "--temp", "0",
       "--no-webui", "--host", "127.0.0.1", "--port", str(port)]
log = open(f"{tag}.log", "w")
srv = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
url = f"http://127.0.0.1:{port}"
for _ in range(240):
    try:
        if json.load(urllib.request.urlopen(url + "/health", timeout=2)).get("status") == "ok": break
    except Exception: pass
    if srv.poll() is not None: sys.exit(f"server died, see {tag}.log")
    time.sleep(1)
b64 = base64.b64encode(open(img, "rb").read()).decode()
body = json.dumps({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                                                             {"type": "text", "text": prompt}]}],
                   "temperature": 0, "max_tokens": max_tokens, "cache_prompt": False}).encode()
res = []
for i in range(2):
    t0 = time.perf_counter()
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=1800))
    wall = time.perf_counter() - t0
    tm = r.get("timings", {})
    res.append({"wall_s": wall, "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"), "predicted_n": tm.get("predicted_n"),
                "predicted_ms": tm.get("predicted_ms"), "text": r["choices"][0]["message"]["content"]})
    print(f"{tag} run {i}: wall {wall:.2f} s, prompt {tm.get('prompt_n')} tok {tm.get('prompt_ms', 0)/1e3:.2f} s, "
          f"gen {tm.get('predicted_n')} tok {tm.get('predicted_ms', 0)/1e3:.2f} s", flush=True)
srv.send_signal(signal.SIGINT); srv.wait(60)
json.dump({"cmd": cmd, "env": {k: v for k, v in env.items() if k.startswith(("GGML_", "GEN9", "KCL_"))}, "runs": res}, open(f"{tag}.json", "w"), ensure_ascii=False, indent=1)
