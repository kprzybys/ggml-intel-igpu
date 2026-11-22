"""Text-only greedy completion with OvisOCR3 through llama-server: prints the first 120 chars. Usage: text_test.py [K=V env ...] (CPU=1: no backend)"""
import json, os, subprocess, sys, time, urllib.request, signal
H = os.path.expanduser; extra = dict(a.split("=", 1) for a in sys.argv[1:])
cpu = extra.pop("CPU", "0") == "1"
env = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "GEN9", "KCL_"))}
args = ["-m", H("~/models/ocr/ovisocr3/OvisOCR3-Q8_0.gguf"), "-c", "4096", "-t", "4", "-np", "1", "-ub", "512", "-fa", "on", "-ngl", "0", "--no-webui", "--host", "127.0.0.1"]
if not cpu:
    env["GGML_BACKEND_PATH"] = extra.pop("BACKEND", H("~/gen9-gdn/build-be/libggml-gen9.so")); args += ["-ot", "^gen9_load_backends_only$=CPU"]
env.update(extra); port = 48000 + os.getpid() % 1000
srv = subprocess.Popen([H("~/src/llama.cpp/build-cpu/bin/llama-server"), *args, "--port", str(port)], env=env, stdout=subprocess.DEVNULL, stderr=open("/tmp/text_test.log", "w"))
url = f"http://127.0.0.1:{port}"
for _ in range(120):
    try:
        if json.load(urllib.request.urlopen(url + "/health", timeout=2)).get("status") == "ok": break
    except Exception: time.sleep(1)
p = ("Poniżej znajduje się krótki opis historii miasta. " * 30) + "Stolicą Polski jest"
r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/completion", json.dumps({"prompt": p, "n_predict": 200, "temperature": 0, "cache_prompt": False}).encode(), {"Content-Type": "application/json"})))
print(repr(r["content"][:60]), "prompt", r["timings"]["prompt_n"], "tg %.1f t/s" % r["timings"]["predicted_per_second"])
srv.send_signal(signal.SIGINT); srv.wait(30)
