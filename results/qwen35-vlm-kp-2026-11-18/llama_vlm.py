import sys, time, json, glob, os, base64, subprocess, urllib.request

def main():
    model, mmproj, out = sys.argv[1], sys.argv[2], sys.argv[3]
    extra = sys.argv[4:]
    PROMPT = open(os.path.expanduser("~/vlm-gen9/prompt.txt")).read().strip()
    BIN = os.path.expanduser("~/src/llama.cpp/build-cpu/bin/llama-server")
    port = 8091
    cmd = [BIN, "-m", model, "--mmproj", mmproj, "-t", "4", "-c", "4096", "--host", "127.0.0.1", "--port", str(port), "--reasoning", "off", "-ngl", "0"] + extra
    log = open(out + ".server.log", "w")
    t0 = time.time(); p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    while True:
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/health").status == 200: break
        except Exception: pass
        if p.poll() is not None: sys.exit("server died")
        time.sleep(0.5)
    res = {"model": model, "load_s": round(time.time()-t0, 1), "images": []}
    for path in sorted(glob.glob(os.path.expanduser("~/vlm-gen9/images/*.jpg"))):
        b64 = base64.b64encode(open(path, "rb").read()).decode()
        body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}}, {"type": "text", "text": PROMPT}]}],
                "max_tokens": 300, "temperature": 0, "cache_prompt": False}
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        t = time.time(); r = json.load(urllib.request.urlopen(req, timeout=1800)); wall = time.time() - t
        tm = r.get("timings", {})
        d = {"image": os.path.basename(path), "wall_s": round(wall, 1), "prompt_ms": round(tm.get("prompt_ms", 0)), "prompt_n": tm.get("prompt_n"),
             "tok_s": round(tm.get("predicted_per_second", 0), 2), "gen_tokens": tm.get("predicted_n"), "text": r["choices"][0]["message"]["content"]}
        res["images"].append(d); print(json.dumps(d, ensure_ascii=False), flush=True)
    p.terminate(); p.wait()
    json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main()
