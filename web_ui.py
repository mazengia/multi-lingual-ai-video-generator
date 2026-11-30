#!/usr/bin/env python3
"""Local browser interface for writing narration and generating animated videos."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict
from urllib.parse import urlsplit

import real_video
from ai_video_generator import ASPECTS, THEMES, Config, assign_scene_visuals, generate_video, script_from_text

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
JOB_LOCK = threading.Lock()
JOB: Dict[str, object] = {
    "id": None, "running": False, "stage": "Ready", "progress": 0,
    "output": None, "error": None,
}
AMHARIC_VOICE_PRESETS = {
    "female": ("am-ET-MekdesNeural", "+0Hz"),
    "male": ("am-ET-AmehaNeural", "+0Hz"),
    "childlike": ("am-ET-MekdesNeural", "+8Hz"),
    "older-woman": ("am-ET-MekdesNeural", "-5Hz"),
    "older-man": ("am-ET-AmehaNeural", "-5Hz"),
}

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Video Generator</title>
<style>
:root{color-scheme:dark;--bg:#0b1020;--panel:#131b2f;--line:#283653;--text:#edf3ff;--muted:#a9b8d2;--accent:#32d6cb}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 15% 0,#173052 0,transparent 42%),var(--bg);color:var(--text);font:16px/1.5 system-ui,sans-serif}
main{width:min(920px,calc(100% - 32px));margin:48px auto}.brand{color:var(--accent);font-weight:700;letter-spacing:.14em;text-transform:uppercase;font-size:.75rem}
h1{font-size:clamp(2rem,6vw,3.5rem);line-height:1.04;margin:.5rem 0}.intro{color:var(--muted);max-width:680px;margin-bottom:28px}
form,.result{background:var(--panel);border:1px solid var(--line);border-radius:18px;padding:24px;box-shadow:0 20px 60px #0003}
label{display:block;font-weight:650;margin:16px 0 7px}label:first-child{margin-top:0}
input,textarea,select{width:100%;border:1px solid var(--line);border-radius:10px;background:#0d1426;color:var(--text);padding:12px 14px;font:inherit}
textarea{min-height:220px;resize:vertical}input:focus,textarea:focus,select:focus{outline:2px solid #32d6cb66;border-color:var(--accent)}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.hint{color:var(--muted);font-size:.87rem;margin-top:6px}code{background:#0d1426;padding:1px 5px;border-radius:5px}
button{margin-top:22px;border:0;border-radius:10px;background:var(--accent);color:#08201f;padding:13px 20px;font:700 1rem system-ui;cursor:pointer}
button:disabled{opacity:.55;cursor:wait}.result{margin-top:20px;display:none}.status{color:var(--muted)}progress{width:100%;height:12px;accent-color:var(--accent)}
video{display:block;width:100%;max-height:70vh;background:#05070d;border-radius:12px;margin:16px 0}.download{color:var(--accent)}.error{color:#ff9a9a;white-space:pre-wrap}
@media(max-width:650px){main{margin:28px auto}.grid{grid-template-columns:1fr}form,.result{padding:18px}}
</style>
</head>
<body><main>
<div class="brand">Local video studio</div>
<h1>Turn your words into a video.</h1>
<p class="intro">Write or paste your narration, choose a look, and generate a narrated MP4 with captions and scene transitions: drawn illustrations, real stock footage, or an open video model running on this computer.</p>
<form id="form">
<label for="title">Video title</label><input id="title" name="title" maxlength="120" placeholder="e.g. How AI is changing education" required>
<label for="content">Narration content</label><textarea id="content" name="content" maxlength="100000" placeholder="Write the words you want narrated. Separate ideas into sentences; the generator will arrange them into scenes." required></textarea>
<div class="hint">The text is split into scenes automatically. Or paste a storyboard (<code>### Scene 1: Title</code>, <code>**Visual:** ...</code>, <code>**Narrator:** "..."</code>): your scenes and Visual notes are used as written, and the scene count is ignored. For Amharic dialogue, put one labeled line per turn, e.g. <code>**አባት፦** ...</code>, <code>**እናት፦** ...</code>, <code>**ሄለን፦** ...</code>, <code>**ሁሉም፦** ...</code>. Select Natural neural voice (online). Laugh directions play real recordings from <code>assets/laughs/father.wav</code>, <code>mother.wav</code>, and <code>helen.wav</code>.</div>
<div class="grid">
<div><label for="scenes">Number of scenes</label><select id="scenes"><option>3</option><option selected>6</option><option>8</option></select></div>
<div><label for="theme">Color theme</label><select id="theme"><option value="ocean">Ocean</option><option value="sunset">Sunset</option><option value="forest">Forest</option><option value="neon">Neon</option><option value="mono">Mono</option></select></div>
<div><label for="aspect">Video format</label><select id="aspect"><option value="16:9">Landscape (16:9)</option><option value="9:16">Portrait (9:16)</option><option value="1:1">Square (1:1)</option></select></div>
</div>
<div class="grid">
<div><label for="visuals">Visual style</label><select id="visuals"><option value="illustrations">Animated illustrations (offline)</option><option value="local-ai" disabled>Local open video model (setup required)</option><option value="stock" disabled>Real stock footage (Pexels)</option><option value="ai" disabled>Hosted AI video</option></select></div>
<div><label for="tts">Voice</label><select id="tts"><option value="auto">Automatic voice</option><option value="espeak">Offline eSpeak NG voice</option><option value="edge">Natural neural voice (online)</option><option value="none">No voice (captions only)</option></select></div>
<div><label for="lang">Narration language</label><select id="lang"><option value="en">English</option><option value="am">Amharic (አማርኛ, offline)</option></select></div>
</div>
<div id="amharic-voice-row" hidden><label for="voice-style">Amharic voice</label><select id="voice-style">
<option value="female">Female (Mekdes)</option><option value="male">Male (Ameha)</option>
<option value="childlike">Child-like (higher pitch, Mekdes)</option>
<option value="older-woman">Older woman-like (lower pitch, Mekdes)</option>
<option value="older-man">Older man-like (lower pitch, Ameha)</option>
</select><div class="hint">Only the female and male voices are dedicated speakers. Child-like and older-sounding voices are pitch-shifted approximations.</div></div>
<div class="hint" id="visual-hint" hidden></div>
<div class="hint" id="language-hint" hidden></div>
<button id="submit" type="submit">Generate video</button>
</form>
<section class="result" id="result" aria-live="polite">
<strong id="stage">Ready</strong><p id="detail" class="status"></p><progress id="progress" max="100" value="0"></progress>
<p id="error" class="error"></p>
<div id="ready" hidden><video id="video" controls playsinline></video><a class="download" id="download" href="/video" download>Download MP4</a></div>
</section>
</main>
<script>
const form=document.querySelector("#form"),button=document.querySelector("#submit"),result=document.querySelector("#result");
let timer=null,seenJob=null;
(async()=>{try{const c=await (await fetch("/api/config")).json(),sel=document.querySelector("#visuals");
for(const o of sel.options){if(o.value==="stock"){o.disabled=!c.stock;if(!c.stock)o.textContent+=" - set PEXELS_API_KEY"}
if(o.value==="ai"){o.disabled=!c.ai;if(!c.ai)o.textContent+=" - set FAL_KEY or REPLICATE_API_TOKEN"}
if(o.value==="local-ai"){o.disabled=!c.local_ai;if(!c.local_ai)o.textContent+=" - install PyTorch and requirements-video-local.txt"}}}catch(e){}})();
const visualsSelect=document.querySelector("#visuals"),visualHint=document.querySelector("#visual-hint");
visualsSelect.addEventListener("change",()=>{visualHint.hidden=visualsSelect.value!=="local-ai";visualHint.textContent="Local video generation is compute-intensive. CPU inference may take a very long time per shot; choose Animated illustrations (offline) for fast generation without a GPU."});
const langSelect=document.querySelector("#lang"),ttsSelect=document.querySelector("#tts"),languageHint=document.querySelector("#language-hint");
const voiceStyleRow=document.querySelector("#amharic-voice-row");
function updateLanguageHint(){const amharic=langSelect.value==="am",neural=ttsSelect.value==="edge";languageHint.hidden=!amharic;voiceStyleRow.hidden=!amharic||!neural;
if(amharic){languageHint.textContent=neural
?"The selected Amharic neural voice uses Microsoft's online Edge TTS service. Internet is required and your narration text is sent to that service."
:"Offline eSpeak NG works without internet, but its Amharic voice sounds synthetic and less fluent. For a more natural voice, select Natural neural voice (online); narration text will be sent to Microsoft's Edge TTS service."}}
langSelect.addEventListener("change",()=>{if(langSelect.value==="am"){ttsSelect.value="espeak";visualsSelect.value="illustrations"}updateLanguageHint()});
ttsSelect.addEventListener("change",updateLanguageHint);
function showStatus(s){document.querySelector("#stage").textContent=s.stage;document.querySelector("#progress").value=s.progress||0;document.querySelector("#detail").textContent=s.running?"Generation is running. Local AI generation can take a long time; keep this page open.":"";document.querySelector("#error").textContent=s.error||"";
button.disabled=!!s.running;result.style.display="block";
if(s.output&&!s.running&&seenJob!==s.id){seenJob=s.id;document.querySelector("#video").src="/video?job="+encodeURIComponent(s.id);document.querySelector("#download").href="/video?job="+encodeURIComponent(s.id);document.querySelector("#ready").hidden=false}
if(!s.output)document.querySelector("#ready").hidden=true;
if(!s.running&&timer){clearInterval(timer);timer=null}}
async function poll(){try{const r=await fetch("/api/status");showStatus(await r.json())}catch(e){document.querySelector("#error").textContent="Connection to the local generator was lost."}}
form.addEventListener("submit",async e=>{e.preventDefault();document.querySelector("#ready").hidden=true;document.querySelector("#error").textContent="";
const data={title:document.querySelector("#title").value,content:document.querySelector("#content").value,scenes:+document.querySelector("#scenes").value,theme:document.querySelector("#theme").value,aspect:document.querySelector("#aspect").value,tts:document.querySelector("#tts").value,lang:document.querySelector("#lang").value,voice_style:document.querySelector("#voice-style").value,visuals:document.querySelector("#visuals").value};
try{const r=await fetch("/api/generate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});const s=await r.json();if(!r.ok)throw Error(s.error||"Could not start generation");seenJob=null;showStatus(s);if(!timer)timer=setInterval(poll,4000)}catch(e){result.style.display="block";document.querySelector("#error").textContent=e.message}});
</script>
</body></html>"""


def snapshot() -> dict:
    with JOB_LOCK:
        state = {key: value for key, value in JOB.items()}
    state["output"] = bool(state["output"])
    return state


def set_progress(message: str) -> None:
    match = re.search(r"(\d+)%", message)
    with JOB_LOCK:
        JOB["stage"] = message
        if match:
            JOB["progress"] = int(match.group(1))


def clip_settings(visuals: str) -> real_video.ClipSettings:
    if visuals == "stock":
        return real_video.ClipSettings(provider="pexels")
    if visuals == "ai":
        return real_video.ClipSettings(provider=real_video.pick_ai_provider() or "none")
    if visuals == "local-ai":
        return real_video.ClipSettings(provider="local-ai")
    return real_video.ClipSettings(provider="none")


def create_video(job_id: str, title: str, content: str, scenes: int,
                 theme: str, aspect: str, tts: str, lang: str = "en",
                 visuals: str = "illustrations", voice_style: str = "female") -> None:
    try:
        script = script_from_text(content, scenes, title)
        assign_scene_visuals(script)
        width, height = ASPECTS[aspect]
        voice, pitch = AMHARIC_VOICE_PRESETS[voice_style] if lang == "am" and tts == "edge" else ("", "+0Hz")
        cfg = Config(width=width, height=height, theme=theme, lang=lang, tts=tts,
                     voice=voice, voice_pitch=pitch,
                     laugh_dir=str(ROOT / "assets" / "laughs"),
                     llm="template" if visuals == "local-ai" else "auto",
                     images="procedural", captions=True, clips=clip_settings(visuals))
        OUTPUTS.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] or "video"
        output = OUTPUTS / f"{slug}-{job_id[:8]}.mp4"
        generate_video(cfg, script, output, set_progress)
        with JOB_LOCK:
            JOB["output"] = str(output)
            JOB["running"] = False
            JOB["progress"] = 100
            JOB["stage"] = "Video ready."
    except Exception as exc:
        with JOB_LOCK:
            JOB["running"] = False
            JOB["stage"] = "Video generation failed."
            JOB["error"] = f"{type(exc).__name__}: {exc}"


class Handler(BaseHTTPRequestHandler):
    server_version = "AIVideoLocal/1.0"

    def log_message(self, fmt: str, *args) -> None:
        if self.command == "GET" and urlsplit(self.path).path in {
            "/api/status", "/.well-known/appspecific/com.chrome.devtools.json"
        }:
            return
        print(f"[web] {self.address_string()} {fmt % args}", flush=True)

    def send_json(self, data: dict, status: int = 200) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/status":
            self.send_json(snapshot())
        elif path == "/api/config":
            avail = real_video.available_providers()
            self.send_json({"stock": avail["pexels"], "ai": avail["fal"] or avail["replicate"],
                            "local_ai": avail["local_ai"]})
        elif path == "/video":
            self.send_video()
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/generate":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > 1_000_000:
                raise ValueError("Request must contain less than 1 MB of JSON.")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("Request data must be a JSON object.")
            title = str(data.get("title", "")).strip()
            content = str(data.get("content", "")).strip()
            scenes = int(data.get("scenes", 6))
            theme = str(data.get("theme", "ocean"))
            aspect = str(data.get("aspect", "16:9"))
            tts = str(data.get("tts", "auto"))
            lang = str(data.get("lang", "en"))
            voice_style = str(data.get("voice_style", "female"))
            visuals = str(data.get("visuals", "illustrations"))
            if not title or not content:
                raise ValueError("Enter both a video title and narration.")
            if len(title) > 120 or len(content) > 100_000:
                raise ValueError("Keep the title under 120 characters and narration under 100,000 characters.")
            if scenes < 2 or scenes > 8:
                raise ValueError("Choose between 2 and 8 scenes.")
            if theme not in THEMES or aspect not in ASPECTS or tts not in {"auto", "espeak", "edge", "none"}:
                raise ValueError("One of the selected video options is not supported.")
            if lang not in {"en", "am"}:
                raise ValueError("Choose English or Amharic as the narration language.")
            if voice_style not in AMHARIC_VOICE_PRESETS:
                raise ValueError("Choose one of the available Amharic voice styles.")
            avail = real_video.available_providers()
            if visuals not in {"illustrations", "stock", "ai", "local-ai"}:
                raise ValueError("Unknown visual style.")
            if visuals == "stock" and not avail["pexels"]:
                raise ValueError("Stock footage needs the PEXELS_API_KEY environment variable.")
            if visuals == "ai" and not (avail["fal"] or avail["replicate"]):
                raise ValueError("AI video needs FAL_KEY or REPLICATE_API_TOKEN in the environment.")
            if visuals == "local-ai" and not avail["local_ai"]:
                raise ValueError("Local AI video needs PyTorch and Diffusers; install requirements-video-local.txt.")
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send_json({"error": str(exc)}, 400)
            return

        with JOB_LOCK:
            if JOB["running"]:
                self.send_json({"error": "A video is already being generated."}, 409)
                return
            job_id = f"{time.time_ns():x}"
            JOB.update(id=job_id, running=True, stage="Starting video generation...",
                       progress=0, output=None, error=None)
        threading.Thread(target=create_video,
                         args=(job_id, title, content, scenes, theme, aspect, tts, lang, visuals, voice_style),
                         daemon=True).start()
        self.send_json(snapshot(), 202)

    def send_video(self) -> None:
        query = urlsplit(self.path).query
        requested_job = query.removeprefix("job=")
        with JOB_LOCK:
            path = Path(str(JOB["output"])) if JOB["id"] == requested_job and JOB["output"] else None
        if path is None or not path.is_file():
            self.send_error(404, "Video is not ready.")
            return

        size = path.stat().st_size
        start, end, status = 0, size - 1, 200
        range_header = self.headers.get("Range")
        if range_header:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
            if not match:
                self.send_error(416, "Invalid byte range.")
                return
            a, b = match.groups()
            if a:
                start = int(a)
                end = min(int(b), size - 1) if b else size - 1
            elif b:
                start = max(0, size - int(b))
            if start >= size or end < start:
                self.send_error(416, "Byte range is not satisfiable.")
                return
            status = 206

        self.send_response(status)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with path.open("rb") as stream:
            stream.seek(start)
            remaining = end - start + 1
            while remaining:
                chunk = stream.read(min(64 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local AI Video Generator browser UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: local computer only)")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Open http://{args.host}:{args.port} in your browser (Ctrl+C to stop).", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping local UI.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
