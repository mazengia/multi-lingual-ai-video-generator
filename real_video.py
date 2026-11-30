#!/usr/bin/env python3
"""
real_video.py - turns narrated scenes into REAL moving footage.

How it works
    1. DIRECTOR   An LLM reads each scene (narration + the author's "Visual:" note) and plans several short
                  shots that literally show what is being said, with one shared "visual bible" so the same
                  characters / places look consistent.  Without an LLM a simple sentence-based plan is used.
    2. FOOTAGE    Each shot is obtained from a provider:
                    pexels    real stock video clips (free API key: PEXELS_API_KEY)
                    fal       AI-generated video (text-to-video or image-to-video) via fal.ai (FAL_KEY)
                    replicate AI-generated video via Replicate (REPLICATE_API_TOKEN)
                    local-ai  open-weight Wan video generation running on this computer
                    local     your own .mp4/.mov/.webm files in --media-dir
    3. EDIT       Every shot is cropped to the output size, trimmed / slowed to the exact length it needs,
                  and the shots of a scene are joined with ffmpeg into one scene clip.
    4. PLAY       ClipReader streams the scene clip frame by frame so ai_video_generator.py can add
                  captions, headings, cross-fades and the voice-over on top.

The shot plan is saved as <output>.shots.json.  Edit the prompts, then re-run with --shots FILE.
Downloaded / generated clips are cached, so re-running costs nothing.

This module has no dependency on ai_video_generator.py (it receives ffmpeg, logging and the LLM as arguments).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
from PIL import Image

PROVIDERS = ("none", "pexels", "fal", "replicate", "local", "local-ai")
USER_AGENT = "Mozilla/5.0 (AI-Video-Generator/2.0)"
VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".m4v"}
DEFAULT_STYLE = ("cinematic documentary footage, realistic, natural lighting, shallow depth of field, "
                 "smooth camera movement, no text, no logos")


# --------------------------------------------------------------------------------------
# Settings and data
# --------------------------------------------------------------------------------------
@dataclass
class ClipSettings:
    provider: str = "none"              # none | pexels | fal | replicate | local | local-ai
    mode: str = "t2v"                   # fal only: t2v (text->video) | i2v (text->image->video)
    model: str = ""                     # override the provider's video model
    image_model: str = ""               # fal i2v: override the still-image model
    params: dict = field(default_factory=dict)   # extra JSON merged into the model request
    style: str = DEFAULT_STYLE
    shot_seconds: float = 0.0           # 0 = provider default (stock 6s, AI 5s)
    max_clips: int = 120                # safety cap before any paid generation starts
    workers: int = 3                    # parallel downloads / generations
    media_dir: Optional[str] = None     # local provider
    plan_file: Optional[str] = None     # load an edited shot plan
    dry_run: bool = False               # plan only: write the shot plan, spend nothing
    seed: int = 7
    cache_dir: Optional[Path] = None
    progress_callback: Optional[Callable[[str], None]] = field(default=None, repr=False, compare=False)

    @property
    def enabled(self) -> bool:
        return self.provider != "none"


@dataclass
class Shot:
    prompt: str
    query: str = ""
    seconds: float = 0.0
    index: int = 0
    total: int = 1
    raw: Optional[Path] = None          # downloaded / generated source clip
    path: Optional[Path] = None         # normalised clip (exact size, fps and length)


def available_providers() -> Dict[str, bool]:
    """Which providers can run right now (used by the web UI)."""
    return {
        "pexels": bool(os.getenv("PEXELS_API_KEY")),
        "fal": bool(os.getenv("FAL_KEY") or os.getenv("FAL_API_KEY")),
        "replicate": bool(os.getenv("REPLICATE_API_TOKEN")),
        "local_ai": all(importlib.util.find_spec(name)
                         for name in ("torch", "diffusers", "transformers", "accelerate")),
    }


def pick_ai_provider() -> Optional[str]:
    avail = available_providers()
    return "fal" if avail["fal"] else ("replicate" if avail["replicate"] else None)


# --------------------------------------------------------------------------------------
# Small HTTP helpers
# --------------------------------------------------------------------------------------
def _request(url: str, payload: Optional[dict] = None, headers: Optional[dict] = None,
             timeout: int = 120) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data,
                                 headers={"User-Agent": USER_AGENT, "Content-Type": "application/json",
                                          **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "ignore")[:400]
        raise RuntimeError(f"HTTP {exc.code} from {urllib.parse.urlsplit(url).netloc}: {detail}") from None


def _download(url: str, dest: Path, headers: Optional[dict] = None, timeout: int = 300) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh)
    if tmp.stat().st_size < 10_000:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("downloaded clip is too small")
    tmp.replace(dest)
    return dest


def _hash(*parts: object) -> str:
    return hashlib.md5("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:16]


def _orientation(w: int, h: int) -> str:
    return "landscape" if w > h else ("portrait" if h > w else "square")


def _aspect(w: int, h: int) -> str:
    return {"landscape": "16:9", "portrait": "9:16", "square": "1:1"}[_orientation(w, h)]


# --------------------------------------------------------------------------------------
# Providers
# --------------------------------------------------------------------------------------
class Provider:
    name = ""
    default_seconds = 5.0

    def __init__(self, s: ClipSettings, w: int, h: int, cache: Path, log: Callable[[str], None]):
        self.s, self.w, self.h, self.cache, self.log = s, w, h, cache, log
        self.cache.mkdir(parents=True, exist_ok=True)

    def check(self) -> None:
        """Raise RuntimeError with a helpful message when the provider cannot run."""

    def get(self, shot: Shot, seconds: float) -> Path:
        raise NotImplementedError


def _full_prompt(shot: Shot, style: str) -> str:
    return f"{shot.prompt.strip().rstrip('.')}. {style}".strip()


def _find_url(obj: object) -> Optional[str]:
    """Find the first video/file url in a provider response."""
    if isinstance(obj, str):
        return obj if obj.startswith("http") else None
    if isinstance(obj, dict):
        for key in ("video", "url", "file"):
            if key in obj:
                found = _find_url(obj[key])
                if found:
                    return found
        for value in obj.values():
            found = _find_url(value)
            if found:
                return found
    if isinstance(obj, list):
        for value in obj:
            found = _find_url(value)
            if found:
                return found
    return None


class PexelsProvider(Provider):
    name = "pexels"
    default_seconds = 6.0

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.used: set = set()
        self.lock = threading.Lock()

    def check(self) -> None:
        if not os.getenv("PEXELS_API_KEY"):
            raise RuntimeError("PEXELS_API_KEY is not set (free key: https://www.pexels.com/api/)")

    def _search(self, query: str) -> list:
        url = "https://api.pexels.com/videos/search?" + urllib.parse.urlencode(
            {"query": query, "orientation": _orientation(self.w, self.h), "per_page": 15, "size": "medium"})
        return _request(url, None, {"Authorization": os.environ["PEXELS_API_KEY"]}, timeout=40).get("videos", [])

    def get(self, shot: Shot, seconds: float) -> Path:
        query = shot.query.strip() or " ".join(shot.prompt.split()[:3])
        videos = self._search(query)
        if not videos and " " in query:                     # broaden: fewer words
            videos = self._search(" ".join(query.split()[:2]))
        if not videos:
            raise RuntimeError(f"no stock clips for '{query}'")
        with self.lock:
            fresh = [v for v in videos if v["id"] not in self.used] or videos
            video = fresh[0]
            self.used.add(video["id"])
        files = [f for f in video.get("video_files", [])
                 if f.get("file_type") == "video/mp4" and f.get("width") and f.get("height")]
        if not files:
            raise RuntimeError("stock clip has no mp4 file")
        need = max(self.w, self.h)
        good = sorted((f for f in files if need <= max(f["width"], f["height"]) <= 2600),
                      key=lambda f: max(f["width"], f["height"]))
        chosen = good[0] if good else max(files, key=lambda f: max(f["width"], f["height"]))
        return _download(chosen["link"], self.cache / f"pexels_{video['id']}_{chosen['width']}.mp4")


class FalProvider(Provider):
    """fal.ai queue API.  Model ids change over time: override with --clip-model / FAL_VIDEO_MODEL."""
    name = "fal"
    default_seconds = 5.0
    BASE = os.getenv("FAL_QUEUE_URL", "https://queue.fal.run").rstrip("/")
    VIDEO_MODEL = "fal-ai/ltx-video"
    I2V_MODEL = "fal-ai/ltx-video/image-to-video"
    IMAGE_MODEL = "fal-ai/flux/schnell"

    def check(self) -> None:
        if not (os.getenv("FAL_KEY") or os.getenv("FAL_API_KEY")):
            raise RuntimeError("FAL_KEY is not set (create a key at https://fal.ai/dashboard/keys)")

    def _headers(self) -> dict:
        return {"Authorization": f"Key {os.getenv('FAL_KEY') or os.getenv('FAL_API_KEY')}"}

    def _run(self, model: str, payload: dict, timeout: int = 900) -> dict:
        hdr = self._headers()
        sub = _request(f"{self.BASE}/{model}", payload, hdr, timeout=60)
        rid = sub.get("request_id", "")
        status_url = sub.get("status_url") or f"{self.BASE}/{model}/requests/{rid}/status"
        result_url = sub.get("response_url") or f"{self.BASE}/{model}/requests/{rid}"
        deadline = time.time() + timeout
        while True:
            state = _request(status_url, None, hdr, timeout=60)
            status = str(state.get("status", "")).upper()
            if status == "COMPLETED":
                break
            if status in {"FAILED", "ERROR", "CANCELLED"}:
                raise RuntimeError(f"fal job {status.lower()}: {str(state)[:300]}")
            if time.time() > deadline:
                raise TimeoutError("fal job timed out")
            time.sleep(3)
        return _request(result_url, None, hdr, timeout=120)

    def _family(self, model: str) -> dict:
        m = model.lower()
        ar = _aspect(self.w, self.h)
        if "kling" in m:
            return {"duration": "5", "aspect_ratio": ar}
        if "wan" in m:
            return {"aspect_ratio": ar}
        return {}

    def get(self, shot: Shot, seconds: float) -> Path:
        s = self.s
        prompt = _full_prompt(shot, s.style)
        use_i2v = s.mode == "i2v"
        model = s.model or os.getenv("FAL_VIDEO_MODEL") or (self.I2V_MODEL if use_i2v else self.VIDEO_MODEL)
        dest = self.cache / f"fal_{_hash(model, s.mode, s.image_model, prompt, _aspect(self.w, self.h), s.seed, json.dumps(s.params, sort_keys=True))}.mp4"
        if dest.exists():
            return dest
        payload = {"prompt": prompt, **self._family(model)}
        if use_i2v:
            img_model = s.image_model or os.getenv("FAL_IMAGE_MODEL") or self.IMAGE_MODEL
            size = {"landscape": "landscape_16_9", "portrait": "portrait_16_9", "square": "square_hd"}[
                _orientation(self.w, self.h)]
            img = self._run(img_model, {"prompt": prompt, "image_size": size, "num_images": 1,
                                        "seed": s.seed}, timeout=300)
            image_url = _find_url(img.get("images") or img)
            if not image_url:
                raise RuntimeError("image model returned no image")
            payload["image_url"] = image_url
        payload.update(s.params)
        url = _find_url(self._run(model, payload))
        if not url:
            raise RuntimeError("video model returned no video url")
        return _download(url, dest)


class LocalAIProvider(Provider):
    """Generate video locally with the open-weight Wan 2.1 Diffusers pipeline."""
    name = "local-ai"
    default_seconds = 5.0
    DEFAULT_MODEL = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.pipeline = None
        self.torch = None
        self.device = None
        self.lock = threading.Lock()

    def check(self) -> None:
        if self.s.mode != "t2v":
            raise RuntimeError("local-ai currently supports text-to-video only; use --clip-mode t2v")
        missing = [name for name in ("torch", "diffusers", "transformers", "accelerate")
                   if importlib.util.find_spec(name) is None]
        if missing:
            raise RuntimeError(
                "Local video generation needs PyTorch plus the optional dependencies. "
                "Install PyTorch for your system, then run: "
                "pip install -r requirements-video-local.txt "
                f"(missing: {', '.join(missing)})"
            )
        import torch
        version_match = re.match(r"(\d+)\.(\d+)", torch.__version__)
        version = tuple(int(part) for part in version_match.groups()) if version_match else (0, 0)
        if version < (2, 4):
            raise RuntimeError("Wan 2.1 needs PyTorch 2.4 or newer; install a compatible build from pytorch.org.")

    def _load(self) -> None:
        if self.pipeline is not None:
            return
        self.check()
        import torch
        from diffusers import WanPipeline

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else (
            "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        if self.device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        elif self.device == "mps":
            dtype = torch.float16
        else:
            dtype = torch.float32
            self.log("[local-ai] CPU selected; video generation will be very slow. A supported GPU is recommended.")

        model = self.s.model or os.getenv("LOCAL_VIDEO_MODEL") or self.DEFAULT_MODEL
        self.log(f"[local-ai] loading open model {model} on {self.device}; the first run downloads model weights")
        pipe = WanPipeline.from_pretrained(model, torch_dtype=dtype)
        if self.device == "cuda" and importlib.util.find_spec("accelerate"):
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(self.device)
        self.pipeline = pipe

    def get(self, shot: Shot, seconds: float) -> Path:
        s = self.s
        model = s.model or os.getenv("LOCAL_VIDEO_MODEL") or self.DEFAULT_MODEL
        params = {
            "num_inference_steps": 20,
            "guidance_scale": 5.0,
            **s.params,
        }
        allowed = {"num_inference_steps", "guidance_scale", "negative_prompt", "width", "height"}
        unknown = set(params) - allowed
        if unknown:
            raise ValueError(f"Unsupported local video parameter(s): {', '.join(sorted(unknown))}")
        if self.w > self.h:
            default_width, default_height = 832, 480
        elif self.h > self.w:
            default_width, default_height = 480, 832
        else:
            default_width = default_height = 480
        width = int(params.pop("width", default_width))
        height = int(params.pop("height", default_height))
        if width < 256 or height < 256 or width % 16 or height % 16:
            raise ValueError("Local video width and height must be at least 256 and multiples of 16.")

        prompt = _full_prompt(shot, s.style)
        cache_key = _hash(model, prompt, round(seconds, 2), self.w, self.h, width, height,
                          s.seed, json.dumps(params, sort_keys=True))
        dest = self.cache / f"localai_{cache_key}.mp4"
        if dest.exists():
            return dest

        with self.lock:
            if dest.exists():
                return dest
            self._load()
            frames = max(17, int(math.ceil(seconds * 16 / 4)) * 4 + 1)
            prompt_seed = int(hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8], 16)
            generator = self.torch.Generator(device=self.device).manual_seed((s.seed + prompt_seed) % (2**32))
            self.log(f"[local-ai] generating {seconds:.1f}s clip at {width}x{height} ({frames} frames)")

            def on_step_end(_pipeline, step_index, _timestep, callback_kwargs):
                if s.progress_callback:
                    steps = max(1, int(params.get("num_inference_steps", 20)))
                    ratio = min(1.0, (step_index + 1) / steps)
                    progress = int(((shot.index + ratio) / max(1, shot.total)) * 100)
                    s.progress_callback(
                        f"Generating local video: {progress}% "
                        f"(clip {shot.index + 1}/{shot.total}, step {step_index + 1}/{steps})")
                return callback_kwargs

            result = self.pipeline(
                prompt=prompt,
                negative_prompt=str(params.pop("negative_prompt", "low quality, blurry, text, watermark")),
                height=height,
                width=width,
                num_frames=frames,
                generator=generator,
                callback_on_step_end=on_step_end if s.progress_callback else None,
                **params,
            )
            video_frames = result.frames[0]
            encode = subprocess.Popen(
                [self._ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{width}x{height}", "-r", "16", "-i", "-", "-an", "-c:v", "libx264",
                 "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(dest)],
                stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                for frame in video_frames:
                    if not isinstance(frame, Image.Image):
                        frame = Image.fromarray(np.asarray(frame).astype(np.uint8))
                    if frame.size != (width, height):
                        frame = frame.resize((width, height), Image.Resampling.BICUBIC)
                    encode.stdin.write(frame.convert("RGB").tobytes())
                encode.stdin.close()
                error = encode.stderr.read().decode("utf-8", "replace")
                if encode.wait() != 0:
                    dest.unlink(missing_ok=True)
                    raise RuntimeError(f"ffmpeg could not encode the local model output: {error.strip()}")
            except Exception:
                if encode.poll() is None:
                    encode.kill()
                    encode.wait()
                dest.unlink(missing_ok=True)
                raise
        return dest

    @staticmethod
    def _ffmpeg() -> str:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
        try:
            import imageio_ffmpeg
            return imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            raise RuntimeError(
                "Local AI video encoding needs ffmpeg on PATH or the imageio-ffmpeg package.") from None


class ReplicateProvider(Provider):
    """Replicate predictions API.  Use --clip-model owner/name (or REPLICATE_MODEL)."""
    name = "replicate"
    default_seconds = 5.0
    MODEL = "wavespeedai/wan-2.1-t2v-480p"

    def check(self) -> None:
        if not os.getenv("REPLICATE_API_TOKEN"):
            raise RuntimeError("REPLICATE_API_TOKEN is not set (https://replicate.com/account/api-tokens)")

    def get(self, shot: Shot, seconds: float) -> Path:
        s = self.s
        model = s.model or os.getenv("REPLICATE_MODEL") or self.MODEL
        prompt = _full_prompt(shot, s.style)
        dest = self.cache / f"rep_{_hash(model, prompt, _aspect(self.w, self.h), s.seed, json.dumps(s.params, sort_keys=True))}.mp4"
        if dest.exists():
            return dest
        hdr = {"Authorization": f"Bearer {os.environ['REPLICATE_API_TOKEN']}"}
        inputs = {"prompt": prompt, "aspect_ratio": _aspect(self.w, self.h), **s.params}
        pred = _request(f"https://api.replicate.com/v1/models/{model}/predictions", {"input": inputs}, hdr, 60)
        get_url = pred["urls"]["get"]
        deadline = time.time() + 900
        while True:
            state = _request(get_url, None, hdr, 60)
            status = state.get("status")
            if status == "succeeded":
                break
            if status in {"failed", "canceled"}:
                raise RuntimeError(f"replicate prediction {status}: {state.get('error')}")
            if time.time() > deadline:
                raise TimeoutError("replicate prediction timed out")
            time.sleep(3)
        url = _find_url(state.get("output"))
        if not url:
            raise RuntimeError("replicate returned no video url")
        return _download(url, dest)


class LocalProvider(Provider):
    name = "local"
    default_seconds = 6.0

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        root = Path(self.s.media_dir or ".")
        self.files = sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXTS)
        self.counter = 0
        self.lock = threading.Lock()

    def check(self) -> None:
        if not self.files:
            raise RuntimeError("no video files found in --media-dir")

    def get(self, shot: Shot, seconds: float) -> Path:
        words = [w for w in re.findall(r"[a-z]{4,}", (shot.query + " " + shot.prompt).lower())]
        for f in self.files:
            if any(w in f.stem.lower() for w in words):
                return f
        with self.lock:
            f = self.files[self.counter % len(self.files)]
            self.counter += 1
        return f


def make_provider(name: str, s: ClipSettings, w: int, h: int, cache: Path, log) -> Provider:
    cls = {"pexels": PexelsProvider, "fal": FalProvider, "replicate": ReplicateProvider,
           "local": LocalProvider, "local-ai": LocalAIProvider}[name]
    return cls(s, w, h, cache, log)


# --------------------------------------------------------------------------------------
# ffmpeg editing
# --------------------------------------------------------------------------------------
def media_duration(ffmpeg: str, path: Path) -> float:
    proc = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", proc.stderr)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0.0


def _run(ffmpeg: str, args: List[str]) -> None:
    proc = subprocess.run([ffmpeg, "-y", "-loglevel", "error"] + args, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.strip()[:600]}")


def fit_clip(ffmpeg: str, src: Path, dst: Path, w: int, h: int, fps: int, seconds: float,
             rng: random.Random) -> None:
    """Crop to w x h, set fps, and make the clip exactly `seconds` long (random start, gentle slow-down
    if the source is too short, last frame held as a final fallback)."""
    src_dur = media_duration(ffmpeg, src) or seconds
    slow = min(1.5, seconds / max(src_dur, 0.1)) if src_dur < seconds else 1.0
    need_src = min(src_dur, seconds / slow)
    start = rng.uniform(0, src_dur - need_src) if src_dur > need_src + 0.25 else 0.0
    vf = (f"setpts={slow:.4f}*PTS,scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},"
          f"setsar=1,fps={fps},tpad=stop_mode=clone:stop_duration={seconds:.3f},format=yuv420p")
    _run(ffmpeg, ["-ss", f"{start:.3f}", "-t", f"{need_src:.3f}", "-i", str(src), "-vf", vf,
                  "-t", f"{seconds:.3f}", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                  "-g", str(fps * 2), str(dst)])


def concat_clips(ffmpeg: str, parts: List[Path], dst: Path) -> None:
    listing = dst.with_suffix(".txt")
    listing.write_text("".join("file '{}'\n".format(p.resolve().as_posix().replace("'", "'\\''"))
                               for p in parts), encoding="utf-8")
    _run(ffmpeg, ["-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(dst)])


class ClipReader:
    """Streams a normalised clip as PIL frames.  Frames are requested in (mostly) increasing order."""

    def __init__(self, ffmpeg: str, path: Path, w: int, h: int, fps: int):
        self.ffmpeg, self.path, self.w, self.h, self.fps = ffmpeg, path, w, h, fps
        self.size = w * h * 3
        self.proc: Optional[subprocess.Popen] = None
        self.pos = 0                      # index of the next frame the pipe will deliver
        self.last: Optional[bytes] = None
        self.done = False

    def _open(self) -> None:
        self.close()
        self.proc = subprocess.Popen(
            [self.ffmpeg, "-loglevel", "error", "-i", str(self.path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.pos, self.done = 0, False

    def frame(self, index: int) -> Image.Image:
        index = max(0, index)
        if self.proc is None or index < self.pos - 1:
            self._open()
            self.last = None
        while self.pos <= index and not self.done:
            buf = self.proc.stdout.read(self.size) if self.proc and self.proc.stdout else b""
            if len(buf) < self.size:
                self.done = True
                break
            self.last, self.pos = buf, self.pos + 1
        if self.last is None:
            return Image.new("RGB", (self.w, self.h), (0, 0, 0))
        return Image.frombytes("RGB", (self.w, self.h), self.last)

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdout:
                    self.proc.stdout.close()
                self.proc.kill()
                self.proc.wait(timeout=5)
            except Exception:
                pass
            self.proc = None


def caption_shade(w: int, h: int) -> np.ndarray:
    """Gentle darkening (strongest at the bottom and top-left) so captions and headings stay readable."""
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    shade = 1.0 - 0.10 - 0.45 * np.clip((y - 0.60) / 0.40, 0.0, 1.0) ** 1.4 - 0.15 * np.clip(1 - y / 0.25, 0, 1)
    return np.repeat(np.clip(shade, 0.25, 1.0)[:, :, None], w, axis=1)


def apply_shade(frame: Image.Image, shade: np.ndarray) -> Image.Image:
    arr = np.asarray(frame, dtype=np.float32) * shade
    return Image.fromarray(arr.astype(np.uint8), "RGB")


# --------------------------------------------------------------------------------------
# Director: scenes -> shots
# --------------------------------------------------------------------------------------
def _json_from(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b < 0:
        raise ValueError("no JSON in LLM reply")
    return json.loads(text[a:b + 1])


def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?።])\s+", re.sub(r"\s+", " ", text)) if s.strip()]


_ANGLES = ["wide establishing shot", "medium shot", "close-up on the details", "slow tracking shot",
           "over-the-shoulder shot", "low-angle shot"]


def _fallback_shots(narration: str, brief: str, n: int, keywords: List[str],
                    kw_fn: Callable[[str, int], List[str]]) -> List[Shot]:
    """No LLM: with an author's visual note, show it from several camera angles; otherwise one shot per
    group of sentences.  (An LLM director gives much better, more varied shots.)"""
    sentences = _split_sentences(narration) or [narration]
    size = max(1, -(-len(sentences) // n))
    groups = [" ".join(sentences[i:i + size]) for i in range(0, len(sentences), size)][:n]
    while len(groups) < n:
        groups.append(groups[-1])
    shots = []
    for k, g in enumerate(groups):
        kws = kw_fn((brief + " " + g).strip(), 3) or keywords[:3]
        if brief:
            prompt = f"{brief.strip().rstrip('.')}, {_ANGLES[k % len(_ANGLES)]}"
        else:
            prompt = f"Realistic scene illustrating: {g}"[:300]
        shots.append(Shot(prompt=prompt, query=" ".join(kws)))
    return shots


def plan_shots(title: str, scenes: List[dict], counts: List[int], s: ClipSettings,
               ask: Optional[Callable[[str], str]], kw_fn: Callable[[str, int], List[str]],
               log: Callable[[str], None]) -> List[List[Shot]]:
    """scenes: dicts with heading, narration, keywords, brief.  counts: shots wanted per scene."""
    if s.plan_file and Path(s.plan_file).exists():
        data = json.loads(Path(s.plan_file).read_text(encoding="utf-8"))
        loaded = data.get("scenes", [])
        if len(loaded) != len(scenes):
            raise ValueError(f"--shots file has {len(loaded)} scenes but the script has {len(scenes)}")
        if data.get("style"):
            s.style = data["style"]
        log(f"[director] using edited shot plan {s.plan_file}")
        return [[Shot(prompt=str(x["prompt"]), query=str(x.get("query", ""))) for x in sc["shots"]]
                for sc in loaded]

    bible = ""
    if ask:
        try:
            digest = "\n".join(f"Scene {i + 1} ({sc['heading']}): {sc['brief'] or sc['narration'][:300]}"
                               for i, sc in enumerate(scenes))
            reply = ask(
                f'You are a film director planning a realistic video titled "{title}".\n{digest}\n\n'
                "Write a short VISUAL BIBLE so every shot looks like the same film: the recurring characters "
                "(age, gender, clothing, skin tone, hair - concrete and photographic), the main locations, and "
                "the colour mood. Keep the real-world setting authentic to the script.\n"
                'Return ONLY JSON: {"characters": "...", "locations": "...", "mood": "..."}')
            b = _json_from(reply)
            bible = f"Characters: {b.get('characters', '')} Locations: {b.get('locations', '')} Mood: {b.get('mood', '')}"
            log("[director] visual bible ready")
        except Exception as exc:
            log(f"[director] visual bible failed ({str(exc)[:80]}); continuing without it")

    plan: List[List[Shot]] = []
    for i, (sc, n) in enumerate(zip(scenes, counts)):
        shots: Optional[List[Shot]] = None
        if ask:
            try:
                brief = (f"The author's visual direction for this scene (follow it closely): {sc['brief']}\n"
                         if sc["brief"] else "")
                reply = ask(
                    f'You are the director of photography for the narrated video "{title}".\n'
                    f"VISUAL BIBLE (repeat these exact descriptions whenever a character or place appears):\n{bible or 'n/a'}\n\n"
                    f"{brief}Scene narration:\n\"\"\"{sc['narration']}\"\"\"\n\n"
                    f"Plan exactly {n} consecutive shots, in narration order, that visually SHOW what is being said. "
                    "Each shot is a few seconds long.\n"
                    '- "prompt": one English sentence for a text-to-video model: a concrete subject doing a visible '
                    "ACTION, the location, the lighting, and a camera movement. Real people and places, photographic. "
                    "For abstract ideas use a concrete visual (people using technology, hands, screens, landscapes). "
                    "No on-screen text, logos, split screens or cartoons.\n"
                    '- "query": 2-3 plain English words to find matching stock footage.\n'
                    'Return ONLY JSON: {"shots": [{"prompt": "...", "query": "..."}]}')
                items = _json_from(reply)["shots"]
                shots = [Shot(prompt=str(x["prompt"]), query=str(x.get("query", ""))) for x in items if x.get("prompt")]
                while shots and len(shots) < n:
                    shots.append(Shot(prompt=shots[-1].prompt, query=shots[-1].query))
                shots = shots[:n] or None
            except Exception as exc:
                log(f"[director] scene {i + 1}: LLM plan failed ({str(exc)[:80]}); using sentence plan")
        if not shots:
            shots = _fallback_shots(sc["narration"], sc["brief"], n, sc["keywords"], kw_fn)
        plan.append(shots)
    return plan


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
def prepare_scene_clips(title: str, scenes: List[dict], w: int, h: int, fps: int, s: ClipSettings,
                        ask: Optional[Callable[[str], str]], kw_fn: Callable[[str, int], List[str]],
                        ffmpeg: str, work: Path, plan_out: Path, log: Callable[[str], None],
                        report: Callable[[str], None]) -> Optional[List[Optional[Path]]]:
    """scenes: dicts with heading, narration, keywords, brief, clip_seconds.
    Returns one clip path (or None -> use illustrations) per scene, or None for a dry run."""
    cache = s.cache_dir or (Path.home() / ".cache" / "ai_video_generator" / "clips")
    primary = make_provider(s.provider, s, w, h, cache, log)
    if not s.dry_run:
        primary.check()
    chain = [primary]
    if s.provider in {"fal", "replicate"} and os.getenv("PEXELS_API_KEY"):
        chain.append(make_provider("pexels", s, w, h, cache, log))   # automatic stock fallback

    shot_len = s.shot_seconds or primary.default_seconds
    counts = [max(1, round(sc["clip_seconds"] / shot_len)) for sc in scenes]
    if s.plan_file and Path(s.plan_file).exists():
        counts = [len(x) for x in json.loads(Path(s.plan_file).read_text(encoding="utf-8"))["scenes"]]
    total = sum(counts)
    if total > s.max_clips:
        raise RuntimeError(f"This video needs {total} clips (limit {s.max_clips}). Use --shot-seconds "
                           f"{shot_len * total / s.max_clips:.0f} or higher, fewer scenes, or --max-clips.")

    report("Planning shots...")
    log(f"[director] planning {total} shots for {len(scenes)} scenes (~{shot_len:.0f}s each)")
    plan = plan_shots(title, scenes, counts, s, ask, kw_fn, log)
    for sc, shots, n in zip(scenes, plan, counts):
        for shot in shots:
            shot.seconds = sc["clip_seconds"] / len(shots)
    plan_out.write_text(json.dumps(
        {"title": title, "style": s.style, "provider": s.provider,
         "scenes": [{"heading": sc["heading"], "seconds": round(sc["clip_seconds"], 1),
                     "shots": [{"prompt": x.prompt, "query": x.query} for x in shots]}
                    for sc, shots in zip(scenes, plan)]}, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"[director] shot plan saved to {plan_out.name}  (edit it, then re-run with --shots {plan_out.name})")
    if s.dry_run:
        log(f"[dry-run] {total} clips would be fetched with '{s.provider}'. Nothing was generated.")
        return None

    flat = [(si, k, shot) for si, shots in enumerate(plan) for k, shot in enumerate(shots)]
    if isinstance(primary, LocalAIProvider):
        primary.s.progress_callback = report
    done, lock = [0], threading.Lock()

    def work_one(gi: int, item) -> None:
        si, k, shot = item
        shot.index, shot.total = gi, len(flat)
        for prov in chain:
            attempts = 1 if isinstance(prov, LocalAIProvider) else 2
            for attempt in range(attempts):
                try:
                    shot.raw = prov.get(shot, shot.seconds)
                    out = work / f"shot_{gi:04d}.mp4"
                    fit_clip(ffmpeg, shot.raw, out, w, h, fps, shot.seconds, random.Random(s.seed * 1000 + gi))
                    shot.path = out
                    break
                except Exception as exc:
                    log(f"[footage] shot {gi + 1}/{len(flat)} via {prov.name} failed "
                        f"(attempt {attempt + 1}): {str(exc)[:160]}")
                    time.sleep(2 + 4 * attempt)
            if shot.path:
                break
        with lock:
            done[0] += 1
            report(f"Getting footage: {int(done[0] * 100 / len(flat))}% ({done[0]}/{len(flat)} clips)")

    report("Getting footage: 0%")
    with ThreadPoolExecutor(max_workers=max(1, s.workers)) as pool:
        list(pool.map(lambda a: work_one(*a), enumerate(flat)))

    results: List[Optional[Path]] = []
    gi = 0
    for si, shots in enumerate(plan):
        good = [x for x in shots if x.path]
        if not good:
            log(f"[footage] scene {si + 1}: no footage could be fetched -> animated illustrations")
            results.append(None)
            gi += len(shots)
            continue
        for x in shots:                                    # re-use a neighbour's source for failed shots
            if not x.path:
                donor = next(g for g in good if g.raw)
                out = work / f"shot_{gi:04d}_fill.mp4"
                fit_clip(ffmpeg, donor.raw, out, w, h, fps, x.seconds, random.Random(gi))
                x.path = out
            gi += 1
        scene_clip = work / f"scene_{si:02d}.mp4"
        concat_clips(ffmpeg, [x.path for x in shots], scene_clip)
        results.append(scene_clip)
    return results
