# AI Video Generator (native Python, runs locally)

Narration in, MP4 out: script -> voice-over -> **shot director** -> **real footage** (stock, AI-generated or your own)
-> captions -> ffmpeg encode. Without footage it falls back to the built-in animated illustrations.

Keep these files in one folder: `ai_video_generator.py`, `real_video.py` (footage engine), `illustrations.py`, `web_ui.py`.

## Install
1. Python 3.9+ and **ffmpeg** (`winget install ffmpeg` / `brew install ffmpeg` / `sudo apt install ffmpeg`),
   or just `pip install imageio-ffmpeg`.
2. `pip install -r requirements.txt`
3. Check everything works (fully offline, ~5 s): `python ai_video_generator.py --selftest`

## Browser UI
Start the local browser interface, then open the URL it prints:
```bash
python web_ui.py
# open http://127.0.0.1:8000
```
Write or paste narration, choose the scene count, theme and aspect ratio, then generate and preview/download the MP4.
The UI uses Pillow-drawn animated illustrations and does not require a separate web framework.

### Amharic videos offline
Install the offline Amharic speech engine and an Ethiopic font (the renderer automatically prefers Noto Sans Ethiopic):
```bash
sudo apt install espeak-ng fonts-noto-core
```
In the UI, choose **Amharic (አማርኛ, offline)** and enter Amharic narration. It selects local eSpeak NG speech and animated
illustrations automatically; no online TTS, LLM, or video service is used. The offline voice is synthetic. If eSpeak NG
is missing or does not provide the Amharic voice, generation reports an error instead of silently making a silent video.

For more natural Amharic speech, select **Natural neural voice (online)** in the UI, or use `--tts edge` below.
This uses Microsoft's `am-ET-MekdesNeural` voice through Edge TTS, requires internet, and sends narration text to that
service. It is not an offline option. The UI also offers the dedicated female (`Mekdes`) and male (`Ameha`) voices.
Child-like and older-sounding presets adjust pitch on those same voices; they are approximations, not dedicated age-specific
speakers.

For the command line, save your Amharic narration as UTF-8 text and run:
```bash
python ai_video_generator.py --text narration_am.txt --lang am --tts espeak \
  --llm template --images procedural --preview -o amharic.mp4
```
To use the online neural voice instead, change `--tts espeak` to `--tts edge`. Select a specific Amharic voice with
`--voice am-ET-AmehaNeural` (male) or `--voice am-ET-MekdesNeural` (female); optionally adjust pitch with
`--voice-pitch +8Hz` or `--voice-pitch -5Hz`.
For an Amharic conversation, put each turn on its own line and label it `Husband:`, `Wife:`, or `Child:`. Ethiopic
labels and separators work too, including `**አባት፦**`, `**እናት፦**`, and `**ሄለን፦**`. Those labels select the male,
female, or higher-pitched child-like neural voice, respectively. Supported aliases include `Father`/`Dad`,
`Mother`/`Mom`, and `Son`/`Daughter`; Amharic labels `አባት`, `ባል`, `እናት`, `ሚስት`, and `ልጅ` also work.
`All:` / `ሁሉም፦` mixes the male, female, and child-like voices together. Recognized laugh directions such as
`(እየሳቀ)`, `(እየሳቀች)`, or `[laughing]` play the matching real recording rather than speaking the direction.
Short father, mother, and child laugh recordings are included in `assets/laughs/`; their sources and licenses are listed in
`assets/laughs/SOURCES.txt`. The child recording is a sound effect of an infant, not a recording of the character Helen.
Replace the WAVs with your own recordings if preferred; the `--laugh-dir` option can point to another folder with those
filenames. WAV audio is converted and mixed into the video locally.
`ሁሉም፦` layers all three laugh recordings. Other parenthetical or square-bracketed directions are omitted from speech.
Labeled dialogue requires `--lang am --tts edge`; the offline eSpeak voice cannot switch speakers.
For example:
```text
Husband: ሰላም፣ ዛሬ እንዴት ነበር?
Wife: ጥሩ ነበር፣ አንተስ?
Child: እኔም ደስ ብሎኛል!
```
The video, Amharic captions, and subtitles are created locally. `--text` uses the words you provide; a topic-only request
uses the generic English template and is not translated. eSpeak NG and the font need to be installed before going offline.

## Real video (instead of drawn illustrations)
Choose where moving footage comes from with `--clips` (or "Visual style" in the browser UI):

| `--clips` | What you get | Needs |
|---|---|---|
| `pexels` | Real stock video clips matched to each shot | free `PEXELS_API_KEY` |
| `fal` | AI-generated video from shot prompts (`--clip-mode t2v` text->video, or `i2v` text->image->video) | `FAL_KEY` (paid per clip) |
| `replicate` | AI-generated video via Replicate (`--clip-model owner/name`) | `REPLICATE_API_TOKEN` (paid) |
| `local-ai` | Generate short clips locally with the open-weight Wan 2.1 1.3B model; no hosted video API/account | PyTorch, Diffusers and a capable GPU recommended |
| `local` | Your own `.mp4/.mov/.webm` files from `--media-dir`, matched by file name | nothing |

### Local open video generation (no fal.ai)
Install a PyTorch build that matches your system and GPU from [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/), then install the optional video dependencies:
```bash
python -m pip install torch
python -m pip install -r requirements-video-local.txt
```
For CUDA, use the install command from the PyTorch selector instead of the generic `pip install torch` command.
The first generation downloads `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` from Hugging Face; subsequent runs use the local model cache.
The model weights are free to download and use under their published [Apache-2.0 license](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers).
The 1.3B model needs about 8.2 GB of VRAM according to its model card. Generation uses your computer's hardware;
a CUDA GPU is strongly recommended, and CPU generation can be extremely slow or exceed available memory. The model
card reports about four minutes for a five-second 480p clip on an RTX 4090, so a long lecture with many shots can take
hours. The local provider supports text-to-video (`--clip-mode t2v`) and uses about five seconds per generated shot.

For an open-source local narration voice on Ubuntu/Debian, install espeak-ng (`sudo apt install espeak-ng`). Then run:
```bash
python ai_video_generator.py --llm template --tts espeak --text storyboard_lecture.md \
  "AI and the Future of Education" --clips local-ai --clip-mode t2v \
  --clip-workers 1 -o lecture.mp4
```
No FAL key is read or needed. `--clip-model` can select another compatible local Diffusers Wan pipeline,
and `--clip-params '{"num_inference_steps": 20}'` can adjust inference settings.
For animation without model downloads or GPU requirements, omit `--clips` to use the built-in animated illustrations.

An LLM **director** (Anthropic / OpenAI-compatible / Ollama, whichever is configured) reads each scene and plans several
5-6 second shots that show what the narration says, with one shared "visual bible" so characters and places stay consistent.
If your text is a storyboard (`### Scene 1: Title`, `**Visual:** ...`, `**Narrator:** "..."`), your Visual notes are followed
closely. Shots are cropped, timed to the voice-over and cut together; captions, headings and cross-fades go on top.

```bash
# 1) Plan only: writes story.shots.json and shows how many clips are needed; spends nothing
export ANTHROPIC_API_KEY=...  FAL_KEY=...
python ai_video_generator.py --text storyboard.md "AI for Education" --clips fal --dry-run -o story.mp4
# 2) Edit prompts in story.shots.json if you like, then render with them
python ai_video_generator.py --text storyboard.md "AI for Education" --clips fal --clip-mode i2v --shots story.shots.json -o story.mp4
# Free real footage
python ai_video_generator.py --text storyboard.md "AI for Education" --clips pexels -o story.mp4
```
Good to know:
- A 6-minute video is about 70 shots. Check the count with `--dry-run`; `--max-clips` (default 120) stops runaway cost.
- Clips are cached in `~/.cache/ai_video_generator/clips`, so re-rendering does not re-pay for shots you already have.
- A failed shot is retried, then replaced by stock footage if `PEXELS_API_KEY` is set, then by another shot of the same scene;
  a scene with no footage at all falls back to the animated illustrations.
- Cloud model ids and request fields change. Override with `--clip-model`, `--clip-image-model`,
  `--clip-params '{"duration":"5"}'` (or `FAL_VIDEO_MODEL`, `FAL_IMAGE_MODEL`, `REPLICATE_MODEL`).
- Stock clips match the *topic* of a shot, not its exact story. For exact scenes use AI generation or your own footage.
- AI video models give about 5 seconds per clip, no lip-sync and imperfect character consistency.
- Environment variables are read at start-up: set them before running `python web_ui.py`.
- `--clips local-ai` does not use Fal or Replicate. It downloads the selected open model weights from Hugging Face on
  first run, then runs video generation locally.

## Use
```bash
# 1) Topic -> video (LLM writes the script if a key / Ollama is available)
export ANTHROPIC_API_KEY=...        # or OPENAI_API_KEY=...  or just run Ollama locally
python ai_video_generator.py "How black holes form" --scenes 6 --duration 60 -o blackhole.mp4

# 2) Your own narration text -> video
python ai_video_generator.py --text my_story.txt "My Title" -o story.mp4

# 3) Edit-then-render workflow (recommended for quality)
python ai_video_generator.py "Healthy sleep habits" --save-script sleep.json --preview -o draft.mp4
#   ...edit sleep.json by hand...
python ai_video_generator.py --script sleep.json -o final.mp4

# Vertical (Reels/Shorts/TikTok), stock photos, music, other language
python ai_video_generator.py "5 study tips" --aspect 9:16 --images pexels --music lofi.mp3
python ai_video_generator.py "Coffee in Ethiopia" --lang am --font /path/to/NotoSansEthiopic-Bold.ttf
```
Other useful flags: `--theme ocean|sunset|forest|neon|mono`, `--resolution 1920x1080`, `--tts edge|gtts|pyttsx3|espeak|say|none`,
`--voice en-GB-RyanNeural`, `--rate 1.1`, `--images local --media-dir ./photos`, `--no-captions`, `--preview`. See `--help`.

Outputs next to the video: `.srt` subtitles and a `.png` thumbnail.

## Environment variables
| Variable | Purpose |
|---|---|
| `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` | Script writing via Claude |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL` | Any OpenAI-compatible API (also LM Studio, vLLM...) |
| `OLLAMA_HOST`, `OLLAMA_MODEL` | Local LLM via Ollama |
| `PEXELS_API_KEY` | Free stock photos and videos (https://www.pexels.com/api/) |
| `FAL_KEY`, `FAL_VIDEO_MODEL`, `FAL_IMAGE_MODEL` | AI video via fal.ai (`--clips fal`) |
| `REPLICATE_API_TOKEN`, `REPLICATE_MODEL` | AI video via Replicate (`--clips replicate`) |

## What is tested
Tested in a sandbox (Python 3.12, Pillow 13, ffmpeg 6.1): the full pipeline at 1280x720/30fps, 9:16 vertical, text and JSON
script input, local images, background music with ducking, silent fallback, SRT/thumbnail output, LLM-JSON parsing,
and graceful fallback when the LLM / image provider / TTS fails. Rendering ran at roughly 30 fps for 720p on one CPU core.

The real-footage pipeline (shot fitting, scene joining, streaming into the renderer, storyboard parsing, web UI options) was
tested offline with local clips and a mock fal.ai server. **It has not run against the live Pexels, fal.ai or Replicate
services.** Run `--dry-run`, then a 1-2 scene test, and report any error text.

**Not testable in that sandbox (no internet):** edge-tts, gTTS, pyttsx3, Pexels, Pollinations and the live LLM calls.
Their code is wrapped so any failure falls back (voice -> next engine -> silent, images -> procedural art, LLM -> template),
but please run once on your machine and report any error text.

## Honest limitations
- Without `--clips`, scenes use animated, content-aware illustrations (people, diagrams, icons and motion effects), in addition
  to the existing camera movement and transitions. These are drawn locally with Pillow; they are not generated
  live-action motion clips, avatars or lip-sync.
- Backgrounds are procedural art, your photos, Pexels stock or Pollinations AI images.
- Without an LLM the offline template gives generic text. Real content needs an LLM, `--text`, or `--script`.
- Non-Latin scripts (Amharic, Arabic, CJK) need `--font` pointing to a font that has those glyphs.
- Rendering is single-threaded Python; use `--preview` for drafts.
- Stock photos, music and AI images have their own licences; check them before publishing.
# multi-lingual-ai-video-generator
