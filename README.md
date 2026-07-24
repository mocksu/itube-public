# iTube — a local novel-to-video pipeline

iTube turns a novel into a narrated, lip-synced, motion video: character faces stay consistent across a hundred-plus scenes, dialogue is voiced and lip-synced, and the whole thing runs **locally on a single 16GB GPU** (RTX 4060Ti), no cloud inference.

It's built by composing several open models on top of [ComfyUI](https://github.com/comfyanonymous/ComfyUI), orchestrated by the Python in this repo. The models are the commodity; the value here is the orchestration and the screenplay format that routes each scene to the right model with the right constraints.

> 📺 **See it in action:** [Pride and Prejudice](https://youtu.be/gewb02bHqyo) · [聊斋志异 playlist](https://www.youtube.com/playlist?list=PLbF7rc2wS_wc)
>
> 📝 **Write-up:** [How I built this and what broke](https://dev.to/mousheng_xu_e002b5fecf4ff/one-video-is-worth-a-thousand-pictures-36mf)

---

## How it works

The pipeline reads a structured **screenplay** (see [`SCREENPLAY_FORMAT.md`](SCREENPLAY_FORMAT.md)) and runs it through four stages:

1. **Parse** — `script2scenes.py` turns the screenplay into a scene list + a character bible (faces, voices, visual profiles).
2. **Audio** — `scenes2audio.py` synthesizes narration and dialogue with edge-tts. Audio is validated by real ffmpeg decoding, not just metadata, so corrupt files are caught and regenerated before they reach lip-sync.
3. **Image / video** — `scenes2images_comfy.py` generates each scene: a **FLUX** still, optional **Wan2.2** image-to-video motion, **PuLID** face-locking for character consistency, and **MuseTalk** lip-sync on spoken-dialogue scenes.
4. **Composite** — `scenes2video.py` assembles clips, audio, subtitles, title/end cards, and background music into the final film.

`make_video.py` orchestrates all four stages.

### The core idea

Each model does exactly one thing, and the screenplay format exists to route each scene to the model that can serve it — and to keep scenes away from models that would ruin them:

- **FLUX** → the still image. One frame, prompt-controlled.
- **Wan2.2** → motion, but **not speech**. It animates movement (wind, water, a turning figure). Left unconstrained it will invent motion you didn't ask for, so silent/narration scenes with a face route to a static frame, and faceless environment scenes get explicit negative prompts to stop it hallucinating people.
- **MuseTalk** → lip-sync only, on scenes explicitly marked as spoken dialogue.
- **PuLID** → face-locking, so the same character looks the same across every scene.
- **edge-tts** → the voice.

Because MuseTalk drives a mouth against an audio clip of fixed length, **the spoken line determines the scene's duration** — audio is the skeleton, visuals bend to fit. Most of the "iron laws" in `SCREENPLAY_FORMAT.md` encode this and the other model-specific pitfalls.

---

## Setup

> ⚠️ This repo contains **only the orchestration code**. It does **not** include ComfyUI, model weights, or Python environments — those are external and large, and you install them separately. This section tells you what the code expects to find.

### The two-backend architecture

Wan2.2's fp8 model and MuseTalk's `mmpose` dependency don't cleanly coexist in one Python environment, so iTube expects **two ComfyUI installations on the same machine**, addressed by port:

| Backend | Port | Environment | Serves |
|---|---|---|---|
| `cons` | `8188` | system Python | FLUX, PuLID, MuseTalk |
| `move` | `8189` | dedicated venv (fp8-capable) | Wan2.2 image-to-video |

Each stage is routed to the backend whose dependencies live there via the `COMFY_URL` environment variable, set per-stage by `make_video.py`. On a 16GB card the two backends can't hold their models resident simultaneously, so the orchestrator frees VRAM by killing one backend (by port) before bringing up the other.

*(This split is a workaround for the dependency conflict, not a hard requirement — it can be merged into a single backend once one environment holds both the fp8 Wan build and mmpose.)*

### Prerequisites

- **GPU:** ≥16GB VRAM (developed on RTX 4060Ti 16GB)
- **OS:** Linux (developed on Ubuntu 24)
- **ComfyUI** ×2 installs as above, with native Wan nodes; the `move` install needs an fp8-capable build
- **Models:** FLUX, Wan2.2, PuLID, MuseTalk (+ its mmpose/insightface deps), edge-tts
- **ffmpeg** on PATH
- Python deps in `requirements.txt`

---

## Usage

Basic render (motion + lip-sync are on by default). The scripts are executable and
`make_video.py` invokes the stage scripts by name, so run it from the repo directory
(or add the repo to your `PATH`):

```bash
./make_video.py path/to/screenplay.txt output/prefix
```

Raw prose (no screenplay yet)? `--raw` runs `make_screenplay.py` first to structure it:

```bash
./make_video.py path/to/raw_story.txt output/prefix --raw
```

Useful flags:

| Flag | Effect |
|---|---|
| `--no-muse` | skip MuseTalk lip-sync |
| `--text` | text-only: no audio, no lip-sync; scenes timed by reading length |
| `--vertical` / `--aspect WxH` | 9:16 Shorts (or arbitrary aspect) |
| `--rerun-only N,M` | re-render only scenes N and M, then rebuild the full film |
| `--min-scene-seconds S` | floor on scene duration |
| `--bgm "1-55:a.mp3,56-95:b.mp3"` | segmented background music by scene range |

---

## Repo layout

```
make_video.py            # orchestrator: runs the four stages
make_screenplay.py       # Stage 0 (--raw): raw prose -> structured screenplay
script2scenes.py         # Stage 1: screenplay -> scenes + character bible
scenes2audio.py          # Stage 2: edge-tts audio, decode-validated
scenes2images_comfy.py   # Stage 3: FLUX / Wan / PuLID / MuseTalk via ComfyUI
scenes2video.py          # Stage 4: composite clips, audio, subs, music
comfy_utils.py           # ComfyUI backend lifecycle (start/stop by port)
tensorart_portrait.py    # optional Tensor.Art portrait backend (token via TA_TOKEN)
wan_i2v_480.json         # Wan2.2 image-to-video workflow graph
SCREENPLAY_FORMAT.md     # the screenplay spec + model-routing "iron laws"
```


---

## Status & known limits

Honest about the seams:

- **No non-verbal sound yet** (shouts, ambient effects) — planned.
- **Background music** support exists but is still being refined.
- **Scenes are rendered independently** — cross-scene context (true object/layout consistency) is expensive in VRAM, so consistency is enforced via PuLID + disciplined prompting rather than shared state.
- **Base resolution is capped by VRAM** — quality would improve substantially with more memory.

Most of the ceilings trace back to a single 16GB card.

---

## License

MIT — note that FLUX, Wan2.2, PuLID, MuseTalk, and other models carry their own separate licenses.
