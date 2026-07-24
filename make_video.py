#!/usr/bin/env python3
"""
Master orchestrator: natural-language script in, finished narrated MP4 out.

Stages:
  1. script2scenes.py <script.txt>   -> <prefix>_scenes.json   (Ollama/qwen)
  2. scenes2audio.py                 -> <prefix>_audio/*.mp3    (edge-tts)
  3. scenes2images_comfy.py          -> <prefix>_images/*.mp4   (ComfyUI: FLUX+PuLID+MuseTalk)
  4. scenes2video.py                 -> <prefix>.mp4            (ffmpeg)

VRAM management (16GB GPU, no sudo required):
  - ComfyUI is killed by port (fuser -k 8188/tcp) so VRAM is free for Ollama.
  - Ollama models are evicted via the API (keep_alive:0) so VRAM is free for ComfyUI.
  - ComfyUI is only started right before Stage 3, and we WAIT until its custom
    nodes (GGUF/PuLID/MuseTalk) are fully registered before proceeding.

Usage:
  make_video.py prompt/story1.txt proj/mcb/story1
"""
import os
import sys
import time
import argparse
import subprocess
import urllib.request
import json
import re
import shutil
import atexit

# ---- paths / config ----
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_PYTHON = sys.executable                       # whatever python ran this
# Two backends; main() picks one per render style and exports it for all stages:
#   text/audio -> cons stack: 8188, system python (MuseTalk/mmpose live here)
#   move/nocap -> move stack: 8189, ComfyUI_move venv (fp8 Wan models load here)
CONS_BACKEND = ("/usr/bin/python3",
                os.path.expanduser("~/softspace/ai/ComfyUI"),
                "http://127.0.0.1:8188")
MOVE_BACKEND = (os.path.expanduser("~/softspace/ai/ComfyUI_move/venv/bin/python"),
                os.path.expanduser("~/softspace/ai/ComfyUI_move"),
                "http://127.0.0.1:8189")
COMFY_PYTHON, COMFY_DIR, COMFY_URL = CONS_BACKEND   # rebound per style in main()
COMFY_PORT = "8188"                                  # rebound alongside
OLLAMA_URL = "http://127.0.0.1:11434"
LLM_MODEL  = "qwen3.5:35b"
COMFY_BOOT_TIMEOUT = 300                           # full node load can take ~2 min
# text/audio need MuseTalk (dialogue lip-sync); move/nocap only FLUX+PuLID.
REQUIRED_NODES_FULL     = ["UnetLoaderGGUF", "PulidFluxModelLoader", "MuseTalk"]
REQUIRED_NODES_PORTRAIT = ["UnetLoaderGGUF", "PulidFluxModelLoader"]
REQUIRED_NODES = REQUIRED_NODES_FULL   # rebound per style in main()

def parse_scene_spec(spec):
    """Expand a scene selector like '1-3,6-7,12,27' into a set of ints.

    Accepts single ids and inclusive ranges, comma-separated. Whitespace around
    any token is ignored. Shared by --only-scenes and --rerun-only.

    Raises ValueError with a human-readable message on any malformed token,
    reversed range (e.g. '6-3'), or partial range (e.g. '1-', '-5').
    """
    wanted = set()
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            parts = tok.split("-")
            if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
                raise ValueError(f"bad range {tok!r} (use LOW-HIGH, e.g. '6-12')")
            try:
                lo, hi = int(parts[0]), int(parts[1])
            except ValueError:
                raise ValueError(f"non-integer in range {tok!r}")
            if lo > hi:
                raise ValueError(f"reversed range {tok!r} (low > high)")
            wanted.update(range(lo, hi + 1))
        else:
            try:
                wanted.add(int(tok))
            except ValueError:
                raise ValueError(f"non-integer scene id {tok!r}")
    return wanted


def run_command(command_list, description):
    # Call the sub-script by ABSOLUTE path and let its own shebang run it
    # (scripts are executable, #!/usr/bin/env python3) — no "python3 x.py"
    # prefix, so make_video works from any directory on PATH. The first item
    # is the script name; resolve it against SCRIPT_DIR. Run in the user's
    # current directory so relative inputs (e.g. nxq.screenplay.txt) resolve.
    script_name = command_list[0]
    script_path = os.path.join(SCRIPT_DIR, script_name)
    full_cmd = [script_path] + command_list[1:]
    print(f"\n==================================================")
    print(f"🚀 STARTING: {description}")
    print(f"==================================================")
    print(f"🎬 Executing: {' '.join(full_cmd)}")
    try:
        proc = subprocess.Popen(full_cmd, stdout=sys.stdout, stderr=sys.stderr, text=True)
        proc.wait()
        if proc.returncode != 0:
            print(f"\n❌ ERROR: {description} failed (exit {proc.returncode})")
            sys.exit(proc.returncode)
        print(f"\n✅ SUCCESS: {description}")
    except Exception as e:
        print(f"\n❌ Exception running {description}: {e}")
        sys.exit(1)

# ---- VRAM Management (no sudo) ----
def comfy_port_open():
    try:
        urllib.request.urlopen(f"{COMFY_URL}/system_stats", timeout=4)
        return True
    except Exception:
        return False

def comfy_fully_loaded():
    try:
        with urllib.request.urlopen(f"{COMFY_URL}/object_info", timeout=10) as r:
            nodes = json.loads(r.read())
        return all(n in nodes for n in REQUIRED_NODES)
    except Exception:
        return False

def kill_comfyui():
    if comfy_port_open():
        print("🧹 Clearing VRAM: stopping ComfyUI (port 8188; also killing any stale 8189)...")
        os.system("fuser -k -9 8188/tcp >/dev/null 2>&1")
        os.system("fuser -k -9 8189/tcp >/dev/null 2>&1")   # legacy video.move instance
        for _ in range(40):
            if not comfy_port_open():
                break
            time.sleep(1)
        time.sleep(2)
    else:
        print("🧹 VRAM check: ComfyUI already offline.")

def evict_ollama():
    """Force-unload the model from VRAM via the Ollama API (no sudo)."""
    print(f"🧹 Clearing VRAM: evicting {LLM_MODEL} from Ollama (keep_alive=0)...")
    payload = json.dumps({"model": LLM_MODEL, "prompt": "", "keep_alive": 0, "stream": False}).encode()
    try:
        req = urllib.request.Request(f"{OLLAMA_URL}/api/generate", data=payload,
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=30).read()
    except Exception:
        pass  # if ollama isn't up, there's nothing to evict
    time.sleep(2)

def ensure_comfy_running():
    if comfy_fully_loaded():
        print("✅ ComfyUI already running and fully loaded.")
        return
    if comfy_port_open():
        # port open but nodes not registered -> stale/partial; restart clean
        kill_comfyui()

    main_py = os.path.join(COMFY_DIR, "main.py")
    if not os.path.exists(main_py):
        print(f"❌ ComfyUI not found at {COMFY_DIR}.")
        sys.exit(1)

    print("🟡 Starting ComfyUI in the background...")
    log = open(os.path.join(SCRIPT_DIR, "comfyui_autostart.log"), "w")
    subprocess.Popen(
        [COMFY_PYTHON, "main.py", "--listen", "127.0.0.1", "--port", COMFY_PORT, "--lowvram"],
        cwd=COMFY_DIR, stdout=log, stderr=subprocess.STDOUT, preexec_fn=os.setsid,
    )

    print("⏳ Waiting for ComfyUI to fully load custom nodes", end="", flush=True)
    start = time.time()
    while time.time() - start < COMFY_BOOT_TIMEOUT:
        if comfy_fully_loaded():
            print(f"\n✅ ComfyUI fully loaded ({int(time.time()-start)}s).")
            return
        print(".", end="", flush=True)
        time.sleep(5)
    print(f"\n❌ ComfyUI did not fully load within {COMFY_BOOT_TIMEOUT}s. Check comfyui_autostart.log.")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Natural-language script -> narrated MP4.")
    parser.add_argument("script", help="Path to the script .txt")
    parser.add_argument("prefix", nargs="?", default=None,
                        help="Output prefix for all files/folders. If omitted, derived from the input filename (extension stripped). Overridable with -o.")
    parser.add_argument("-o", "--output-prefix", dest="output_prefix", default=None,
                        help="Explicit output prefix (takes precedence over the positional prefix and the input-derived default).")
    parser.add_argument("--postfix", default=None,
                        help="Build a VARIANT of an existing render. All output goes to "
                             "<prefix>.<postfix>* instead of <prefix>*, and any already-rendered "
                             "base file is symlinked into the variant so it is reused instead of "
                             "regenerated. What gets reused is decided by the usual --fresh* flags: "
                             "e.g. an English dub of a finished Chinese cut is "
                             "'--postfix en --fresh-audio --lang en' (pictures reused, audio redone).")
    parser.add_argument("--style", choices=["realistic", "cartoon"], default="realistic")
    parser.add_argument("--skip-scenes", action="store_true", help="Skip Stage 1")
    parser.add_argument("--skip-images", action="store_true", help="Skip Stage 3 (ComfyUI)")
    parser.add_argument("--fresh-audio", action="store_true", help="Force regenerate audio")
    parser.add_argument("--fresh-voices", action="store_true", help="Reassign character voices from the pool (overwrites manual edits) and regenerate audio")
    parser.add_argument("--fresh", action="store_true", help="Regenerate everything: scenes, characters.json, voices, audio, images")
    # --- publishing overlays (ON by default; use --no-* to disable) ---
    parser.add_argument("--watermark", default="© 2026 Clover",
                        help="Copyright/handle text burned in a corner. Pass --watermark '' to disable.")
    parser.add_argument("--ai-label", dest="ai_label", action="store_true", default=True,
                        help="Burn a small 'AI-assisted' corner label (default: on)")
    parser.add_argument("--no-ai-label", dest="ai_label", action="store_false",
                        help="Disable the AI-assisted corner label")
    parser.add_argument("--ai-label-text", default=None, help="Text for the AI label (default: auto by language)")
    parser.add_argument("--end-card", dest="end_card", action="store_true", default=True,
                        help="Append an AI-disclosure end card (default: on)")
    parser.add_argument("--no-end-card", dest="end_card", action="store_false",
                        help="Disable the AI-disclosure end card")
    parser.add_argument("--end-card-text", default=None, help="End card main line (default: auto by language)")
    parser.add_argument("--lang", choices=["zh", "en", "auto"], default="auto",
                        help="On-screen text language for AI label / end card. "
                             "'auto' (default) detects from the narration/subtitle text.")
    parser.add_argument("--name-tags", dest="name_tags", action="store_true", default=True,
                        help="Show a character name lower-third on first appearance (default: on)")
    parser.add_argument("--no-name-tags", dest="name_tags", action="store_false",
                        help="Disable character name lower-thirds")
    parser.add_argument("--subtitles", dest="subtitles", action="store_true", default=None,
                        help="Burn narration/dialogue subtitles at the bottom (default: on)")
    parser.add_argument("--no-subtitles", dest="subtitles", action="store_false",
                        help="Disable burned-in subtitles")
    parser.add_argument("--sub-font", default="", help="Path to a CJK font (.ttc/.ttf) for overlays")
    parser.add_argument("--sub-fontsize", type=int, default=None, help="Subtitle font size")
    parser.add_argument("--sub-maxchars", type=int, default=36, help="Max CJK chars per subtitle line before wrapping")
    parser.add_argument("--label-fontsize", type=int, default=None, help="AI-label font size")
    parser.add_argument("--wm-fontsize", type=int, default=None, help="Watermark font size")
    parser.add_argument("--name-fontsize", type=int, default=None, help="Character name-tag font size")
    parser.add_argument("--endcard-fontsize", type=int, default=None, help="End card main text size")
    parser.add_argument("--endcard-seconds", type=float, default=3, help="End card duration in seconds")
    # --- raw (unstructured) input conversion via Stage 0 ---
    parser.add_argument("--title-card", dest="title_card", action="store_true", default=True,
                        help="Prepend a ~3s silent title card (FLUX image + title text + AI label + watermark) (default: on)")
    parser.add_argument("--no-title-card", dest="title_card", action="store_false",
                        help="Disable the title card")
    parser.add_argument("--title-text", default="", help="Override title text (else pulled from screenplay/title.json or --book)")
    parser.add_argument("--title-seconds", type=float, default=3, help="Title card duration")
    parser.add_argument("--title-fontsize", type=int, default=None, help="Title text size")
    parser.add_argument("--raw", action="store_true", help="Input is raw unstructured prose; auto-convert to a screenplay with make_screenplay.py before rendering")
    parser.add_argument("--book", default="(untitled)", help="Title passed to Stage 0 when using --raw")
    parser.add_argument("--scenes", type=int, default=15, help="Approx scene count for Stage 0 when using --raw")
    parser.add_argument("--rerun-only", default="",
                        help="Re-render just these scenes (ids and/or ranges, e.g. '1-3,6-7,12,27'), then rebuild "
                             "the WHOLE film from every existing render. Use after editing a "
                             "few scenes in the screenplay: Stage 3 touches only what changed, "
                             "Stage 4 still composites all scenes plus title/end cards. "
                             "(--only-scenes, by contrast, outputs just the chosen scenes.)")
    parser.add_argument("--only-scenes", default="",
                        help="TESTING: render only these scene IDs, ids and/or ranges (e.g. '9,10' or '1-3,6-7,12,27'). "
                             "Filters after Stage 1. The full scene list is backed up and auto-restored on the next non-filtered run.")
    parser.add_argument("--vertical", action="store_true",
                        help="Render 9:16 vertical (YouTube Short) at 768x1344 instead of the default landscape 4:3 1024x768.")
    parser.add_argument("--aspect", default="",
                        help="Explicit generation size WxH, e.g. 768x1344 or 1024x768 (overrides --vertical).")
    # --- Render style (video.one): mutually exclusive; default (no flag) = move+muse.
    #     text/audio follow video.cons standards; move/nocap follow video.move.
    #     The default is the full motion pipeline because that is what ships;
    #     --text stays available as the fast preview path.
    style_grp = parser.add_mutually_exclusive_group()
    style_grp.add_argument("--text", dest="render_style", action="store_const", const="text",
                        help="cons standard: stills only, NO audio (Stage 2 skipped), "
                             "scenes timed by on-screen text. Subtitles on. Fast preview.")
    style_grp.add_argument("--audio", dest="render_style", action="store_const", const="audio",
                        help="cons standard: stills + narration audio + MuseTalk dialogue "
                             "lip-sync. Subtitles on.")
    style_grp.add_argument("--move", dest="render_style", action="store_const", const="move",
                        help="move standard: Wan2.2 i2v motion for every scene + audio + subtitles.")
    parser.add_argument("--muse", dest="muse", action="store_true", default=True,
                        help="With --move/--nocap: dialogue scenes use MuseTalk lip-sync "
                             "(mouth synced, static frame); narration keeps Wan motion. "
                             "Runs on the 8189 backend. ON by default.")
    parser.add_argument("--no-muse", dest="muse", action="store_false",
                        help="Disable MuseTalk lip-sync; dialogue scenes keep Wan motion "
                             "with unsynced mouths.")
    style_grp.add_argument("--nocap", dest="render_style", action="store_const", const="nocap",
                        help="move standard: like --move but no subtitles.")
    parser.set_defaults(render_style="move")
    parser.add_argument("--motion-width", type=int, default=None, help="Wan motion width (default 480, landscape).")
    parser.add_argument("--motion-height", type=int, default=None, help="Wan motion height (default 272, landscape).")
    parser.add_argument("--motion-seconds", type=float, default=None, help="Wan duration cap seconds (default 4).")
    parser.add_argument("--bgm", default="",
                        help="Background music. Either one track for the whole film "
                             "('music.mp3'), or per-section tracks keyed by scene range "
                             "('1-55:eerie.mp3,56-95:warm.mp3,96-138:battle.mp3') so the "
                             "score follows the story. Scenes no range covers stay silent. "
                             "Empty = no music.")
    parser.add_argument("--bgm-crossfade", type=float, default=2.0,
                        help="Seconds each music section fades in/out at its edges (default 2).")
    parser.add_argument("--bgm-volume", type=float, default=0.05,
                        help="Music level under SILENT scenes and title/end cards (default 0.05).")
    parser.add_argument("--bgm-volume-narration", type=float, default=0.01,
                        help="Music level under narration scenes (default 0.01). Music that sits "
                             "well under a wordless shot fights the voice once someone speaks.")
    parser.add_argument("--bgm-volume-dialogue", type=float, default=0.01,
                        help="Music level under dialogue scenes (default 0.01).")
    parser.add_argument("--bgm-fade", type=float, default=0.3,
                        help="Seconds to ramp between levels at scene boundaries (default 0.3; 0 = hard cut).")
    parser.add_argument("--bgm-duck", action="store_true",
                        help="Use sidechain ducking instead of per-scene-kind levels.")
    parser.add_argument("--min-scene-seconds", type=float, default=3.5,
                        help="Hold every voiced scene at least this long, freezing the last frame "
                        "after the line ends so a short line doesn't flash past (default 3.5). "
                        "Use 0 to cut the moment the audio stops.")
    parser.add_argument("--restart-every", type=int, default=None,
                        help="Kill+relaunch ComfyUI every N rendered scenes (default: 1 for move/nocap, 0 otherwise).")
    parser.add_argument("--debug", action="store_true",
                        help="Burn scene numbers (top-left) into the video for debugging.")
    args = parser.parse_args()

    # --- Resolve output prefix: -o wins > positional prefix > derive from input.
    # Deriving strips known screenplay/text extensions from the input path so
    # e.g. proj/x/story.screenplay.txt -> proj/x/story.
    if args.output_prefix:
        args.prefix = args.output_prefix
    elif args.prefix is None:
        base = args.script
        for suf in (".screenplay.txt", ".summary.txt", ".md", ".txt"):
            if base.endswith(suf):
                base = base[:-len(suf)]
                break
        args.prefix = base

    # --- Variant builds (--postfix): reuse an existing render's pictures/audio.
    # The base render lives at <prefix>*; the variant goes to <prefix>.<postfix>*.
    # For every base file we're allowed to reuse we drop a symlink under the
    # variant name, so the sub-scripts (which already skip work when their output
    # file exists) find it and skip regenerating. Nothing downstream knows about
    # --postfix: it just sees an ordinary prefix whose files happen to be there.
    # What may be reused is governed purely by the existing --fresh* flags.
    if args.postfix:
        base_prefix = args.prefix
        args.prefix = f"{base_prefix}.{args.postfix}"
        reuse_pics  = not args.fresh                                     # --fresh redoes everything
        reuse_audio = not (args.fresh or args.fresh_audio or args.fresh_voices)
        n_pics = n_aud = 0

        def _link(src, dst):
            """Symlink src -> dst if src exists and dst isn't there yet."""
            if not os.path.exists(src) or os.path.lexists(dst):
                return False
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            rel = os.path.relpath(os.path.abspath(src), os.path.dirname(os.path.abspath(dst)))
            os.symlink(rel, dst)
            return True

        if reuse_pics:
            src_dir = f"{base_prefix}_images"
            dst_dir = f"{args.prefix}_images"
            sb, db = os.path.basename(base_prefix), os.path.basename(args.prefix)
            if os.path.isdir(src_dir):
                for name in sorted(os.listdir(src_dir)):
                    if name.startswith(f"{sb}_scene_") and name.endswith("_output.mp4"):
                        newname = db + name[len(sb):]
                        if _link(os.path.join(src_dir, name), os.path.join(dst_dir, newname)):
                            n_pics += 1
            # Title background is a picture too — reuse it.
            _link(os.path.join(src_dir, "title_bg.png"), os.path.join(dst_dir, "title_bg.png"))

        if reuse_audio:
            src_dir = f"{base_prefix}_audio"
            dst_dir = f"{args.prefix}_audio"
            sb, db = os.path.basename(base_prefix), os.path.basename(args.prefix)
            if os.path.isdir(src_dir):
                for name in sorted(os.listdir(src_dir)):
                    # scenes2audio only skips a scene when BOTH mp3 and meta exist.
                    if name.startswith(f"{sb}_scene_") and (name.endswith("_audio.mp3")
                                                            or name.endswith("_meta.json")):
                        newname = db + name[len(sb):]
                        if _link(os.path.join(src_dir, name), os.path.join(dst_dir, newname)):
                            n_aud += 1

        # Scene JSON / title JSON are cheap to rebuild but harmless to reuse; the
        # variant may use a different screenplay, so always let them regenerate.
        print(f"🔗 Variant '{args.postfix}': output -> {args.prefix}*")
        print(f"   reusing {n_pics} rendered picture(s)"
              f"{'' if reuse_pics else ' (disabled by --fresh)'}, "
              f"{n_aud} audio file(s)"
              f"{'' if reuse_audio else ' (disabled by --fresh-audio/--fresh-voices/--fresh)'}")

    # --- Resolve generation aspect ratio (passed to scenes2images_comfy.py as
    # CLI args, not env vars). Default (neither flag): let scenes2images_comfy.py
    # use its built-in 1024x768 (4:3 landscape). --vertical -> 768x1344 (9:16 Short).
    # --aspect WxH wins over both.
    images_size_args = []
    if args.aspect:
        try:
            w, h = args.aspect.lower().split("x")
            images_size_args = ["--width", str(int(w)), "--height", str(int(h))]
        except Exception:
            print(f"❌ --aspect must be WxH (e.g. 768x1344), got: {args.aspect!r}")
            sys.exit(1)
    elif args.vertical:
        images_size_args = ["--vertical"]

    # --- Stage 0 (optional): raw prose -> screenplay -------------------------
    if args.raw:
        base = args.script
        for suf in (".screenplay.txt", ".summary.txt", ".md", ".txt"):
            if base.endswith(suf):
                base = base[:-len(suf)]
                break
        screenplay_path = base + ".screenplay.txt"
        print("\n" + "="*50)
        print("🚀 STARTING: Stage 0: Raw -> Screenplay conversion")
        print("="*50)
        rc = subprocess.call(
            [os.path.join(SCRIPT_DIR, "make_screenplay.py"), args.script, screenplay_path,
             "--book", args.book, "--scenes", str(args.scenes)]
        )
        if rc != 0 or not os.path.exists(screenplay_path):
            print("❌ Stage 0 failed; no screenplay produced.")
            sys.exit(1)
        print(f"✅ Stage 0 complete -> {screenplay_path}")
        print("   (Review this screenplay later if you want to refine the result.)")
        # Downstream stages now consume the generated screenplay.
        args.script = screenplay_path
        # --raw implies a fresh build of the new screenplay.
        args.fresh = True

    os.environ["VIDEO_PREFIX"] = args.prefix
    os.environ["VIDEO_STYLE"] = args.style
    os.environ["FRESH_VOICES"] = "1" if (args.fresh_voices or args.fresh) else "0"
    os.environ["FRESH_AUDIO"]  = "1" if (args.fresh_audio or args.fresh) else "0"
    os.environ["FRESH_ALL"] = "1" if args.fresh else "0"

    # --- On-screen text language (AI label / end card / disclosure) ---------
    # Detect from the screenplay's spoken text (Audio lines) unless --lang forces
    # it. English plays must not show Chinese overlays and vice versa.
    def _detect_lang_from_script(path):
        try:
            txt = open(path, encoding="utf-8").read()
        except Exception:
            return "en"
        audio_lines = re.findall(r'(?:Audio|Narration|Dialogue)\s*:\s*(.+)', txt, re.IGNORECASE)
        sample = "".join(audio_lines) if audio_lines else txt
        han = len(re.findall(r'[\u4e00-\u9fff]', sample))
        latin = len(re.findall(r'[A-Za-z]', sample))
        return "zh" if han >= latin else "en"

    lang = args.lang
    if lang == "auto":
        lang = _detect_lang_from_script(args.script)
    print(f"🈳 On-screen text language: {lang}" + (" (auto-detected)" if args.lang == "auto" else " (forced)"))

    _AI_LABEL_DEFAULTS  = {"zh": "AI 生成", "en": "AI-assisted"}
    _END_CARD_DEFAULTS  = {"zh": "本视频由 AI 辅助生成",
                           "en": "This video was created with AI assistance"}
    ai_label_text = args.ai_label_text if args.ai_label_text is not None else _AI_LABEL_DEFAULTS[lang]
    end_card_text = args.end_card_text if args.end_card_text is not None else _END_CARD_DEFAULTS[lang]

    # publishing overlays -> env for scenes2video.py
    os.environ["WATERMARK_TEXT"] = args.watermark
    os.environ["AI_LABEL"]       = "1" if args.ai_label else "0"
    os.environ["AI_LABEL_TEXT"]  = ai_label_text
    os.environ["END_CARD"]       = "1" if args.end_card else "0"
    os.environ["END_CARD_TEXT"]  = end_card_text
    os.environ["NAME_TAGS"]      = "1" if args.name_tags else "0"
    # Render style for Stage 4 (subtitles/audio/debug/fonts). NOTE: VIDEO_STYLE is
    # the legacy realistic|cartoon art-style env, so render style uses RENDER_STYLE.
    os.environ["RENDER_STYLE"]   = args.render_style
    os.environ["VIDEO_DEBUG"]    = "1" if args.debug else "0"
    # Final output size for sharp-subtitle upscaling — passed EXPLICITLY on the
    # Stage 4 command line (see --upscale below), not via a hidden env var.
    upscale_to = "1080x1920" if args.vertical else "1920x1080"
    # Subtitles: cons default is ON for text/audio; nocap turns them off in Stage 4.
    # Only force via env when the user passed --subtitles/--no-subtitles explicitly.
    if args.subtitles is not None:
        os.environ["SUBTITLES"]  = "1" if args.subtitles else "0"
    if args.sub_font:
        os.environ["SUB_FONT"] = args.sub_font
    if args.sub_fontsize is not None: os.environ["SUB_FONTSIZE"] = str(args.sub_fontsize)
    os.environ["SUB_MAXCHARS"]   = str(args.sub_maxchars)
    if args.label_fontsize is not None: os.environ["LABEL_FONTSIZE"] = str(args.label_fontsize)
    if args.wm_fontsize is not None: os.environ["WM_FONTSIZE"] = str(args.wm_fontsize)
    if args.name_fontsize is not None: os.environ["NAME_FONTSIZE"] = str(args.name_fontsize)
    if args.endcard_fontsize is not None: os.environ["ENDCARD_FONTSIZE"] = str(args.endcard_fontsize)
    os.environ["ENDCARD_SECONDS"]  = str(args.endcard_seconds)
    os.environ["TITLE_CARD"]     = "1" if args.title_card else "0"
    os.environ["TITLE_TEXT"]     = args.title_text or (args.book if getattr(args, "book", "") not in ("", "(untitled)") else "")
    os.environ["TITLE_SECONDS"]  = str(args.title_seconds)
    if args.title_fontsize is not None: os.environ["TITLE_FONTSIZE"] = str(args.title_fontsize)
    SCENES_JSON = f"{args.prefix}_scenes.json"

    print("🎬 ================================================== 🎬")
    print("🎬     F A C I A L   V I D E O   P I P E L I N E      🎬")
    print("🎬 ================================================== 🎬")
    _t_start = time.time()

    # text/audio need MuseTalk registered; move/nocap only FLUX+PuLID.
    global REQUIRED_NODES, COMFY_PYTHON, COMFY_DIR, COMFY_URL, COMFY_PORT
    if args.render_style in ("move", "nocap"):
        REQUIRED_NODES = REQUIRED_NODES_FULL if getattr(args, "muse", False) else REQUIRED_NODES_PORTRAIT
        COMFY_PYTHON, COMFY_DIR, COMFY_URL = MOVE_BACKEND
    else:
        REQUIRED_NODES = REQUIRED_NODES_FULL
        COMFY_PYTHON, COMFY_DIR, COMFY_URL = CONS_BACKEND
    COMFY_PORT = COMFY_URL.rsplit(":", 1)[-1]
    # Export the chosen backend for every downstream stage & helper
    # (comfy_utils, scenes2images_comfy read these; defaults = cons stack).
    os.environ["COMFY_PYTHON"] = COMFY_PYTHON
    os.environ["COMFY_DIR"]    = COMFY_DIR
    os.environ["COMFY_URL"]    = COMFY_URL
    os.environ["COMFY_INPUT"]  = os.path.join(COMFY_DIR, "input")
    os.environ["COMFY_OUTPUT"] = os.path.join(COMFY_DIR, "output")
    print(f"🖥️  Backend: {COMFY_URL}  ({'move stack (venv, fp8 Wan)' if args.render_style in ('move','nocap') else 'cons stack (system python, MuseTalk)'})")

    # Clean slate: ComfyUI DOWN so Stage 1 (Ollama) has full VRAM.
    kill_comfyui()

    # ---- Stage 1: script -> scenes (Ollama) ----
    if not args.skip_scenes or args.fresh:
        if not os.path.exists(args.script):
            print(f"❌ Script file not found: {args.script}")
            sys.exit(1)
        run_command(["script2scenes.py", args.script], "Stage 1: Script Parsing")
    else:
        print(f"\n⏭️  Skipping Stage 1: using existing {SCENES_JSON}")
        if not os.path.exists(SCENES_JSON):
            print(f"❌ {SCENES_JSON} missing! Cannot skip Stage 1.")
            sys.exit(1)

    if args.rerun_only and args.only_scenes:
        print("❌ --rerun-only and --only-scenes do opposite things with the final cut "
              "(rebuild everything vs. output just those scenes); pick one.")
        sys.exit(1)

    # --rerun-only reuses the same Stage-3 filter, then restores the full list
    # before compositing, so the film comes out whole.
    _rerun_ids = args.rerun_only.strip()
    if _rerun_ids:
        args.only_scenes = _rerun_ids

    # ---- Optional scene filter (TESTING): keep only --only-scenes ----------
    # A backup of the complete scene list lives at <prefix>_scenes.json.full.
    # When NOT filtering, we auto-restore from that backup first, so a prior
    # filtered test run can never leave a later full run rendering a subset.
    SCENES_BACKUP = SCENES_JSON + ".full"
    if not args.only_scenes:
        # Non-filtered run: if a leftover backup exists, restore the full list.
        if os.path.exists(SCENES_BACKUP):
            shutil.copy2(SCENES_BACKUP, SCENES_JSON)
            os.remove(SCENES_BACKUP)
            print(f"♻️  Restored full scene list from {os.path.basename(SCENES_BACKUP)} "
                  f"(previous --only-scenes test cleaned up).")
    else:
        if not os.path.exists(SCENES_JSON):
            print(f"❌ {SCENES_JSON} missing; cannot apply --only-scenes.")
            sys.exit(1)
        try:
            wanted = parse_scene_spec(args.only_scenes)
        except ValueError as e:
            print(f"❌ --only-scenes: {e}. Accepts ids and ranges, e.g. '1-3,6-7,12,27'.")
            sys.exit(1)
        if not wanted:
            print("❌ --only-scenes was empty after parsing.")
            sys.exit(1)
        with open(SCENES_JSON, encoding="utf-8") as f:
            all_scenes = json.load(f)
        # Back up the full list once (don't overwrite an existing backup).
        if not os.path.exists(SCENES_BACKUP):
            shutil.copy2(SCENES_JSON, SCENES_BACKUP)
        else:
            # A backup already exists (filtering again without a full run between);
            # filter from the FULL list, not the already-filtered file.
            with open(SCENES_BACKUP, encoding="utf-8") as f:
                all_scenes = json.load(f)
        subset = [s for s in all_scenes if s.get("SCENE_ID") in wanted]
        if not subset:
            avail = [s.get("SCENE_ID") for s in all_scenes]
            print(f"❌ No scenes matched --only-scenes {sorted(wanted)}. Available: {avail}")
            sys.exit(1)
        found = {s.get("SCENE_ID") for s in subset}
        missing = wanted - found
        if missing:
            print(f"⚠️  Requested scene(s) not found, skipping: {sorted(missing)}")
        # All stages now key on SCENE_ID (not list position), so the filtered
        # subset keeps its ORIGINAL ids — no renumber needed. Sort by id so the
        # final clip plays in story order.
        subset.sort(key=lambda s: s.get("SCENE_ID", 0))
        with open(SCENES_JSON, "w", encoding="utf-8") as f:
            json.dump(subset, f, ensure_ascii=False, indent=4)
        if _rerun_ids:
            # Every stage caches on "does the output file exist?" — none of them
            # compare against the screenplay. So asking to re-run a scene whose
            # files are still on disk would just print "cached, skipping" and
            # change nothing. Saying "re-run these scenes" means exactly that, so
            # clear their artefacts and let the stages rebuild them from the
            # edited screenplay. Audio goes too: it's seconds to regenerate, and
            # a stale voice line under a new picture is the kind of error you
            # only catch after publishing. Done here, after the ids are
            # validated against the scene list, so a typo deletes nothing.
            _pbase   = os.path.basename(args.prefix)
            _img_dir = f"{args.prefix}_images"
            _aud_dir = f"{args.prefix}_audio"
            _dropped = 0
            for _sid in sorted(found):
                for _p in (
                    os.path.join(_img_dir, f"{_pbase}_scene_{_sid}_output.mp4"),
                    os.path.join(_img_dir, f"{_pbase}_scene_{_sid}_src.mp4"),
                    os.path.join(_aud_dir, f"{_pbase}_scene_{_sid}_audio.mp3"),
                    os.path.join(_aud_dir, f"{_pbase}_scene_{_sid}_meta.json"),
                    os.path.join(_aud_dir, f"{_pbase}_scene_{_sid}_clip.mp4"),
                ):
                    if os.path.exists(_p):
                        try:
                            os.remove(_p)
                            _dropped += 1
                        except OSError as e:
                            print(f"⚠️  could not remove {_p}: {e}")
            print(f"🧽 Cleared {_dropped} cached file(s) for scene(s) {sorted(found)} "
                  f"so they render fresh from the edited screenplay.")

            # Stage 3 exits the process on failure, so guarantee the full list is
            # put back no matter how we leave: a filtered _scenes.json left on
            # disk would make a later full run silently composite a subset.
            def _restore_full_scenes(_b=SCENES_BACKUP, _j=SCENES_JSON):
                if os.path.exists(_b):
                    shutil.copy2(_b, _j)
                    os.remove(_b)
            atexit.register(_restore_full_scenes)
            print(f"🎯 Re-rendering scenes {sorted(found)}; the full film will then be "
                  f"rebuilt from all existing renders.")
        else:
            print(f"🎯 Scene filter active: rendering {sorted(found)} "
                  f"(full list preserved in {os.path.basename(SCENES_BACKUP)}).")

    # Style flags for the downstream stages. Stage 3 takes the full style;
    # Stage 4 only needs --text (its other behaviour comes from RENDER_STYLE env).
    style_args = [f"--{args.render_style}"]
    text_args  = ["--text"] if args.render_style == "text" else []
    text_args += ["--upscale", upscale_to]
    text_args += ["--min-scene-seconds", str(args.min_scene_seconds)]
    if args.bgm:
        # A ranged spec ("1-55:a.mp3,...") carries its own paths; only a bare
        # filename gets resolved here, since Stage 4 may run from another cwd.
        _bgm_arg = args.bgm
        if not re.search(r"\d+\s*-\s*\d+\s*:", _bgm_arg):
            _bgm_arg = os.path.abspath(os.path.expanduser(_bgm_arg))
        else:
            _bgm_arg = ",".join(
                (lambda mm: f"{mm.group(1)}:{os.path.abspath(os.path.expanduser(mm.group(2)))}"
                 if mm else seg)(re.match(r"^\s*(\d+\s*-\s*\d+)\s*:\s*(.+)$", seg))
                for seg in _bgm_arg.split(","))
        text_args += ["--bgm", _bgm_arg,
                      "--bgm-crossfade", str(args.bgm_crossfade),
                      "--bgm-volume", str(args.bgm_volume),
                      "--bgm-volume-narration", str(args.bgm_volume_narration),
                      "--bgm-volume-dialogue", str(args.bgm_volume_dialogue),
                      "--bgm-fade", str(args.bgm_fade)]
        if args.bgm_duck:
            text_args += ["--bgm-duck"]

    # ---- Stage 2: scenes -> audio (edge-tts, no GPU) ----
    # Text-only videos have no audio, so Stage 2 is skipped entirely (cons standard).
    if args.render_style == "text":
        print("\n⏭️  Text-only mode: skipping Stage 2 (no audio)")
    elif args.fresh or args.fresh_voices or args.fresh_audio or not (args.skip_scenes and args.skip_images):
        run_command(["scenes2audio.py", "--lang", lang], "Stage 2: Audio Generation")
    else:
        print("\n⏭️  Skipping Stage 2: audio generation")

    # ---- Stage 3: scenes -> per-scene videos (ComfyUI) ----
    if not args.skip_images:
        evict_ollama()           # free qwen VRAM (no sudo)
        ensure_comfy_running()   # start ComfyUI, wait for full node load
        s3_args = images_size_args + style_args
        if args.motion_width is not None:
            s3_args += ["--motion-width", str(args.motion_width)]
        if args.motion_height is not None:
            s3_args += ["--motion-height", str(args.motion_height)]
        if args.motion_seconds is not None:
            s3_args += ["--motion-seconds", str(args.motion_seconds)]
        if args.restart_every is not None:
            s3_args += ["--restart-every", str(args.restart_every)]
        if args.debug:
            s3_args += ["--debug"]
        if getattr(args, "muse", False):
            s3_args += ["--muse"]
        run_command(["scenes2images_comfy.py"] + s3_args, "Stage 3: ComfyUI Generation")
        kill_comfyui()           # free VRAM after Stage 3
    else:
        print("\n⏭️  Skipping Stage 3: ComfyUI generation")

    # ---- --rerun-only: put the full scene list back before compositing ----
    # Stage 3 rendered only the changed scenes; Stage 4 must still see every
    # scene, or the film would come out as just those few (which is what
    # --only-scenes is for). Restoring here, rather than leaving it to the next
    # run, is what makes this one command instead of two.
    if _rerun_ids and os.path.exists(SCENES_BACKUP):
        shutil.copy2(SCENES_BACKUP, SCENES_JSON)
        os.remove(SCENES_BACKUP)
        with open(SCENES_JSON, encoding="utf-8") as f:
            _n_all = len(json.load(f))
        print(f"\n♻️  Restored full scene list ({_n_all} scenes) — compositing the whole film.")

    # ---- Stage 4: compositing (ffmpeg, no GPU) ----
    run_command(["scenes2video.py"] + text_args, "Stage 4: Compositing")

    # ---- Automatically copy to Dropbox ----
    final_video = f"{args.prefix}.mp4"
    if os.path.exists(final_video):
        dropbox_dir = os.path.expanduser("~/Dropbox")
        if os.path.isdir(dropbox_dir):
            print(f"\n📦 Copying final video to Dropbox...")
            try:
                shutil.copy2(final_video, dropbox_dir)
                print(f"✅ Successfully copied to {dropbox_dir}/{os.path.basename(final_video)}")
            except Exception as e:
                print(f"⚠️ Failed to copy to Dropbox: {e}")
        else:
            print(f"\n⚠️ Dropbox directory not found at {dropbox_dir} — skipping copy.")
    else:
        print(f"\n⚠️ Expected video file not found at {final_video} — skipping copy.")

    _elapsed = time.time() - _t_start
    _m, _sec = divmod(int(_elapsed), 60)
    print(f"\n🏁 PIPELINE COMPLETED in {_m}m {_sec}s ({_elapsed:.1f}s total)")
    
    _elapsed = time.time() - _t_start
    _m, _sec = divmod(int(_elapsed), 60)
    print(f"\n🏁 PIPELINE COMPLETED in {_m}m {_sec}s ({_elapsed:.1f}s total)")

if __name__ == "__main__":
    main()
