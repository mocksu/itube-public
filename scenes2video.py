#!/usr/bin/env python3
"""
Stage 4 (Compositing Pipeline): Merges scene video clips into final MP4.
Prefers animated .mp4 per scene; falls back to static .png + audio if needed.
Uses bulletproof textfile pointers for drawtext to fully neutralize CJK/English apostrophe escaping bugs.

Publishing overlays (all optional, toggled via env vars set by make_video.py):
  WATERMARK_TEXT     - burn a small copyright/handle in a corner (e.g. "© 2026 Sanfeng")
  AI_LABEL           - "1" to burn a small "AI-assisted" corner label
  AI_LABEL_TEXT      - text for that label (default "AI-assisted")
  END_CARD           - "1" to append an end card (AI disclosure + credit)
  END_CARD_TEXT      - main line on the end card
  NAME_TAGS          - "1" to show a character's name lower-third on first appearance
  SUBTITLES          - "1" to burn per-scene subtitles (narration + dialogue) at the bottom
  SUB_FONT           - font file path for CJK subtitles
"""
import json
import os
import sys
import re
import glob
import time
import subprocess

PREFIX      = os.environ.get("VIDEO_PREFIX", "output")
PREFIX_BASE = os.path.basename(PREFIX)          # filename stem, flatten-safe
SCENES_JSON = f"{PREFIX}_scenes.json"
IMG_DIR     = f"{PREFIX}_images"
AUDIO_DIR   = f"{PREFIX}_audio"
FINAL_OUT   = f"{PREFIX}.mp4"

# Per-scene filenames keyed on SCENE_ID, prefixed with the run basename.
# MUST match scenes2audio.py and scenes2images_comfy.py exactly.
def audio_name(sid):
    return f"{PREFIX_BASE}_scene_{sid}_audio.mp3"

def output_name(sid):
    return f"{PREFIX_BASE}_scene_{sid}_output.mp4"

def clip_name(sid):
    return f"{PREFIX_BASE}_scene_{sid}_clip.mp4"

# ---- overlay config from env ----
WATERMARK_TEXT = os.environ.get("WATERMARK_TEXT", "").strip()
AI_LABEL       = os.environ.get("AI_LABEL", "0") == "1"
AI_LABEL_TEXT  = os.environ.get("AI_LABEL_TEXT", "AI-assisted").strip()
END_CARD       = os.environ.get("END_CARD", "0") == "1"
END_CARD_TEXT  = os.environ.get("END_CARD_TEXT", "This video was created with AI assistance").strip()
NAME_TAGS      = os.environ.get("NAME_TAGS", "0") == "1"
# Render style (from make_video via RENDER_STYLE env; NOT the legacy VIDEO_STYLE
# realistic|cartoon art-style var):
#   text/audio -> cons standard (subtitles ON, numeric fonts below)
#   move       -> subtitles ON, height-proportional fonts (narrow 320x480 Wan clips)
#   nocap      -> subtitles OFF, height-proportional fonts
RENDER_STYLE = os.environ.get("RENDER_STYLE", "mouth").strip().lower()
if RENDER_STYLE not in ("text", "mouth", "move", "nocap"):
    RENDER_STYLE = "mouth"
_MOTION_STYLE = RENDER_STYLE in ("move", "nocap")
# Explicit SUBTITLES env (user passed --subtitles/--no-subtitles) wins; otherwise
# style decides: everything ON except nocap. Matches cons's old default=ON.
if "SUBTITLES" in os.environ:
    SUBTITLES = os.environ.get("SUBTITLES", "0") == "1"
else:
    SUBTITLES = RENDER_STYLE != "nocap"
# Debug overlay: burn scene number top-left (make_video --debug).
DEBUG_OVERLAY  = os.environ.get("VIDEO_DEBUG", "0") == "1"
# Text-only mode: no audio, no lip-sync. Each scene is a silent still timed by
# the length of its on-screen text. Set from the --text CLI flag in __main__.
TEXT_ONLY      = False
TEXT_CPS       = 5.0     # characters shown per second (reading speed)
TEXT_MIN_SEC   = 3.0
TEXT_MAX_SEC   = 12.0

def text_duration(scene):
    """Reading time for a scene's on-screen text, clamped to [MIN, MAX]."""
    t = (scene.get("TEXT") or scene.get("text") or
         scene.get("AUDIO") or scene.get("audio") or "").strip()
    secs = len(t) / TEXT_CPS if t else TEXT_MIN_SEC
    return max(TEXT_MIN_SEC, min(TEXT_MAX_SEC, secs))

# Per-scene SILENT shots: no narration/dialogue, no audio track. A wordless
# "breathing" beat (establishing pan, silent reaction, or a caption card like
# "嵩山少林·1678年5月"). Length priority: an explicit "Duration: N" line in the
# screenplay wins; otherwise fall back to a default, a touch longer if the shot
# carries a caption so viewers have time to read it.
SILENT_MIN_SEC     = 4.0
SILENT_CAPTION_SEC = 5.0
SILENT_MAX_SEC     = 15.0   # sanity clamp on an explicit Duration

def is_silent_scene(scene):
    return (str(scene.get("TYPE","")).strip().lower() == "silent"
            or scene.get("SILENT") is True)

def scene_kind(scene):
    """Classify a scene for BGM level: silent | dialogue | narration.

    Music can sit at a comfortable level under a wordless shot, but the same
    level fights the voice once someone is speaking, so each kind gets its own
    volume (see --bgm-volume-narration / --bgm-volume-dialogue).
    """
    if is_silent_scene(scene):
        return "silent"
    if "dialogue" in str(scene.get("TYPE", "")).strip().lower():
        return "dialogue"
    return "narration"

def silent_duration(scene):
    # Explicit Duration from the screenplay takes precedence.
    d = scene.get("DURATION", scene.get("duration"))
    if d is not None:
        try:
            d = float(d)
            if d > 0:
                return min(d, SILENT_MAX_SEC)
        except (TypeError, ValueError):
            pass
    cap = (scene.get("CAPTION") or scene.get("caption") or "").strip()
    return SILENT_CAPTION_SEC if cap else SILENT_MIN_SEC

# Font for CJK text. Configurable; falls back through common Ubuntu locations.
_FONT_CANDIDATES = [
    os.environ.get("SUB_FONT", ""),
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
]
def _find_font():
    for f in _FONT_CANDIDATES:
        if f and os.path.exists(f):
            return f
    return None
FONT = _find_font()

# Overlay sizing. cons standard (text/audio): fixed numbers tuned for the
# 768-wide stills. move/nocap: ffmpeg height-proportional "h/NN" expressions so
# text auto-scales on the small 320x480 Wan clips. Env overrides always win and
# may be either a number or an "h/NN" string (both are valid drawtext exprs).
def _fs(env, cons_default, move_default):
    v = os.environ.get(env, "").strip()
    if v:
        return v
    return move_default if _MOTION_STYLE else cons_default
SUB_FONTSIZE   = _fs("SUB_FONTSIZE",   "12", "h/28")
SUB_MAXCHARS   = int(os.environ.get("SUB_MAXCHARS", "22" if _MOTION_STYLE else "36"))
LABEL_FONTSIZE = _fs("LABEL_FONTSIZE", "8",  "h/42")
WM_FONTSIZE    = _fs("WM_FONTSIZE",    "8",  "h/42")
NAME_FONTSIZE  = _fs("NAME_FONTSIZE",  "16", "h/26")
ENDCARD_FONTSIZE = _fs("ENDCARD_FONTSIZE", "20", "h/26")
ENDCARD_SUBSIZE  = _fs("ENDCARD_SUBSIZE",  "14", "h/40")
ENDCARD_SECONDS  = float(os.environ.get("ENDCARD_SECONDS", "3"))
TITLE_CARD       = os.environ.get("TITLE_CARD", "0") == "1"
TITLE_SECONDS    = float(os.environ.get("TITLE_SECONDS", "3"))
TITLE_FONTSIZE   = _fs("TITLE_FONTSIZE", "40", "h/16")
TITLE_TEXT_ENV   = os.environ.get("TITLE_TEXT", "").strip()
UPSCALE_TO       = ""   # set from --upscale CLI arg in __main__ (WxH, e.g. 1920x1080)
SHARPEN_AMOUNT   = 0.8  # set from --sharpen; unsharp luma amount applied AFTER upscale.
                        # Low-res Wan clips (480x272) go soft when scaled to 1080p;
                        # a gentle unsharp restores perceived crispness on edges.
                        # 0 disables. ~0.5 subtle, ~0.8 default, ~1.2 strong (may ring).
MIN_SCENE_SECONDS = 3.5  # set from --min-scene-seconds; hold a shot at least this long
MUSIC_FILE       = ""    # set from --bgm; background music track mixed under the film
MUSIC_VOLUME     = 0.05  # set from --bgm-volume; level under SILENT scenes
MUSIC_VOL_NARR   = 0.01  # set from --bgm-volume-narration
MUSIC_VOL_DLG    = 0.01  # set from --bgm-volume-dialogue
MUSIC_FADE       = 0.3   # set from --bgm-fade; ramp between per-kind levels (0 = hard cut)
MUSIC_CROSSFADE  = 2.0   # set from --bgm-crossfade; fade at segment edges
MUSIC_DUCK       = False # set from --bgm-duck; sidechain ducking INSTEAD of per-kind levels

def _dur(path):
    """Safely extracts precision timestamps from audio/video binaries via ffprobe."""
    try:
        r = subprocess.run(["ffprobe","-v","error","-show_entries","format=duration",
                            "-of","default=noprint_wrappers=1:nokey=1", path],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        return float(r.stdout.strip())
    except Exception:
        return 0.0

def _wrap_text(text, max_chars):
    """Wrap a string (CJK or English) into lines of at most max_chars.
    Tolerates space bounds gracefully for western text formats."""
    text = text.strip()
    if not text:
        return ""
    
    # Check if text is predominantly western (contains spaces to split words smoothly)
    if " " in text and len(text) > max_chars:
        words = text.split(" ")
        lines, current_line = [], []
        current_len = 0
        for w in words:
            if current_len + len(w) + 1 > max_chars:
                lines.append(" ".join(current_line))
                current_line = [w]
                current_len = len(w)
            else:
                current_line.append(w)
                current_len += len(w) + 1
        if current_line:
            lines.append(" ".join(current_line))
        return "\n".join(lines)
        
    # CJK fallback parsing layer
    breakers = "，。！？、；：,.!?;: "
    lines, cur = [], ""
    for ch in text:
        cur += ch
        if len(cur) >= max_chars and ch in breakers:
            lines.append(cur); cur = ""
        elif len(cur) >= max_chars + 4:  # hard cap if no breaker found
            lines.append(cur); cur = ""
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def _write_temp_textfile(sid, name_type, content_string):
    """Writes raw content text to an absolute cache file to decouple it entirely from CLI parsers."""
    target_dir = os.path.abspath(AUDIO_DIR)
    os.makedirs(target_dir, exist_ok=True)
    file_path = os.path.join(target_dir, f"textcache_{sid}_{name_type}.txt")
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content_string)
    return file_path


def _esc_path_for_drawtext(p):
    """Safely normalizes windows/linux paths for fontfile/textfile drawtext filters."""
    return p.replace("\\", "/").replace(":", "\\:")


def build_vf(sid, scene, a_dur, pad):
    """Build the -vf filter chain for a single scene clip using secure textfile streams."""
    parts = []
    if pad > 0:
        parts.append(f"tpad=stop_mode=clone:stop_duration={pad:.3f}")

    # Upscale the (possibly small) Wan frame to the FINAL output size FIRST, so all
    # drawtext below is rendered on the full-resolution frame and stays razor-sharp.
    # (Previously the whole video was upscaled AFTER text was burned, which blew the
    # subtitles up from the tiny Wan size and made them mushy.)
    _up = UPSCALE_TO
    if _up:
        try:
            uw, uh = (int(x) for x in _up.split("x"))
            # Fill the final frame (scale up to cover, then crop the overflow) so
            # BOTH widescreen Wan clips (480x272) AND square MuseTalk clips
            # (512x512) fill the canvas with no black bars. Square dialogue clips
            # are face close-ups, so cropping top/bottom just tightens on the face.
            parts.append(
                f"scale={uw}:{uh}:force_original_aspect_ratio=increase:flags=lanczos,"
                f"crop={uw}:{uh}")
            # Gentle unsharp AFTER the upscale so soft low-res Wan/MuseTalk clips
            # regain edge crispness at 1080p. Applied to luma only (chroma left
            # alone to avoid color fringing). Skipped when SHARPEN_AMOUNT<=0.
            if SHARPEN_AMOUNT and SHARPEN_AMOUNT > 0:
                parts.append(f"unsharp=5:5:{SHARPEN_AMOUNT:.3f}:5:5:0.0")
        except Exception:
            pass

    # Per-scene subtitle via robust textfile parsing
    if SUBTITLES and FONT:
        text = (scene.get("TEXT") or scene.get("text") or "").strip()
        if text:
            wrapped = _wrap_text(text, SUB_MAXCHARS)
            txt_path = _write_temp_textfile(sid, "sub", wrapped)
            escaped_txt_path = _esc_path_for_drawtext(txt_path)
            parts.append(
                f"drawtext=fontfile='{FONT}':textfile='{escaped_txt_path}':"
                f"fontcolor=white:fontsize={SUB_FONTSIZE}:box=1:boxcolor=black@0.5:boxborderw=8:"
                f"x=(w-text_w)/2:y=h-text_h-36:line_spacing=6"
            )

    # Silent-scene caption card (e.g. "嵩山少林·1678年5月"): larger, centered,
    # distinct from the bottom narration subtitle.
    if FONT:
        cap = (scene.get("CAPTION") or scene.get("caption") or "").strip()
        if cap:
            wrapped = _wrap_text(cap, SUB_MAXCHARS)
            cap_path = _write_temp_textfile(sid, "caption", wrapped)
            escaped_cap_path = _esc_path_for_drawtext(cap_path)
            # SUB_FONTSIZE may be a number ("12") or an ffmpeg expression ("h/28");
            # scale by 1.4 as an ffmpeg expression so both forms work.
            cap_fontsize = f"({SUB_FONTSIZE})*1.4"
            parts.append(
                f"drawtext=fontfile='{FONT}':textfile='{escaped_cap_path}':"
                f"fontcolor=white:fontsize={cap_fontsize}:box=1:boxcolor=black@0.45:boxborderw=14:"
                f"x=(w-text_w)/2:y=(h-text_h)/2:line_spacing=10"
            )

    # Character name lower-third on first appearance
    if NAME_TAGS and FONT and scene.get("_first_name"):
        nm = scene["_first_name"]
        txt_path = _write_temp_textfile(sid, "name", nm)
        escaped_txt_path = _esc_path_for_drawtext(txt_path)
        parts.append(
            f"drawtext=fontfile='{FONT}':textfile='{escaped_txt_path}':"
            f"fontcolor=white:fontsize={NAME_FONTSIZE}:box=1:boxcolor=black@0.55:boxborderw=10:"
            f"x=50:y=h-text_h-110:enable='lt(t,2.5)'"
        )

    # Watermark (copyright/handle) — bottom-right, persistent
    if WATERMARK_TEXT and FONT:
        txt_path = _write_temp_textfile(sid, "wm", WATERMARK_TEXT)
        escaped_txt_path = _esc_path_for_drawtext(txt_path)
        parts.append(
            f"drawtext=fontfile='{FONT}':textfile='{escaped_txt_path}':"
            f"fontcolor=white@0.75:fontsize={WM_FONTSIZE}:x=w-text_w-16:y=h-text_h-16:shadowcolor=black@0.6:shadowx=1:shadowy=1"
        )

    # AI-assisted disclosure is shown ONLY on the title card and end card
    # (see make_title_card / make_end_card), not burned onto every scene —
    # a persistent per-frame label distracts from the picture. Copyright
    # watermark above stays per-scene.

    # Debug: scene number top-left, persistent (make_video --debug)
    if DEBUG_OVERLAY and FONT:
        txt_path = _write_temp_textfile(sid, "dbg", f"S{sid}")
        escaped_txt_path = _esc_path_for_drawtext(txt_path)
        parts.append(
            f"drawtext=fontfile='{FONT}':textfile='{escaped_txt_path}':"
            f"fontcolor=yellow:fontsize=h/26:box=1:boxcolor=black@0.6:boxborderw=6:"
            f"x=16:y=16:shadowcolor=black@0.7:shadowx=1:shadowy=1"
        )

    return ",".join(parts) if parts else None


def get_scene_clip(sid, scene, audio_file):
    audio_path = os.path.join(AUDIO_DIR, audio_file)
    clip_path  = os.path.join(AUDIO_DIR, clip_name(sid))
    v_src      = os.path.join(IMG_DIR, output_name(sid))

    # No-audio clip: whole-film text-only mode OR a single SILENT scene. The clip
    # has no audio track and a fixed duration. Prefer the animated Wan clip if it
    # exists (so a silent scene can still be a moving establishing shot); else
    # fall back to the static PNG.
    silent = is_silent_scene(scene)
    if TEXT_ONLY or silent:
        dur = silent_duration(scene) if silent else text_duration(scene)
        use_clip = silent and os.path.exists(v_src)
        if use_clip:
            src, loop_args = v_src, []
        else:
            p_src = os.path.join(IMG_DIR, f"{PREFIX_BASE}_scene_{sid}_output.png")
            if not os.path.exists(p_src):
                all_pngs = sorted(glob.glob(os.path.join(IMG_DIR, "*.png")))
                p_src = all_pngs[0] if all_pngs else None
            if not p_src:
                raise FileNotFoundError(f"❌ No image found for Scene {sid}")
            src, loop_args = p_src, ["-loop", "1"]
        tag = "silent" if silent else "text-only"
        print(f"🔇 Scene {sid}: {tag} clip ({dur:.1f}s) ", end="", flush=True)
        # An animated Wan clip is only a few seconds long. If the scene asks for a
        # longer beat, "-t" alone would just truncate at the clip's own end, losing
        # the requested pause. Freeze the final frame to carry it to full length.
        clip_pad = 0.0
        if use_clip:
            src_dur = _dur(src)
            if src_dur and dur - src_dur > 0.05:
                clip_pad = dur - src_dur
        vf = build_vf(sid, scene, dur, clip_pad)
        # In a normal (voiced) film, the final concat expects every clip to carry
        # an audio stream. A per-scene SILENT clip therefore gets a generated
        # silent track so it concatenates in sync with the voiced clips. In fully
        # TEXT_ONLY mode nothing has audio, so we skip it there.
        add_silent_audio = silent and not TEXT_ONLY
        cmd = ["ffmpeg", "-y"] + loop_args + ["-i", src]
        if add_silent_audio:
            cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=mono:sample_rate=24000"]
        cmd += ["-t", f"{dur:.3f}"]
        if vf:
            cmd += ["-vf", vf]
        cmd += ["-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p", "-r", "25"]
        if add_silent_audio:
            cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "24000", "-ac", "1", "-shortest"]
        cmd += [clip_path]
        t0 = time.time()
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        print(f"  ({time.time()-t0:.1f}s)")
        return clip_path

    a_dur = _dur(audio_path)

    if os.path.exists(v_src):
        # Target length: the line itself, but never shorter than MIN_SCENE_SECONDS.
        # A short line (a two-second retort, a MuseTalk close-up) would otherwise
        # flash past the moment the audio stops, throwing away a shot that took
        # minutes to render. Holding the frame gives the beat room to land.
        # --min-scene-seconds 0 restores the old cut-on-audio-end behaviour.
        target = max(a_dur, MIN_SCENE_SECONDS) if MIN_SCENE_SECONDS > 0 else a_dur
        print(f"🎬 Scene {sid}: animated clip found ", end="", flush=True)
        v_dur = _dur(v_src)
        # Freeze the last frame to carry the picture out to the target length.
        pad = (target - v_dur) if (v_dur and target - v_dur > 0.15) else 0.0
        vf = build_vf(sid, scene, target, pad)
        cmd = ["ffmpeg", "-y", "-i", v_src, "-i", audio_path]
        if vf:
            cmd += ["-vf", vf]
        # Pad the audio with silence so the held frame keeps an audio stream the
        # concat can splice; "-t" then fixes the exact clip length.
        cmd += ["-af", f"apad", "-t", f"{target:.3f}"]
        cmd += ["-c:v","libx264","-pix_fmt","yuv420p","-r","25","-c:a","aac","-b:a","192k", clip_path]
    else:
        p_src = os.path.join(IMG_DIR, f"{PREFIX_BASE}_scene_{sid}_output.png")
        if not os.path.exists(p_src):
            all_pngs = sorted(glob.glob(os.path.join(IMG_DIR, "*.png")))
            p_src = all_pngs[0] if all_pngs else None
        if not p_src:
            raise FileNotFoundError(f"❌ No image or video found for Scene {sid}")
        target = max(a_dur, MIN_SCENE_SECONDS) if MIN_SCENE_SECONDS > 0 else a_dur
        print(f"🖼️  Scene {sid}: static image fallback ", end="", flush=True)
        vf = build_vf(sid, scene, target, 0.0)
        # The still is looped, so it needs no tpad — just hold it for `target`.
        cmd = ["ffmpeg", "-y", "-loop", "1", "-i", p_src, "-i", audio_path]
        if vf:
            cmd += ["-vf", vf]
        cmd += ["-af", "apad", "-t", f"{target:.3f}"]
        cmd += ["-c:v","libx264","-tune","stillimage","-pix_fmt","yuv420p","-c:a","aac","-b:a","192k", clip_path]

    t0 = time.time()
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    print(f"  ({time.time()-t0:.1f}s)")
    return clip_path


def make_title_card(ref_clip):
    if not (TITLE_CARD and FONT):
        return None
    title = TITLE_TEXT_ENV
    tj_path = f"{PREFIX}.title.json"
    if not title and os.path.exists(tj_path):
        try:
            title = json.load(open(tj_path, encoding="utf-8")).get("title", "").strip()
        except Exception:
            title = ""
    if not title:
        return None
    try:
        r = subprocess.run(["ffprobe","-v","error","-select_streams","v:0",
                            "-show_entries","stream=width,height","-of","csv=p=0:s=x", ref_clip],
                           stdout=subprocess.PIPE, text=True, check=True)
        w, h = (r.stdout.strip().split("x")+["720","1280"])[:2]
    except Exception:
        w, h = "720", "1280"

    title_bg = os.path.join(IMG_DIR, "title_bg.png")
    dur = TITLE_SECONDS
    out = os.path.join(AUDIO_DIR, "scene_000_title.mp4")

    parts = []
    t_path = _esc_path_for_drawtext(_write_temp_textfile("title", "card", title))
    parts.append(f"drawtext=fontfile='{FONT}':textfile='{t_path}':fontcolor=white:fontsize={TITLE_FONTSIZE}:"
                 f"x=(w-text_w)/2:y=(h-text_h)/2:box=1:boxcolor=black@0.45:boxborderw=18:line_spacing=10")
    if AI_LABEL:
        al_path = _esc_path_for_drawtext(_write_temp_textfile("title", "label", AI_LABEL_TEXT))
        parts.append(f"drawtext=fontfile='{FONT}':textfile='{al_path}':"
                     f"fontcolor=white@0.85:fontsize={LABEL_FONTSIZE}:box=1:boxcolor=black@0.4:boxborderw=6:x=w-text_w-16:y=h-text_h-16-{WM_FONTSIZE}-14:shadowcolor=black@0.6:shadowx=1:shadowy=1")
    if WATERMARK_TEXT:
        wm_path = _esc_path_for_drawtext(_write_temp_textfile("title", "wm", WATERMARK_TEXT))
        parts.append(f"drawtext=fontfile='{FONT}':textfile='{wm_path}':"
                     f"fontcolor=white@0.75:fontsize={WM_FONTSIZE}:x=w-text_w-16:y=h-text_h-16:shadowcolor=black@0.6:shadowx=1:shadowy=1")
    vf = ",".join(parts)

    if os.path.exists(title_bg):
        vf_bg = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},eq=brightness=-0.06,{vf}"
        cmd = ["ffmpeg","-y","-loop","1","-t",f"{dur}","-i",title_bg]
        if not TEXT_ONLY:
            cmd += ["-f","lavfi","-t",f"{dur}","-i","anullsrc=channel_layout=mono:sample_rate=24000"]
        cmd += ["-vf",vf_bg,"-c:v","libx264","-pix_fmt","yuv420p","-r","25"]
        if not TEXT_ONLY:
            cmd += ["-c:a","aac","-b:a","192k","-ar","24000","-ac","1"]
        cmd += ["-t",f"{dur}", out]
    else:
        cmd = ["ffmpeg","-y","-f","lavfi","-t",f"{dur}","-i",f"color=c=black:s={w}x{h}:r=25"]
        if not TEXT_ONLY:
            cmd += ["-f","lavfi","-t",f"{dur}","-i","anullsrc=channel_layout=mono:sample_rate=24000"]
        cmd += ["-vf",vf,"-c:v","libx264","-pix_fmt","yuv420p","-r","25"]
        if not TEXT_ONLY:
            cmd += ["-c:a","aac","-b:a","192k","-ar","24000","-ac","1"]
        cmd += ["-t",f"{dur}", out]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return out


def make_end_card(ref_clip):
    if not (END_CARD and FONT):
        return None
    try:
        r = subprocess.run(["ffprobe","-v","error","-select_streams","v:0",
                            "-show_entries","stream=width,height","-of","csv=p=0:s=x", ref_clip],
                           stdout=subprocess.PIPE, text=True, check=True)
        wh = r.stdout.strip()
        w, h = (wh.split("x")+["720","1280"])[:2]
    except Exception:
        w, h = "720", "1280"
    out = os.path.join(AUDIO_DIR, "scene_999_endcard.mp4")
    
    main_path = _esc_path_for_drawtext(_write_temp_textfile("end", "main", END_CARD_TEXT))
    vf = (f"drawtext=fontfile='{FONT}':textfile='{main_path}':fontcolor=white:fontsize={ENDCARD_FONTSIZE}:"
          f"x=(w-text_w)/2:y=(h-text_h)/2-30:line_spacing=8")
          
    if WATERMARK_TEXT:
        sub_path = _esc_path_for_drawtext(_write_temp_textfile("end", "sub", WATERMARK_TEXT))
        vf += (f",drawtext=fontfile='{FONT}':textfile='{sub_path}':fontcolor=white@0.8:fontsize={ENDCARD_SUBSIZE}:"
               f"x=(w-text_w)/2:y=(h-text_h)/2+40")
               
    dur = ENDCARD_SECONDS
    cmd = ["ffmpeg","-y",
           "-f","lavfi","-t",f"{dur}","-i",f"color=c=black:s={w}x{h}:r=25"]
    if not TEXT_ONLY:
        cmd += ["-f","lavfi","-t",f"{dur}","-i","anullsrc=channel_layout=mono:sample_rate=24000"]
    cmd += ["-vf",vf,"-c:v","libx264","-pix_fmt","yuv420p","-r","25"]
    if not TEXT_ONLY:
        cmd += ["-c:a","aac","-b:a","192k","-ar","24000","-ac","1"]
    cmd += ["-t",f"{dur}", out]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return out


def parse_bgm_spec(spec):
    """Parse --bgm into [(first_scene, last_scene, path), ...] or a single path.

    Accepts a bare file ("music.mp3" -> one bed for the whole film) or scene
    ranges ("1-55:eerie.mp3,56-95:warm.mp3"). Ranges are stated in scene numbers
    because that is how the screenplay is written. Overlaps and out-of-order
    ranges are refused rather than silently resolved: a confused music plan is
    worse than none.
    """
    spec = (spec or "").strip()
    if not spec:
        return None, []
    # A bare path (no "N-M:" prefix anywhere) is the whole-film case. But a spec
    # that looks like it MEANT to be ranges (has a colon, or a comma) must parse
    # cleanly — silently demoting a typo to "one bed for everything" would hide
    # the mistake until the film came out wrong.
    looks_ranged = re.search(r"\d+\s*-\s*\d+\s*:", spec)
    if not looks_ranged:
        if "," in spec or re.search(r":(?![\\/])", spec):
            print(f"❌ --bgm: cannot parse '{spec}' — expected either a single file "
                  f"('music.mp3') or scene ranges ('1-55:eerie.mp3,56-95:warm.mp3')")
            sys.exit(1)
        return spec, []

    segs = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        m = re.match(r"^(\d+)\s*-\s*(\d+)\s*:\s*(.+)$", chunk)
        if not m:
            print(f"❌ --bgm: cannot parse segment '{chunk}' "
                  f"(expected 'FIRST-LAST:/path/to.mp3')")
            sys.exit(1)
        a, b, path = int(m.group(1)), int(m.group(2)), m.group(3).strip()
        if a > b:
            print(f"❌ --bgm: segment '{chunk}' runs backwards ({a} > {b})")
            sys.exit(1)
        if not os.path.exists(path):
            print(f"❌ --bgm: music file not found: {path}")
            sys.exit(1)
        segs.append((a, b, path))

    segs.sort(key=lambda x: x[0])
    for i in range(1, len(segs)):
        if segs[i][0] <= segs[i-1][1]:
            print(f"❌ --bgm: segments overlap — scenes {segs[i-1][0]}-{segs[i-1][1]} "
                  f"and {segs[i][0]}-{segs[i][1]} both claim scene {segs[i][0]}")
            sys.exit(1)
    return None, segs


def build_bgm_track(clips, sids, segs, total, workdir):
    """Render the segmented music bed as one audio file spanning the whole film.

    Each segment's track is looped to fill its scenes and laid at that segment's
    start time; scenes no segment claims stay silent (music is not obliged to
    play under everything). Segments fade in/out at their edges so the bed
    arrives and leaves instead of clicking.
    """
    # Where does each scene start / end on the finished timeline?
    starts, t = {}, 0.0
    for c, sid in zip(clips, sids):
        d = _dur(c) or 0.0
        if sid is not None:
            starts[sid] = (t, t + d)
        t += d

    parts, labels = [], []
    inputs = []
    n_in = 0                 # how many -i inputs so far (input 0 is the silent base)
    for idx, (a, b, path) in enumerate(segs):
        covered = [starts[s] for s in starts if a <= s <= b]
        if not covered:
            print(f"   ⚠️  --bgm: no rendered scenes in range {a}-{b}; segment skipped")
            continue
        seg_start = min(c[0] for c in covered)
        seg_end   = max(c[1] for c in covered)
        seg_len   = seg_end - seg_start
        if seg_len <= 0.05:
            continue
        fade = min(MUSIC_CROSSFADE, seg_len / 2.0)
        n_in += 1
        i = n_in            # filter refs are [n:a]; input 0 is the silent base
        inputs += ["-stream_loop", "-1", "-i", path]
        # Trim the looped track to the segment, fade its edges, then park it at
        # the right offset with silence on either side.
        f = (f"[{i}:a]atrim=0:{seg_len:.3f},asetpts=PTS-STARTPTS"
             f",afade=t=in:d={fade:.3f}"
             f",afade=t=out:st={max(0.0, seg_len - fade):.3f}:d={fade:.3f}"
             f",adelay={int(seg_start*1000)}|{int(seg_start*1000)}[m{idx}]")
        parts.append(f)
        labels.append(f"[m{idx}]")

    if not labels:
        return None

    bed = os.path.join(workdir, "bgm_bed.m4a")
    if len(labels) == 1:
        chain = parts[0] + f";{labels[0]}apad,atrim=0:{total:.3f}[bed]"
    else:
        chain = ";".join(parts) + ";" + "".join(labels) + \
                f"amix=inputs={len(labels)}:duration=longest:dropout_transition=0:normalize=0[mixed]" + \
                f";[mixed]apad,atrim=0:{total:.3f}[bed]"
    cmd = ["ffmpeg", "-y", "-f", "lavfi", "-t", f"{total:.3f}",
           "-i", "anullsrc=r=44100:cl=stereo"] + inputs + \
          ["-filter_complex", chain, "-map", "[bed]",
           "-c:a", "aac", "-b:a", "192k", bed]
    rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    if rc != 0 or not os.path.exists(bed):
        print(f"   ⚠️  --bgm: could not build the segmented music bed (rc={rc})")
        return None
    return bed


def build_music_volume_expr(clips, kinds):
    """An ffmpeg volume expression that follows the cut, scene by scene.

    Music that sits well under a wordless shot is too loud the moment someone
    speaks, so each scene kind gets its own level. We know every clip's length,
    so we can lay the levels out on a timeline and hand ffmpeg one expression —
    the whole film is still mixed in a single pass, which keeps re-runs to a
    few seconds instead of re-encoding 138 clips.

    Levels ramp over MUSIC_FADE seconds at each boundary so the bed swells and
    recedes instead of clicking; set --bgm-fade 0 for hard steps.
    """
    lvl = {"silent": MUSIC_VOLUME, "narration": MUSIC_VOL_NARR,
           "dialogue": MUSIC_VOL_DLG, "card": MUSIC_VOLUME}
    spans = []          # (start, end, level)
    t = 0.0
    for c, k in zip(clips, kinds):
        d = _dur(c) or 0.0
        if d <= 0:
            continue
        spans.append((t, t + d, lvl.get(k, MUSIC_VOLUME)))
        t += d
    if not spans:
        return None

    # Collapse neighbours that share a level so the expression stays small.
    merged = [list(spans[0])]
    for st, en, v in spans[1:]:
        if abs(v - merged[-1][2]) < 1e-6:
            merged[-1][1] = en
        else:
            merged.append([st, en, v])

    # Build back-to-front: each clause overrides the ones after it.
    fade = max(0.0, MUSIC_FADE)
    expr = f"{merged[-1][2]:g}"
    for st, en, v in reversed(merged[:-1]):
        nxt = None
        for m in merged:
            if m[0] >= en - 1e-6:
                nxt = m[2]
                break
        if fade > 0 and nxt is not None and abs(nxt - v) > 1e-6:
            # Hold v, then ramp linearly to the next level across `fade`.
            ramp = (f"if(lt(t,{en - fade:.3f}),{v:g},"
                    f"{v:g}+({nxt - v:g})*(t-{en - fade:.3f})/{fade:g})")
            expr = f"if(lt(t,{en:.3f}),{ramp},{expr})"
        else:
            expr = f"if(lt(t,{en:.3f}),{v:g},{expr})"
    return expr


def main():
    if not os.path.exists(SCENES_JSON):
        print(f"❌ Missing: {SCENES_JSON}")
        sys.exit(1)

    with open(SCENES_JSON, "r", encoding="utf-8") as f:
        scenes = json.load(f)

    if not scenes:
        print("❌ 0 scenes to compose — check the screenplay format / Stage 1 output.")
        sys.exit(1)

    print("--- [Stage 4] Audio + video compositing ---")
    if (SUBTITLES or NAME_TAGS or WATERMARK_TEXT or AI_LABEL or END_CARD) and not FONT:
        print("⚠️  No CJK font found — text overlays disabled. Set SUB_FONT to a .ttc/.ttf path.")

    if NAME_TAGS:
        seen = set()
        for sc in scenes:
            chars = sc.get("CHARACTERS") or sc.get("characters") or []
            first = None
            for c in chars:
                if c and c not in seen:
                    seen.add(c); first = c; break
            sc["_first_name"] = first

    t_start = time.time()
    clips = []
    clip_kinds = []          # parallel to clips: "silent" | "narration" | "dialogue" | "card"
    clip_sids = []           # parallel to clips: scene id, or None for title/end cards
    skipped = []
    for scene in scenes:
        sid = scene.get("SCENE_ID", scene.get("scene_id"))
        try:
            clips.append(get_scene_clip(sid, scene, audio_name(sid)))
            clip_kinds.append(scene_kind(scene))
            clip_sids.append(sid)
        except FileNotFoundError:
            print(f"⚠️  Scene {sid}: no image/video — SKIPPING (re-run Stage 3 for this scene to include it)")
            skipped.append(sid)
    if skipped:
        print(f"⚠️  {len(skipped)} scene(s) skipped due to missing renders: {skipped}")
        print(f"   The video was assembled WITHOUT them. To fix: regenerate those scenes' images, then re-run.")

    if clips:
        title_clip = make_title_card(clips[0])
        if title_clip:
            clips.insert(0, title_clip)
            clip_kinds.insert(0, "card")
            clip_sids.insert(0, None)
            print("🎬 Title card added")

    end = make_end_card(clips[-1]) if clips else None
    if end:
        clips.append(end)
        clip_kinds.append("card")
        clip_sids.append(None)
        print("🎴 End card added")

    txt_path = os.path.join(AUDIO_DIR, "manifest.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        for c in clips:
            f.write(f"file '{os.path.abspath(c)}'\n")

    concat_cmd = ["ffmpeg","-y","-f","concat","-safe","0","-i",txt_path,
                  "-c:v","libx264","-pix_fmt","yuv420p","-r","25"]
    if not TEXT_ONLY:
        concat_cmd += ["-c:a","aac","-b:a","192k","-ar","24000","-ac","1"]
    concat_cmd += ["-movflags","+faststart",FINAL_OUT]
    subprocess.run(concat_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    # (Upscaling now happens per-scene inside build_vf, BEFORE text is burned, so
    # subtitles/name-tags stay sharp. No whole-video upscale needed here.)

    # --- Optional background music (--music): mix a BGM track UNDER the narration.
    # BGM is looped/trimmed to the video length and ducked to a low volume so the
    # voice stays clearly on top. Skipped for silent (text) videos unless forced.
    single, segs = parse_bgm_spec(MUSIC_FILE)
    _bed = None
    if segs:
        total = _dur(FINAL_OUT) or 0.0
        _bed = build_bgm_track(clips, clip_sids, segs, total, AUDIO_DIR)
        _label = ", ".join(f"{a}-{b}:{os.path.basename(p)}" for a, b, p in segs)
    elif single and os.path.exists(single):
        _bed = single
        _label = os.path.basename(single)

    if _bed:
        tmp_mus = FINAL_OUT + ".mus.mp4"
        total = _dur(FINAL_OUT) or 0.0
        # A prebuilt segmented bed already spans the film and is faded at its
        # own edges; a single track is looped and faded here instead.
        if segs:
            src_in = ["-i", _bed]
            pre = ""
        else:
            src_in = ["-stream_loop", "-1", "-i", _bed]
            fade_in, fade_out = 2.0, 3.0
            pre = f",afade=t=in:d={fade_in}"
            if total > (fade_in + fade_out + 1):
                pre += f",afade=t=out:st={total - fade_out:.2f}:d={fade_out}"

        vol_expr = None if (TEXT_ONLY or MUSIC_DUCK) else build_music_volume_expr(clips, clip_kinds)

        if TEXT_ONLY:
            mus_cmd = ["ffmpeg","-y","-i",FINAL_OUT] + src_in + [
                       "-filter_complex", f"[1:a]volume={MUSIC_VOLUME:g}{pre}[m]",
                       "-map","0:v","-map","[m]",
                       "-c:v","copy","-c:a","aac","-b:a","192k","-shortest",
                       "-movflags","+faststart",tmp_mus]
            _how = f"vol={MUSIC_VOLUME:g}"
        elif MUSIC_DUCK:
            mus_cmd = ["ffmpeg","-y","-i",FINAL_OUT] + src_in + [
                       "-filter_complex",
                       f"[0:a]asplit=2[voice][key];"
                       f"[1:a]volume={MUSIC_VOLUME:g}{pre}[bg];"
                       f"[bg][key]sidechaincompress=threshold=0.03:ratio=8:"
                       f"attack=20:release=400[ducked];"
                       f"[voice][ducked]amix=inputs=2:duration=first:"
                       f"dropout_transition=0[a]",
                       "-map","0:v","-map","[a]",
                       "-c:v","copy","-c:a","aac","-b:a","192k",
                       "-movflags","+faststart",tmp_mus]
            _how = f"vol={MUSIC_VOLUME:g}, ducked under narration"
        else:
            mus_cmd = ["ffmpeg","-y","-i",FINAL_OUT] + src_in + [
                       "-filter_complex",
                       f"[1:a]volume='{vol_expr}':eval=frame{pre}[bg];"
                       f"[0:a][bg]amix=inputs=2:duration=first:dropout_transition=0[a]",
                       "-map","0:v","-map","[a]",
                       "-c:v","copy","-c:a","aac","-b:a","192k",
                       "-movflags","+faststart",tmp_mus]
            _how = (f"silent={MUSIC_VOLUME:g} narration={MUSIC_VOL_NARR:g} "
                    f"dialogue={MUSIC_VOL_DLG:g} fade={MUSIC_FADE:g}s")

        rc = subprocess.run(mus_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        if rc == 0 and os.path.exists(tmp_mus):
            os.replace(tmp_mus, FINAL_OUT)
            print(f"   🎵 Mixed background music ({_label}: {_how})")
        else:
            print(f"   ⚠️  Music mix failed (rc={rc}); keeping video without music")
            if os.path.exists(tmp_mus):
                os.remove(tmp_mus)
        if segs and _bed and os.path.exists(_bed):
            os.remove(_bed)
    elif single:
        print(f"   ⚠️  Music file not found: {single} — skipping")

    print(f"\n🎉 SUCCESS: Final movie assembled at -> {FINAL_OUT}")
    print(f"   Stage 4 compositing time: {time.time()-t_start:.1f}s\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Stage 4: compositing.")
    ap.add_argument("--text", action="store_true",
                    help="Text-only mode: silent video, scenes timed by reading length.")
    ap.add_argument("--upscale", default="",
                    help="Upscale each frame to WxH (e.g. 1920x1080) BEFORE burning text, "
                         "so subtitles stay sharp. Aspect ratio is preserved (letterboxed).")
    ap.add_argument("--sharpen", type=float, default=0.8,
                    help="Unsharp amount applied after upscaling (default 0.8). Low-res "
                         "Wan/MuseTalk clips go soft when scaled up; this restores edge "
                         "crispness. 0 disables; ~0.5 subtle, ~1.2 strong (may ring).")
    ap.add_argument("--bgm", default="",
                    help="Background music. Either one track for the whole film "
                         "('music.mp3'), or per-section tracks keyed by scene range "
                         "('1-55:eerie.mp3,56-95:warm.mp3'). Scenes no range covers "
                         "stay silent. Empty = no music.")
    ap.add_argument("--bgm-crossfade", type=float, default=2.0,
                    help="Seconds each music section fades in/out at its edges (default 2).")
    ap.add_argument("--bgm-volume", type=float, default=0.05,
                    help="Music level under SILENT scenes and title/end cards, 0.0-1.0 "
                         "(default 0.05). Also the flat level for --text and --bgm-duck.")
    ap.add_argument("--bgm-volume-narration", type=float, default=None,
                    help="Music level under narration scenes (default 0.01). Music that "
                         "sits well under a wordless shot fights the voice once someone "
                         "speaks, so speech scenes take a much lower level.")
    ap.add_argument("--bgm-volume-dialogue", type=float, default=None,
                    help="Music level under dialogue scenes (default 0.01).")
    ap.add_argument("--bgm-fade", type=float, default=0.3,
                    help="Seconds to ramp between levels at scene boundaries "
                         "(default 0.3). Use 0 for hard steps.")
    ap.add_argument("--bgm-duck", action="store_true",
                    help="Use sidechain ducking (music pulled down by the narration "
                         "itself) INSTEAD of per-scene-kind levels.")
    ap.add_argument("--min-scene-seconds", type=float, default=3.5,
                    help="Hold every voiced scene at least this long, freezing the last "
                    "frame after the line ends so a short line doesn't flash past "
                    "(default 3.5). Use 0 to cut the moment the audio stops.")
    _a, _ = ap.parse_known_args()
    if _a.text:
        TEXT_ONLY = True
    UPSCALE_TO = _a.upscale.strip().lower()
    SHARPEN_AMOUNT = max(0.0, _a.sharpen)
    MIN_SCENE_SECONDS = max(0.0, _a.min_scene_seconds)
    MUSIC_FILE     = _a.bgm.strip()
    MUSIC_VOLUME   = _a.bgm_volume
    MUSIC_VOL_NARR = _a.bgm_volume_narration if _a.bgm_volume_narration is not None else 0.01
    MUSIC_VOL_DLG  = _a.bgm_volume_dialogue  if _a.bgm_volume_dialogue  is not None else 0.01
    MUSIC_FADE     = max(0.0, _a.bgm_fade)
    MUSIC_CROSSFADE = max(0.0, _a.bgm_crossfade)
    MUSIC_DUCK     = _a.bgm_duck
    main()
