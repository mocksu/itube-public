#!/usr/bin/env python3
"""
Stage 2: Audio Generation.
Uses edge-tts to generate neural voice audio per scene. Normalizes English
speaker names (Grandpa, Aunt, ...) to the Chinese keys used in VOICE_MAP so
voices resolve correctly regardless of what Stage 1's LLM emitted.
"""
import os
import sys
import json
import asyncio
import subprocess
import edge_tts

PREFIX      = os.environ.get("VIDEO_PREFIX", "output")
PREFIX_BASE = os.path.basename(PREFIX)          # filename stem, flatten-safe
SCENES_JSON = f"{PREFIX}_scenes.json"
AUDIO_DIR   = f"{PREFIX}_audio"

# Single source of truth for per-scene filenames. Keyed on SCENE_ID (NOT list
# position) and prefixed with the run basename so files are flatten-safe and
# all stages (audio/images/compositing) agree. Stages 3 and 4 use the identical
# scheme: {PREFIX_BASE}_scene_{SCENE_ID}_audio.mp3 / _meta.json.
def audio_name(sid):
    return f"{PREFIX_BASE}_scene_{sid}_audio.mp3"

def meta_name(sid):
    return f"{PREFIX_BASE}_scene_{sid}_meta.json"

# Normalize whatever the LLM emits -> canonical Chinese speaker key
SPEAKER_NORMALIZE = {
    "xiao ming": "小明", "小明": "小明",
    "mom": "妈妈", "mother": "妈妈", "妈妈": "妈妈",
    "dad": "爸爸", "father": "爸爸", "爸爸": "爸爸",
    "grandpa": "爷爷", "grandfather": "爷爷", "爷爷": "爷爷",
    "aunt": "小姨", "auntie": "小姨", "小姨": "小姨",
    "commander": "司令员", "司令员": "司令员",
    "telegrapher": "电报员", "电报员": "电报员",
    "narrator": "NARRATOR", "旁白": "NARRATOR", "NARRATOR": "NARRATOR",
}

VOICE_MAP = {
    "爷爷": "zh-CN-YunjianNeural",
    "爸爸": "zh-CN-YunxiNeural",
    "小姨": "zh-CN-XiaoxiaoNeural",
    "妈妈": "zh-CN-XiaoniNeural",
    "小明": "zh-CN-XiaoxiaoNeural",
    "司令员": "zh-CN-YunjianNeural",
    "电报员": "zh-CN-YunxiNeural",
    "NARRATOR": "zh-CN-YunyangNeural",   # distinct storytelling voice
}

# Narration wants a storytelling voice; picked per language. Overridable by a
# "NARRATOR" entry in characters.json.
NARRATOR_VOICES = {
    "zh": "zh-CN-YunyangNeural",
    "en": "en-US-GuyNeural",
}
LANG = "zh"                     # set from --lang in main(); zh keeps old behaviour
NARRATOR_VOICE = NARRATOR_VOICES["zh"]

def load_char_voices(lang="zh"):
    """Map speaker name/id -> assigned voice from characters.json (source of truth).

    Casting is stored per language ("voice_zh" / "voice_en") so a Chinese cut and
    an English dub never clobber each other. A legacy single "voice" field is
    honoured as the Chinese pick.
    """
    dir_name = os.path.dirname(PREFIX)
    cj = os.path.join(dir_name, "characters.json") if dir_name else "characters.json"
    m = {}
    if os.path.exists(cj):
        try:
            data = json.load(open(cj, encoding="utf-8"))
            for c in data.get("characters", []):
                v = c.get(f"voice_{lang}") or (c.get("voice") if lang == "zh" else None)
                if not v:
                    continue
                for k in (c.get("id"), c.get("name_zh"), c.get("name")):
                    if k:
                        m[str(k).strip()] = v
                        m[str(k).strip().lower()] = v
        except Exception as e:
            print(f"⚠️  Could not read character voices: {e}")
    return m

CHAR_VOICES = load_char_voices()

def normalize_speaker(raw):
    if not raw:
        return "NARRATOR"
    return SPEAKER_NORMALIZE.get(raw.strip().lower(), SPEAKER_NORMALIZE.get(raw.strip(), raw.strip()))

def resolve_voice(raw_speaker, speaker):
    """Voice priority: characters.json (by raw name or normalized) -> legacy
    VOICE_MAP -> narrator default. The narrator can be overridden by a
    "NARRATOR" entry in characters.json, else uses the current language's voice."""
    if str(speaker).strip().upper() == "NARRATOR":
        return CHAR_VOICES.get("NARRATOR", NARRATOR_VOICE)
    for key in (str(raw_speaker).strip(), str(raw_speaker).strip().lower(),
                str(speaker).strip(), str(speaker).strip().lower()):
        if key in CHAR_VOICES:
            return CHAR_VOICES[key]
    return VOICE_MAP.get(speaker, NARRATOR_VOICE)

async def generate_neural_audio(text, voice_name, output_path):
    communicate = edge_tts.Communicate(text, voice_name)
    await communicate.save(output_path)


def audio_is_valid(path):
    """Is this a real, decodable audio file?

    edge-tts can fail without raising: a dropped connection or a bad voice name
    leaves behind an empty or truncated mp3. Left on disk, that file looks
    "cached" on the next run and gets fed straight to MuseTalk/ffmpeg, which
    then die on it. So every freshly written track is checked before we agree it
    exists.
    """
    if not os.path.exists(path) or os.path.getsize(path) < 512:
        return False
    try:
        # Decode it, don't just read the header: a truncated mp3 still reports a
        # plausible duration in its metadata but blows up when something
        # actually tries to read the frames (which is how this bites MuseTalk).
        r = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path, "-f", "null", "-"],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=60)
        if r.returncode != 0 or (r.stderr or "").strip():
            return False
        d = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", path],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=20)
        return d.returncode == 0 and float((d.stdout or "0").strip() or 0) > 0.05
    except Exception:
        return False


def discard_bad_audio(audio_path, meta_path):
    """Remove a half-written track so the next run regenerates it."""
    for p in (audio_path, meta_path):
        try:
            if os.path.exists(p):
                os.remove(p)
        except Exception:
            pass

def generate_audio_for_scenes():
    if not os.path.exists(SCENES_JSON):
        print(f"❌ Missing data framework file: {SCENES_JSON}")
        sys.exit(1)
    os.makedirs(AUDIO_DIR, exist_ok=True)

    with open(SCENES_JSON, "r", encoding="utf-8") as f:
        scenes = json.load(f)

    print(f"🎙️ Starting Audio Generation for {len(scenes)} scenes...")
    failed = []

    for i, scene in enumerate(scenes, start=1):
        sid = scene.get("SCENE_ID", scene.get("scene_id", i))
        raw_speaker = scene.get("SPEAKER", scene.get("speaker", "NARRATOR"))
        speaker = normalize_speaker(raw_speaker)
        tts_text = scene.get("TEXT", scene.get("narration", "")).strip()

        audio_path = os.path.join(AUDIO_DIR, audio_name(sid))
        meta_path  = os.path.join(AUDIO_DIR, meta_name(sid))

        if scene.get("SILENT") is True or str(scene.get("TYPE","")).strip().lower() == "silent":
            print(f"🔇 Scene {sid}: silent scene, no audio.")
            continue

        if not tts_text or tts_text in ['""', "''"] or len(tts_text) < 1:
            print(f"⏭️  Scene {sid}: blank text, skipping.")
            continue

        voice = resolve_voice(raw_speaker, speaker)

        fresh_voices = os.environ.get("FRESH_VOICES", "0") == "1"
        fresh_audio  = os.environ.get("FRESH_AUDIO", "0") == "1"
        if (not fresh_voices) and (not fresh_audio) \
                and os.path.exists(audio_path) and os.path.exists(meta_path):
            if audio_is_valid(audio_path):
                # Only trust the cache if the line hasn't changed. The meta file
                # records the text that was actually synthesized; if the
                # screenplay has since been edited (e.g. 文言 rewritten to 白话),
                # the old mp3 no longer matches the subtitle and must be redone.
                _cached_text = None
                try:
                    with open(meta_path, encoding="utf-8") as _mf:
                        _cached_text = json.load(_mf).get("text")
                except Exception:
                    _cached_text = None
                if _cached_text == tts_text:
                    print(f"  ✓ Scene {sid} Audio: Cached")
                    continue
                print(f"  ✏️  Scene {sid}: line changed since last render — regenerating")
                discard_bad_audio(audio_path, meta_path)
            else:
                # A corrupt leftover from an earlier failed run: drop it and redo.
                print(f"  ♻️  Scene {sid}: cached audio is unreadable — regenerating")
                discard_bad_audio(audio_path, meta_path)

        print(f"  🎙️ Generating Audio for Scene {sid} [{raw_speaker} -> {speaker} / {voice}]...")
        try:
            asyncio.run(generate_neural_audio(tts_text, voice, audio_path))
            if not audio_is_valid(audio_path):
                raise RuntimeError(
                    f"edge-tts produced no usable audio (check that the voice "
                    f"'{voice}' exists: edge-tts --list-voices)")
            with open(meta_path, "w", encoding="utf-8") as fm:
                json.dump({"speaker": speaker, "text": tts_text, "voice": voice}, fm, ensure_ascii=False)
        except Exception as e:
            discard_bad_audio(audio_path, meta_path)
            failed.append(sid)
            print(f"  ❌ Scene {sid}: {e}")

    return failed

def report_failures(failed):
    if failed:
        print(f"\n❌ {len(failed)} scene(s) have no audio: {failed}")
        print("   Nothing was left half-written, so re-running Stage 2 will retry them.")
        print("   Stage 3 would fail on these scenes, so stopping here.")
        sys.exit(1)


def main():
    global LANG, NARRATOR_VOICE, CHAR_VOICES
    import argparse
    ap = argparse.ArgumentParser(description="Stage 2: TTS audio generation.")
    ap.add_argument("--lang", choices=["zh", "en"], default="zh",
                    help="Voice language: picks the per-language casting from "
                         "characters.json (voice_zh / voice_en) and the matching "
                         "narrator voice. Default zh.")
    a, _ = ap.parse_known_args()
    LANG = a.lang
    NARRATOR_VOICE = NARRATOR_VOICES.get(LANG, NARRATOR_VOICES["zh"])
    CHAR_VOICES = load_char_voices(LANG)
    print(f"🗣️  Voice language: {LANG}")
    failed = generate_audio_for_scenes()
    report_failures(failed)
    print("✅ SUCCESS: Stage 2: Audio Generation complete.")

if __name__ == "__main__":
    main()
