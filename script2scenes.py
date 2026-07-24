#!/usr/bin/env python3
"""
Stage 1 (Pure Deterministic Parser): 
Completely bypasses local LLM generation. Directly tokenizes Claude's structured masterpiece 
screenplay (.txt) into standardized asset library ('characters.json') and pipeline timeline ('story_scenes.json').
100% immune to hangs, repetitive loops, and context contamination.
"""
import os
import sys
import json
import re

def main():
    if len(sys.argv) < 2:
        print("Usage: script2scenes.py <path_to_story.txt>")
        sys.exit(1)

    story_file = sys.argv[1]
    if not os.path.exists(story_file):
        print(f"❌ Error: Cannot find {story_file}")
        sys.exit(1)

    with open(story_file, 'r', encoding='utf-8') as f:
        content = f.read()

    prefix = os.environ.get("VIDEO_PREFIX", "output")
    dir_name = os.path.dirname(prefix)
    char_json_path = os.path.join(dir_name, "characters.json") if dir_name else "characters.json"
    scenes_json_path = f"{prefix}_scenes.json"

    # ---- Optional title card metadata -----------------------------------
    title_text = ""
    title_prompt = ""
    mt = re.search(r'\[Title\]\s*:?\s*([^\n]+)', content, re.IGNORECASE)
    if mt:
        title_text = mt.group(1).strip()
    mtp = re.search(r'\[TitleImage\]\s*:?\s*([^\n]+)', content, re.IGNORECASE)
    if mtp:
        title_prompt = mtp.group(1).strip()

    title_json_path = f"{prefix}.title.json"
    
    if title_text or title_prompt:
        with open(title_json_path, "w", encoding="utf-8") as ft:
            json.dump({"title": title_text, "image_prompt": title_prompt},
                      ft, ensure_ascii=False, indent=4)

    # =====================================================================
    # 🎭 PHASE 1: PARSE CHARACTER ASSET BIBLE (DETERMINISTIC REGEX)
    # =====================================================================
    print(f"\n--- [Stage 1 - Pass 1] Tokenizing Character Library from Script File ---")
    
    characters_list = []
    seen_ids = set()
    
    # Verified-working edge-tts voice pools (tested on this box). Characters are
    # assigned round-robin within their gender bucket so they stay distinct.
    # Verified-working edge-tts voice pools (tested on this box), per language.
    # Characters are assigned round-robin within their gender bucket so they stay
    # distinct. The narrator voice is kept OUT of the character pools: narration
    # wants a storytelling voice, dialogue wants a conversational one.
    VOICE_POOLS = {
        "zh": {
            "narrator": "zh-CN-YunyangNeural",
            "male":   ["zh-CN-YunjianNeural", "zh-CN-YunxiNeural"],
            "female": ["zh-CN-XiaoyiNeural", "zh-CN-XiaoxiaoNeural", "zh-CN-XiaoniNeural"],
        },
        "en": {
            "narrator": "en-US-GuyNeural",
            "male":   ["en-US-AndrewNeural", "en-US-EricNeural", "en-US-ChristopherNeural"],
            "female": ["en-US-AriaNeural", "en-US-JennyNeural", "en-US-MichelleNeural"],
        },
        
    }
    def infer_gender(profile):
        p = profile.lower()
        if re.search(r'\b(woman|girl|female|lady|she|her|mother|daughter|sister|aunt|queen|empress)\b', p):
            return "female"
        return "male"  # default

    # Load any existing characters.json so manual voice edits survive (unless --fresh-voices).
    # Keys are (id_or_name, "voice_zh"/"voice_en"). A legacy single "voice" field is
    # treated as the Chinese pick, so older projects keep their existing casting.
    fresh_voices = os.environ.get("FRESH_VOICES", "0") == "1"
    prior_voice = {}
    if os.path.exists(char_json_path) and not fresh_voices:
        try:
            old = json.load(open(char_json_path, encoding="utf-8"))
            for c in old.get("characters", []):
                names = [c.get("id"), c.get("name_zh")]
                for key in ("voice_zh", "voice_en"):
                    if c.get(key):
                        for nm in names:
                            if nm:
                                prior_voice[(nm, key)] = c[key]
                if c.get("voice") and not c.get("voice_zh"):
                    for nm in names:
                        if nm:
                            prior_voice[(nm, "voice_zh")] = c["voice"]
        except Exception:
            pass

    _used = {"male": 0, "female": 0}
    def assign_voices(cid, name_zh, gender):
        """Return {'voice_zh': ..., 'voice_en': ...} for one character.

        Both languages are assigned up front and stored side by side, so a
        Chinese cut and an English dub of the same project never overwrite each
        other's casting. Prior/manual picks are preserved unless --fresh-voices.
        """
        idx = _used.get(gender, 0)
        out = {}
        for lang in ("zh", "en"):
            key = f"voice_{lang}"
            prior = prior_voice.get((cid, key)) or prior_voice.get((name_zh, key))
            if prior:
                out[key] = prior
                continue
            pool = VOICE_POOLS[lang].get(gender) or VOICE_POOLS[lang]["male"]
            out[key] = pool[idx % len(pool)]
        _used[gender] = idx + 1
        return out

    # Locate [Character X]: Name \n [optional Gender:] \n Visual Profile (English): Description
    char_blocks = re.findall(
        r'\[Character\s+\d+\]:\s*([^\n]+)\n(?:\s*Gender:\s*([^\n]+)\n)?\s*Visual\s+Profile\s*\(English\):\s*([^\n]+)',
        content, re.IGNORECASE)

    for name_zh, gender_raw, visual_desc in char_blocks:
        name_zh = name_zh.strip()
        visual_desc = visual_desc.strip()
        # Gender: explicit line wins; else infer from the profile text.
        g = (gender_raw or "").strip().lower()
        if g in ("男", "male", "m", "man"):
            gender = "male"
        elif g in ("女", "female", "f", "woman"):
            gender = "female"
        else:
            gender = infer_gender(visual_desc)
        
        # Build a safe, stable English ID (e.g. "郭靖" -> "GuoJing", or clean spaces)
        # Fallback dictionary for major figures if LLM output requires name matching mapping

        char_id = name_zh.replace(" ", "")
        
        if char_id not in seen_ids:
            seen_ids.add(char_id)
            characters_list.append({
                "id": char_id,
                "name_zh": name_zh,
                "gender": gender,
                **assign_voices(char_id, name_zh, gender),
                "visual_profile": visual_desc
            })

    # Fallback 1: header-less bible. The LLM sometimes drops the "[Character N]:"
    # line, leaving bare "Gender: X" + "Visual Profile (English): ...NAME..." pairs.
    # Pair each Gender line with the following Visual Profile line and pull the
    # Chinese name out of the profile text (e.g. "Han Chinese woman 李莫愁, ...").
    # This keeps gender/voice correct even when the name headers are missing.
    if not characters_list:
        headerless = re.findall(
            r'Gender:\s*([^\n]+)\n\s*Visual\s+Profile\s*\(English\):\s*([^\n]+)',
            content, re.IGNORECASE)
        for gender_raw, visual_desc in headerless:
            visual_desc = visual_desc.strip()
            g = (gender_raw or "").strip().lower()
            if g in ("男", "male", "m", "man"):
                gender = "male"
            elif g in ("女", "female", "f", "woman"):
                gender = "female"
            else:
                gender = infer_gender(visual_desc)
            # Name = first run of 2-4 CJK chars in the profile's first phrase
            # (before the first comma), e.g. "...woman 李莫愁, sharp..." -> 李莫愁.
            head = visual_desc.split(",")[0]
            m = re.search(r'[\u4e00-\u9fff]{2,4}', head)
            name_zh = m.group(0) if m else None
            if not name_zh:
                continue
            char_id = name_zh.replace(" ", "")
            if char_id not in seen_ids:
                seen_ids.add(char_id)
                characters_list.append({
                    "id": char_id,
                    "name_zh": name_zh,
                    "gender": gender,
                    **assign_voices(char_id, name_zh, gender),
                    "visual_profile": visual_desc
                })

    # Fallback 2: still nothing — mine speakers from Scene Dialogue tags. These
    # have no profile text, so infer gender from the name is impossible; assign
    # by the voice pool's gender default but still give a stable voice.
    if not characters_list:
        dialogue_speakers = re.findall(r'Type:\s*Dialogue\s*-\s*([^\n]+)', content, re.IGNORECASE)
        for spk in set(dialogue_speakers):
            spk = spk.strip()
            if spk and spk not in seen_ids:
                seen_ids.add(spk)
                cid = spk.replace(" ", "")
                gender = "male"  # unknown; default bucket
                characters_list.append({
                    "id": cid,
                    "name_zh": spk,
                    "gender": gender,
                    **assign_voices(cid, spk, gender),
                    "visual_profile": f"A cinematic portrait of {spk}, high detailed features."
                })

    char_data = {"characters": characters_list}
    with open(char_json_path, "w", encoding="utf-8") as fc:
        json.dump(char_data, fc, ensure_ascii=False, indent=4)
    print(f"   ✓ Extracted {len(characters_list)} unique character templates securely.")
    print(f"✅ SUCCESS: Asset Profile mapped cleanly -> {char_json_path}")

    # =====================================================================
    # 🎬 PHASE 2: PARSE STORYBOARD TIMELINE CHANNELS
    # =====================================================================
    print(f"\n--- [Stage 1 - Pass 2] Compiling Structured Scenes into Timeline Json ---")
    
    # Split input document into distinct [Scene X] chunks safely
    scene_chunks = re.split(r'\[Scene\s+(\d+)\]', content, flags=re.IGNORECASE)
    
    scenes_data = []
    
    # re.split creates a list: [preamble, "1", "scene 1 text block", "2", "scene 2 text block", ...]
    if len(scene_chunks) >= 3:
        for i in range(1, len(scene_chunks), 2):
            scene_id = int(scene_chunks[i])
            body = scene_chunks[i+1]
            
            # Extract standard key attributes using granular lookbehind/lookahead blocks
            type_match   = re.search(r'Type:\s*([^\n]+)', body, re.IGNORECASE)
            chars_match  = re.search(r'Characters?:\s*([^\n]+)', body, re.IGNORECASE)
            visual_match = re.search(r'Visual:\s*([^\n]+)', body, re.IGNORECASE)
            # Silent scenes carry no narration/dialogue: a wordless "breathing"
            # shot (establishing pan, silent reaction, or a caption card like
            # "嵩山少林·1678年5月"). They must NOT be dropped for lacking Audio.
            # Detected up front because the audio fallback below must not run on them.
            _type_str_early = type_match.group(1).strip() if type_match else ""
            is_silent = _type_str_early.strip().lower() == "silent"

            # Spoken text: first try explicit labels (narration scenes), then fall back to
            # a "speaker：line" dialogue line (fullwidth or ASCII colon). The negative
            # lookahead keeps it from matching metadata lines like Type:/Characters:/Visual:/
            # Caption:/Duration:. The fallback is skipped entirely for Silent scenes: they
            # are defined by having no spoken line, so guessing one can only produce a false
            # positive (it used to grab "Duration: 3" and burn "3" in as a subtitle).
            audio_match  = re.search(r'(?:Audio|Narration|Dialogue):\s*"?([^\n]+?)"?\s*$', body, re.IGNORECASE | re.MULTILINE)
            if not audio_match and not is_silent:
                audio_match = re.search(
                    r'^(?!\s*(?:Type|Characters?|Visual|Audio|Narration|Dialogue|Caption|Duration)\s*[：:])[^\n:：]{1,20}[：:]\s*([^\n]+?)\s*$',
                    body, re.IGNORECASE | re.MULTILINE)

            if not type_match or not visual_match or (not audio_match and not is_silent):
                continue # Skip partial or incomplete data blocks

            type_str = type_match.group(1).strip()
            visual_prompt = visual_match.group(1).strip()
            audio_text = audio_match.group(1).strip() if audio_match else ""
            # Silent scenes often write Audio: "" — normalize stray quote chars to empty.
            if is_silent:
                audio_text = audio_text.strip().strip('"').strip("'").strip()
            caption_match = re.search(r'Caption:\s*([^\n]+)', body, re.IGNORECASE)
            caption_text = caption_match.group(1).strip() if caption_match else ""
            # Optional Duration line (seconds) — mainly for Silent scenes, which have
            # no audio to derive length from. LLM may write "Duration: 6"; if absent,
            # downstream uses a default. Accept int or float.
            duration_match = re.search(r'Duration:\s*([0-9]+(?:\.[0-9]+)?)', body, re.IGNORECASE)
            duration_val = float(duration_match.group(1)) if duration_match else None

            # Characters present in this scene (for profile injection downstream).
            characters_in_scene = []
            if chars_match:
                raw = chars_match.group(1).strip()
                if raw.upper() not in ("NONE", "N/A", ""):
                    # split on Chinese/ASCII commas and slashes
                    for nm in re.split(r'[,，/、]', raw):
                        nm = nm.strip()
                        if nm and nm.upper() != "NARRATOR":
                            characters_in_scene.append(nm)
            
            # Deconstruct Speaker and Subject assignments elegantly
            if is_silent:
                speaker = "NARRATOR"
                subject = characters_in_scene[0] if characters_in_scene else "NONE"
            elif "Dialogue" in type_str:
                # Type says: Dialogue - Speaker Name
                speaker_parts = type_str.split("-")
                speaker = speaker_parts[1].strip() if len(speaker_parts) > 1 else "UNKNOWN"
                # For dialogue, Subject is always the active talking character actor
                subject = speaker
            else:
                speaker = "NARRATOR"
                subject = "NARRATOR"
                
            # If dialogue and no explicit Characters line, the speaker is present.
            if not characters_in_scene and "Dialogue" in type_str and speaker not in ("NARRATOR","UNKNOWN"):
                characters_in_scene = [speaker]

            scenes_data.append({
                "SCENE_ID": scene_id,
                "SPEAKER": speaker,
                "SUBJECT": subject,
                "CHARACTERS": characters_in_scene,
                "TEXT": audio_text,
                "PROMPT": visual_prompt,
                "SILENT": is_silent,
                "CAPTION": caption_text,
                "DURATION": duration_val,
                "TYPE": type_str
            })

    # Sort array strictly by numeric identifier to preserve cinematic continuity
    scenes_data = sorted(scenes_data, key=lambda x: x["SCENE_ID"])

    # Renumber to contiguous 1..N so every downstream stage (audio/images/compositing)
    # keys on the same sequential id even when the screenplay's [Scene N] numbers have gaps.
    for i, s in enumerate(scenes_data, 1):
        s["SCENE_ID"] = i

    with open(scenes_json_path, 'w', encoding='utf-8') as fs:
        json.dump(scenes_data, fs, ensure_ascii=False, indent=4)

    print(f"   ✓ Compiled {len(scenes_data)} total timeline scenes with absolute ordering.")
    print(f"✅ SUCCESS: Pipeline Directed Storyboard materialized -> {scenes_json_path}")

if __name__ == "__main__":
    main()
