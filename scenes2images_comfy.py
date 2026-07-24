#!/usr/bin/env python3
"""
Stage 3: Per-scene talking-head generation.

Two phases per scene:
  Phase A - FLUX.1-dev + PuLID  -> portrait PNG (face locked to character ref)
  Phase B - ffmpeg crop -> 512x512 silent source video
            -> MuseTalk (LoadVideo + LoadAudio) -> silent lip-synced MP4

MuseTalk writes its result to:
    {COMFY_OUTPUT}/{video_basename}_{audio_basename}.mp4
where audio_basename is always 'musetalk_src_audio' (our nodes.py patch saves
the AUDIO object to musetalk_src_audio.wav). We give each scene a unique video
basename (scene_{sid}_face) so outputs don't collide.

The final silent MP4 is copied to {OUT_DIR}/scene_{sid}_output.mp4.
Stage 4 (scenes2video.py) muxes the per-scene audio back in.

Canonical character portraits (CHAR_DIR/{name}.png) are the reference faces that
PuLID locks onto across every scene. By default they are generated locally via
plain FLUX. If a Tensor.Art (TAMS) token is configured, `generate_character_portrait`
will try Tensor.Art first for a higher-quality reference face, then fall back to
local FLUX automatically — so the pipeline never hard-fails on a network/API/credit
issue. Set TA_TOKEN and TA_MODEL_ID in the environment to enable it.
"""
import json
import os
import sys
import time
import shutil
import glob
import re
import subprocess
import urllib.request
import urllib.error
# (comfy_utils lifecycle is used by make_video; Stage 3 self-restarts for move/nocap)

# Optional Tensor.Art portrait backend. Import is soft: if the module isn't
# present the pipeline still runs with local FLUX only.
try:
    from tensorart_portrait import generate_portrait_tensorart
except Exception:
    generate_portrait_tensorart = None

# ---- Paths ----
COMFY_URL    = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")   # set per style by make_video
PREFIX       = os.environ.get("VIDEO_PREFIX", "output")
PREFIX_BASE  = os.path.basename(PREFIX)         # filename stem, flatten-safe
SCENES_JSON  = f"{PREFIX}_scenes.json"
OUT_DIR      = f"{PREFIX}_images"
AUDIO_DIR    = f"{PREFIX}_audio"
CHAR_DIR     = os.path.join(os.path.dirname(PREFIX), "characters")
CHAR_JSON    = os.path.join(os.path.dirname(PREFIX), "characters.json")
TITLE_JSON   = f"{PREFIX}.title.json"
COMFY_INPUT  = os.path.expanduser(os.environ.get("COMFY_INPUT",  "~/softspace/ai/ComfyUI/input"))
COMFY_OUTPUT = os.path.expanduser(os.environ.get("COMFY_OUTPUT", "~/softspace/ai/ComfyUI/output"))
# For move/nocap self-restart (set per style by make_video; default = cons stack)
COMFY_DIR_ENV    = os.path.expanduser(os.environ.get("COMFY_DIR", "~/softspace/ai/ComfyUI"))
COMFY_PYTHON_ENV = os.environ.get("COMFY_PYTHON", "/usr/bin/python3")

# Per-scene filenames keyed on SCENE_ID and prefixed with the run basename, so
# all stages (audio/images/compositing) agree and files are flatten-safe.
# These MUST match scenes2audio.py and scenes2video.py exactly.
def audio_name(sid):
    return f"{PREFIX_BASE}_scene_{sid}_audio.mp3"

def output_name(sid):
    return f"{PREFIX_BASE}_scene_{sid}_output.mp4"

# ---- Generation Constants ----
# WIDTH/HEIGHT default to 3:4 (768x1024). Overridable at runtime via the
# --width/--height (or --vertical) CLI flags parsed in main(), which rebind
# these module globals BEFORE any graph is built. All graph builders read
# WIDTH/HEIGHT at call time, so the override propagates everywhere.
WIDTH, HEIGHT = 1024, 768
TEXT_ONLY = False   # set by --text; renders stills only, no audio/lip-sync

# ---- Render style (video.one merged pipeline) ----
#   text  (default) : cons standard — stills only, no audio, timed by text (Stage 4)
#   audio           : cons standard — stills + narration audio + MuseTalk dialogue lip-sync
#   move            : move standard — Wan2.2 i2v motion for every scene, audio, subtitles
#   nocap           : move standard — same as move, no subtitles (Stage 4)
STYLE            = "text"     # rebound by --text/--audio/--move/--nocap in main()
MOTION_ENABLED   = False      # True for move/nocap
MUSE_ENABLED     = False      # True with --muse: dialogue uses MuseTalk, narration uses Wan
FLUX_TIMEOUT     = 600        # cons standard; raised to 1200 for move/nocap (Wan-adjacent FLUX is slower)

# ---- Wan2.2 i2v motion config (move standard) ----
WAN_TEMPLATE     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wan_i2v_480.json")
WAN_WIDTH        = 480        # landscape default (verified safe on 16GB)
WAN_HEIGHT       = 272        # 16:9-ish horizontal; use --vertical for Shorts
WAN_MAX_SECONDS  = 4.0        # duration cap on 16GB (480x272 @ 4s verified safe)
WAN_MOTION_SUFFIX = (", cinematic subtle motion, camera slowly moves, "
                     "natural movement, smooth motion")
# Silent scenes that contain a face must NOT get mouth motion — Wan will
# otherwise invent lip/jaw movement on a close-up, so a silent character looks
# like they're mouthing or gasping (the "S40 mouth still moves" artifact). For
# those scenes we swap the suffix: keep ambient motion (hair, cloth, snow, slow
# camera, head) but explicitly hold the mouth closed. Pure environment silent
# scenes (no face) keep the normal suffix and full motion.
WAN_SILENT_FACE_SUFFIX = (", cinematic subtle motion, camera slowly moves very "
                          "slightly, gentle ambient movement of hair and clothing, "
                          "mouth closed, lips together, still silent expression, "
                          "not talking, not speaking")
# Extra negatives appended to Wan's negative prompt for silent face scenes.
WAN_SILENT_FACE_NEG = ("talking, speaking, mouth moving, mouth open, lips moving, "
                       "lip movement, jaw movement, gasping, panting, chewing")
# Faceless environment shots (Characters: NONE, verified no face in the FLUX
# frame): Wan sometimes ANIMATES A PERSON INTO the empty scene — a figure walks
# in, a face materializes — and then that invented mouth moves over silence. To
# fight that at the Wan stage, push the negative prompt hard against people and
# damp the positive toward pure ambient/environmental motion only (snow, frost,
# light, slow camera — no living subject). Whether Wan obeys is uncertain; a
# post-Wan face check (added separately) is the deterministic backstop.
WAN_NO_PEOPLE_SUFFIX = (", cinematic subtle motion, slow camera drift, drifting "
                        "snow and frost, shifting light, empty deserted scene, "
                        "no living beings, only environment moving")
WAN_NO_PEOPLE_NEG = ("person, people, human, man, woman, face, figure, silhouette, "
                     "crowd, pedestrian, character, someone walking, body, "
                     "portrait, head")
# Wan poisons the next FLUX run in the same ComfyUI instance, so move/nocap
# restarts ComfyUI between scenes (default 1). text/audio never restarts (0),
# matching cons behaviour exactly.
RESTART_EVERY    = 0          # rebound in main(): 1 when move/nocap unless overridden
STEPS         = 28
GUIDANCE      = 3.5
PULID_WEIGHT  = 0.9
FACE_SIZE     = 512

# ---- Character library (auto-cast) loaded from characters.json ----
def load_char_library():
    """Load auto-generated characters.json. Returns {key: profile} keyed by
    both English id and Chinese name_zh so any SUBJECT label resolves."""
    lib = {}
    if os.path.exists(CHAR_JSON):
        try:
            data = json.load(open(CHAR_JSON, encoding="utf-8"))
            for c in data.get("characters", []):
                cid = c.get("id") or c.get("name_zh")
                if not cid:
                    continue
                entry = {"id": cid,
                         "name_zh": c.get("name_zh", cid),
                         "visual_profile": c.get("visual_profile", c.get("description", ""))}
                for k in (c.get("id"), c.get("name_zh"), c.get("name")):
                    if k:
                        lib[str(k).strip()] = entry
                        lib[str(k).strip().lower()] = entry
        except Exception as e:
            print(f"⚠️  Could not load {CHAR_JSON}: {e}")
    return lib

CHAR_LIB = load_char_library()

def profiles_for(names):
    """Given a list of character names/ids, return (id_list, injected_text).
    injected_text concatenates each character's visual_profile so FLUX renders
    them correctly even without a face-lock (needed for multi-char scenes)."""
    ids, blurbs = [], []
    for nm in names or []:
        cid, prof = resolve_char(nm)
        if cid:
            ids.append(cid)
            if prof:
                blurbs.append(f"{cid}: {prof}")
    return ids, (" ".join(blurbs))

def resolve_char(subject):
    """Return (canonical_id, visual_profile) for a SUBJECT, or (None, '') if it
    is NARRATOR / NONE / unknown."""
    if not subject:
        return None, ""
    key = str(subject).split(",")[0].strip()
    if key.upper() in ("NARRATOR", "NONE", ""):
        return None, ""
    e = CHAR_LIB.get(key) or CHAR_LIB.get(key.lower())
    if e:
        return e["id"], e.get("visual_profile", "")
    # loose contains-match
    for k, v in CHAR_LIB.items():
        if k and (k.lower() in key.lower() or key.lower() in k.lower()):
            return v["id"], v.get("visual_profile", "")
    return None, ""

def resolve_face_target(speaker, subject):
    """Dialogue: show the speaker. Narration: show the subject if it's a known
    character, else None (pure scenic establishing shot)."""
    cid, _ = resolve_char(speaker)
    if cid:
        return cid
    cid, _ = resolve_char(subject)
    return cid  # may be None for NARRATOR/scenic

def order_by_visual_position(targets, prompt_text):
    """Reorder multi-scene character ids to match their LEFT->RIGHT position in
    the Visual/prompt text, so the regional attn_mask (which is sliced strictly
    left-to-right by list index in build_flux_pulid_multi_graph) locks each
    reference onto the correct half/third of the frame.

    Why this exists: the multi-PuLID region mask assigns portrait_filenames[i]
    to the i-th vertical band from the left. Previously that order came straight
    from the screenplay's `Characters:` line, so if the line listed people in a
    different order than the Visual placed them ("A,B" while the image shows B on
    the left), every region got the wrong reference and all faces mislocked.

    Heuristic: for each character, find where its name/id appears in the Visual
    text, look at the words just after it, and bucket by the nearest left/right
    cue (left=0, right=2, unspecified=1). Ties and unresolved names keep their
    original relative order (Python's sort is stable), so behaviour is unchanged
    whenever the text carries no left/right cues. Purely a reordering — never
    adds, drops, or renames a target."""
    if not targets or len(targets) < 2 or not prompt_text:
        return targets
    text = str(prompt_text)
    low = text.lower()

    def pos_key(t):
        _pid, _ = resolve_char(t)
        # Gather the character's known surface forms (english id + chinese name).
        forms = set()
        for cand in (t, _pid):
            if cand:
                forms.add(str(cand))
        for v in CHAR_LIB.values():
            if v.get("id") == _pid:
                if v.get("name_zh"):
                    forms.add(str(v["name_zh"]))
        # Earliest index at which any surface form is mentioned in the text.
        idxs = [text.find(f) for f in forms if f and text.find(f) >= 0]
        if not idxs:
            return 1  # unresolved -> middle bucket, stable order preserved
        near = low[min(idxs): min(idxs) + 60]
        if "left" in near:
            return 0
        if "right" in near:
            return 2
        return 1

    return sorted(targets, key=pos_key)

def upload_to_comfy(src_path):
    fname = os.path.basename(src_path)
    with open(src_path, "rb") as f:
        content = f.read()
    ext = os.path.splitext(fname)[1].lower().lstrip(".")
    ctype = {"mp4": "video/mp4", "mp3": "audio/mpeg",
             "wav": "audio/wav", "png": "image/png"}.get(ext, "application/octet-stream")
    boundary = "----ComfyBoundary"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{fname}"\r\n'
        f"Content-Type: {ctype}\r\n\r\n"
    ).encode() + content + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"{COMFY_URL}/upload/image", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["name"]

def post_prompt(graph):
    payload = {nid: node for nid, node in graph.items() if "class_type" in node}
    data = json.dumps({"prompt": payload}).encode("utf-8")
    req = urllib.request.Request(
        f"{COMFY_URL}/prompt", data=data,
        headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            resp = json.loads(r.read())
            if "prompt_id" not in resp:
                print(f"   REJECTED: {resp}")
                return None
            return resp["prompt_id"]
    except urllib.error.HTTPError as e:
        print(f"   HTTP {e.code}: {e.read().decode()[:300]}")
        return None

def wait_for_prompt(prompt_id, timeout=900):
    start = time.time()
    while time.time() - start < timeout:
        try:
            with urllib.request.urlopen(f"{COMFY_URL}/history/{prompt_id}", timeout=10) as r:
                hist = json.loads(r.read())
            if prompt_id in hist:
                entry = hist[prompt_id]
                status = entry.get("status", {})
                if status.get("completed"):
                    return True, entry
                if status.get("status_str") == "error":
                    return False, entry
                if "outputs" in entry and entry.get("outputs"):
                    return True, entry
        except Exception:
            pass
        print(".", end="", flush=True)
        time.sleep(5)
    raise TimeoutError(f"Prompt {prompt_id} timed out after {timeout}s")

def purge_comfy_vram():
    try:
        req = urllib.request.Request(
            f"{COMFY_URL}/free",
            data=b'{"unload_models": true, "free_memory": true}',
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=10):
            pass
    except Exception:
        pass

def char_portrait(target, warn=True):
    """Path to the character's portrait PNG, or None if it doesn't exist yet."""
    if not target:
        return None
    p = os.path.join(CHAR_DIR, f"{target}.png")
    return p if os.path.exists(p) else None

def char_portrait_path(target):
    """Canonical portrait path for a character id (whether or not it exists)."""
    return os.path.join(CHAR_DIR, f"{target}.png")

def build_plain_flux_graph(prompt, seed, sid):
    """Plain FLUX text-to-image (no PuLID) — for establishing a character's
    canonical face when no reference portrait exists yet."""
    return {
        "107": {"inputs": {"text": prompt, "clip": ["208", 0]}, "class_type": "CLIPTextEncode"},
        "108": {"inputs": {"vae_name": "ae.safetensors"}, "class_type": "VAELoader"},
        "109": {"inputs": {"sampler_name": "euler"}, "class_type": "KSamplerSelect"},
        "110": {"inputs": {"scheduler": "simple", "steps": STEPS, "denoise": 1, "model": ["207", 0]}, "class_type": "BasicScheduler"},
        "111": {"inputs": {"noise_seed": seed}, "class_type": "RandomNoise"},
        "112": {"inputs": {"guidance": GUIDANCE, "conditioning": ["107", 0]}, "class_type": "FluxGuidance"},
        "113": {"inputs": {"width": WIDTH, "height": HEIGHT, "batch_size": 1}, "class_type": "EmptySD3LatentImage"},
        "115": {"inputs": {"model": ["207", 0], "conditioning": ["112", 0]}, "class_type": "BasicGuider"},
        "116": {"inputs": {"noise": ["111", 0], "guider": ["115", 0], "sampler": ["109", 0], "sigmas": ["110", 0], "latent_image": ["113", 0]}, "class_type": "SamplerCustomAdvanced"},
        "117": {"inputs": {"samples": ["116", 0], "vae": ["108", 0]}, "class_type": "VAEDecode"},
        "207": {"inputs": {"unet_name": "flux1-dev-Q8_0.gguf"}, "class_type": "UnetLoaderGGUF"},
        "208": {"inputs": {"clip_name1": "t5-v1_1-xxl-encoder-Q8_0.gguf", "clip_name2": "clip_l.safetensors", "type": "flux"}, "class_type": "DualCLIPLoaderGGUF"},
        "300": {"inputs": {"filename_prefix": f"newchar_{sid}", "images": ["117", 0]}, "class_type": "SaveImage"},
    }

def _generate_character_portrait_local(target, prompt, sid):
    """Local plain-FLUX canonical portrait generator (original behaviour).
    Saves to CHAR_DIR/{name}.png and returns the path, or None on failure."""
    dest = char_portrait_path(target)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    # Art style (VIDEO_STYLE env: realistic|cartoon, default realistic). Character
    # descriptions for classical beauties (delicate, willow-brows, youthful, silk)
    # otherwise pull FLUX toward anime; a strong photoreal prefix keeps it cinematic.
    _art = os.environ.get("VIDEO_STYLE", "realistic").strip().lower()
    if _art == "cartoon":
        style_prefix = "Stylized illustration portrait, "
        style_suffix = ""
    else:
        style_prefix = ("Cinematic photorealistic film still, 35mm photography, "
                        "real human person, ")
        style_suffix = (", ultra realistic skin texture, natural lighting, "
                        "photorealistic, not anime, not cartoon, not illustration")
    # Bias the prompt toward a clean, front-facing portrait for good PuLID locking later.
    portrait_prompt = (
        f"{style_prefix}{prompt}. Clear front-facing portrait, single person, "
        f"face clearly visible, looking at camera, neutral background, sharp focus"
        f"{style_suffix}."
    )
    seed_int = (abs(hash(str(sid))) % (2**31)) or 1
    graph = build_plain_flux_graph(portrait_prompt, seed=seed_int, sid=sid)
    pid = post_prompt(graph)
    if not pid:
        return None
    ok, _ = wait_for_prompt(pid, timeout=FLUX_TIMEOUT)
    if not ok:
        return None
    for _ in range(10):
        found = sorted(glob.glob(os.path.join(COMFY_OUTPUT, f"newchar_{sid}_*.png")),
                       key=os.path.getmtime, reverse=True)
        if found:
            shutil.copy2(found[0], dest)
            return dest
        time.sleep(2)
    return None

def generate_character_portrait(target, prompt, sid):
    """Generate a canonical reference portrait for a character that has no
    reference yet, saved to CHAR_DIR/{name}.png.

    Strategy: if Tensor.Art is configured (TA_TOKEN + TA_MODEL_ID), try it first
    for a higher-quality reference face. On any failure (module missing, no creds,
    network/API/credit error), fall back to the original local plain-FLUX path so
    the pipeline behaves exactly as before. Either way the result lands at the
    same CHAR_DIR/{name}.png that PuLID reads downstream."""
    dest = char_portrait_path(target)
    os.makedirs(os.path.dirname(dest), exist_ok=True)

    if generate_portrait_tensorart is not None:
        try:
            if generate_portrait_tensorart(prompt, dest):
                return dest
        except Exception as e:
            print(f"   ⚠️  Tensor.Art portrait error ({e}); falling back to local FLUX.")

    # --- original local FLUX path (unchanged) ---
    return _generate_character_portrait_local(target, prompt, sid)

def get_audio_duration(audio_path):
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration",
           "-of", "default=noprint_wrappers=1:nokey=1", audio_path]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, check=True)
        return float(res.stdout.strip())
    except Exception:
        return 3.0

def trim_trailing_silence(audio_path):
    """Return a temp copy of the audio with trailing silence removed.

    edge-tts often appends a silent tail; MuseTalk drives the mouth across the
    WHOLE clip, so that tail becomes the character silently mouthing after the
    words are done (the "S36 说完嘴还在动" artifact). Trimming only the tail keeps
    lip motion bounded to the actual speech. This copy is used ONLY to time the
    MuseTalk source video and to feed MuseTalk; the viewer still hears the
    original scene audio, which the compositor muxes back in downstream.

    Falls back to the original path on any ffmpeg error, so this can never break
    a scene — worst case is the old behavior.
    """
    try:
        out = os.path.join(OUT_DIR, f"_lipsync_trim_{os.path.basename(audio_path)}.wav")
        # reverse -> strip leading silence (=trailing in original) -> reverse back.
        cmd = [
            "ffmpeg", "-y", "-i", audio_path,
            "-af", "areverse,silenceremove=start_periods=1:start_silence=0.05:"
                   "start_threshold=-50dB,areverse",
            out,
        ]
        rc = subprocess.run(cmd, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL).returncode
        if rc == 0 and os.path.exists(out) and get_audio_duration(out) > 0.3:
            return out
    except Exception:
        pass
    return audio_path

# Face detection for the "faceless shot" safety net. Primary detector is
# insightface (SCRFD), which returns real faces with landmarks + a detection
# score — so a back-of-head, a bun, or high-contrast wood/snow texture is NOT
# reported as a face (the false positives that plagued the Haar-only version and
# wrongly forced S38 to static). insightface is already present on this box for
# PuLID (node 124 PulidFluxInsightFaceLoader), so no new dependency. If it can't
# load for any reason we fall back to a TIGHTENED Haar cascade.
_FACE_APP = None            # insightface FaceAnalysis, or False if unavailable
_FACE_CASCADES = None       # Haar fallback

# A face must score at least this to count. SCRFD gives frontal/clear faces
# ~0.7-0.9; spurious texture hits and ambiguous back-of-head blobs score low.
FACE_DET_THRESHOLD = 0.60

def _get_insightface():
    global _FACE_APP
    if _FACE_APP is not None:
        return _FACE_APP or None
    try:
        from insightface.app import FaceAnalysis
        app = FaceAnalysis(name="buffalo_l",
                           allowed_modules=["detection"],
                           providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        app.prepare(ctx_id=0, det_size=(640, 640))
        _FACE_APP = app
        return app
    except Exception as e:
        print(f"   ⚠️  insightface unavailable ({e}); falling back to Haar face detection")
        _FACE_APP = False
        return None

def _get_face_cascades():
    global _FACE_CASCADES
    if _FACE_CASCADES is not None:
        return _FACE_CASCADES
    cascades = []
    try:
        import cv2
        base = cv2.data.haarcascades
        # Fallback only. Tightened usage below (no equalizeHist, high minNeighbors,
        # require agreement) to suppress the texture/back-of-head false positives.
        for name in ("haarcascade_frontalface_alt2.xml",
                     "haarcascade_frontalface_default.xml"):
            c = cv2.CascadeClassifier(os.path.join(base, name))
            if not c.empty():
                cascades.append(c)
    except Exception as e:
        print(f"   ⚠️  Haar face detector unavailable ({e}); relying on screenplay Characters only")
    _FACE_CASCADES = cascades
    return cascades

def _haar_has_face(png_path):
    """Tightened Haar fallback (used only if insightface can't load). Does NOT
    histogram-equalize — equalization manufactured texture/back-of-head faces
    (the S38 false positives). Calibrated on real frames so a genuine frontal
    face is caught while a back-of-head is not. Haar can't win every case (a dim
    3/4 profile may slip through here); insightface, the primary, handles those."""
    cascades = _get_face_cascades()
    if not cascades:
        return False
    try:
        import cv2
        img = cv2.imread(png_path)
        if img is None:
            return False
        h, w = img.shape[:2]
        if w > 1024:
            img = cv2.resize(img, (1024, max(1, int(h * 1024.0 / w))))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # deliberately no equalizeHist
        m = max(56, int(min(gray.shape[:2]) * 0.08))
        for c in cascades:
            if len(c.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6,
                                      minSize=(m, m))) > 0:
                return True
    except Exception:
        return False
    return False

def frame_has_face(png_path):
    """Return True if the RENDERED frame actually contains a human face.

    Safety net for when the screenplay says `Characters: NONE` (a pure
    environment shot) but FLUX hallucinates a *front-facing* person whose mouth
    Wan would then animate. A back-of-head / turned-away figure has no visible
    mouth to animate, so it should NOT count — and insightface (SCRFD, primary)
    correctly ignores it, unlike Haar. On any detector error we return False so
    detection never blocks a render (worst case: trust the screenplay).
    """
    app = _get_insightface()
    if app is not None:
        try:
            import cv2
            img = cv2.imread(png_path)
            if img is None:
                return False
            faces = app.get(img)
            # Count only confident detections. SCRFD won't return a box for a
            # plain back-of-head, and low-score spurious hits are filtered out.
            for f in faces:
                if float(getattr(f, "det_score", 0.0)) >= FACE_DET_THRESHOLD:
                    return True
            return False
        except Exception:
            # fall through to Haar on any runtime error
            pass
    return _haar_has_face(png_path)

def build_flux_pulid_graph(prompt, seed, portrait_filename, sid):
    return {
        "107": {"inputs": {"text": prompt, "clip": ["208", 0]}, "class_type": "CLIPTextEncode"},
        "108": {"inputs": {"vae_name": "ae.safetensors"}, "class_type": "VAELoader"},
        "109": {"inputs": {"sampler_name": "euler"}, "class_type": "KSamplerSelect"},
        "110": {"inputs": {"scheduler": "simple", "steps": STEPS, "denoise": 1, "model": ["178", 0]}, "class_type": "BasicScheduler"},
        "111": {"inputs": {"noise_seed": seed}, "class_type": "RandomNoise"},
        "112": {"inputs": {"guidance": GUIDANCE, "conditioning": ["107", 0]}, "class_type": "FluxGuidance"},
        "113": {"inputs": {"width": WIDTH, "height": HEIGHT, "batch_size": 1}, "class_type": "EmptySD3LatentImage"},
        "114": {"inputs": {"pulid_file": "pulid_flux_v0.9.1.safetensors"}, "class_type": "PulidFluxModelLoader"},
        "115": {"inputs": {"model": ["178", 0], "conditioning": ["112", 0]}, "class_type": "BasicGuider"},
        "116": {"inputs": {"noise": ["111", 0], "guider": ["115", 0], "sampler": ["109", 0], "sigmas": ["110", 0], "latent_image": ["113", 0]}, "class_type": "SamplerCustomAdvanced"},
        "117": {"inputs": {"samples": ["116", 0], "vae": ["108", 0]}, "class_type": "VAEDecode"},
        "119": {"inputs": {}, "class_type": "PulidFluxEvaClipLoader"},
        "120": {"inputs": {"image": portrait_filename}, "class_type": "LoadImage"},
        "124": {"inputs": {"provider": "CUDA"}, "class_type": "PulidFluxInsightFaceLoader"},
        "178": {"inputs": {"weight": PULID_WEIGHT, "start_at": 0, "end_at": 1, "model": ["207", 0], "pulid_flux": ["114", 0], "eva_clip": ["119", 0], "face_analysis": ["124", 0], "image": ["120", 0], "options": ["197", 0]}, "class_type": "ApplyPulidFlux"},
        "197": {"inputs": {"input_faces_order": "large-small", "input_faces_index": 0, "input_faces_align_mode": 1}, "class_type": "PulidFluxOptions"},
        "207": {"inputs": {"unet_name": "flux1-dev-Q8_0.gguf"}, "class_type": "UnetLoaderGGUF"},
        "208": {"inputs": {"clip_name1": "t5-v1_1-xxl-encoder-Q8_0.gguf", "clip_name2": "clip_l.safetensors", "type": "flux"}, "class_type": "DualCLIPLoaderGGUF"},
        "300": {"inputs": {"filename_prefix": f"flux_scene_{sid}", "images": ["117", 0]}, "class_type": "SaveImage"},
    }

def run_flux_phase(prompt, seed, portrait_filename, sid):
    graph = build_flux_pulid_graph(prompt, seed, portrait_filename, sid)
    pid = post_prompt(graph)
    if not pid:
        return None
    ok, _ = wait_for_prompt(pid, timeout=FLUX_TIMEOUT)
    if not ok:
        return None
    for _ in range(10):
        found = sorted(glob.glob(os.path.join(COMFY_OUTPUT, f"flux_scene_{sid}_*.png")),
                       key=os.path.getmtime, reverse=True)
        if found:
            return found[0]
        time.sleep(2)
    return None

def build_flux_pulid_multi_graph(prompt, seed, portrait_filenames, sid):
    """Multi-identity FLUX+PuLID: chain one ApplyPulidFlux per character, each
    masked to a horizontal region (auto: 2->halves, 3->thirds, 4->quarters).
    portrait_filenames is an ordered list of ComfyUI-uploaded portrait names;
    their left-to-right order matches the regions. Uses lldacing's attn_mask."""
    n = len(portrait_filenames)
    # Base graph (shared loaders, sampler, output). Chain starts at UNet (207).
    g = {
        "107": {"inputs": {"text": prompt, "clip": ["208", 0]}, "class_type": "CLIPTextEncode"},
        "108": {"inputs": {"vae_name": "ae.safetensors"}, "class_type": "VAELoader"},
        "109": {"inputs": {"sampler_name": "euler"}, "class_type": "KSamplerSelect"},
        "111": {"inputs": {"noise_seed": seed}, "class_type": "RandomNoise"},
        "112": {"inputs": {"guidance": GUIDANCE, "conditioning": ["107", 0]}, "class_type": "FluxGuidance"},
        "113": {"inputs": {"width": WIDTH, "height": HEIGHT, "batch_size": 1}, "class_type": "EmptySD3LatentImage"},
        "114": {"inputs": {"pulid_file": "pulid_flux_v0.9.1.safetensors"}, "class_type": "PulidFluxModelLoader"},
        "119": {"inputs": {}, "class_type": "PulidFluxEvaClipLoader"},
        "124": {"inputs": {"provider": "CUDA"}, "class_type": "PulidFluxInsightFaceLoader"},
        "197": {"inputs": {"input_faces_order": "large-small", "input_faces_index": 0, "input_faces_align_mode": 1}, "class_type": "PulidFluxOptions"},
        "207": {"inputs": {"unet_name": "flux1-dev-Q8_0.gguf"}, "class_type": "UnetLoaderGGUF"},
        "208": {"inputs": {"clip_name1": "t5-v1_1-xxl-encoder-Q8_0.gguf", "clip_name2": "clip_l.safetensors", "type": "flux"}, "class_type": "DualCLIPLoaderGGUF"},
    }
    # Build the PuLID chain. Each character i: LoadImage (500+i), SolidMask region
    # (600+i), ApplyPulidFlux (700+i) taking model from the previous link.
    prev_model = ["207", 0]
    region_w = max(1, WIDTH // n)
    for i, fn in enumerate(portrait_filenames):
        load_id = str(500 + i)
        full_id = str(620 + i)   # full black canvas
        rect_id = str(640 + i)   # white region rectangle
        comp_id = str(660 + i)   # composited mask
        apply_id = str(700 + i)
        x_off = i * region_w
        w_this = region_w if i < n - 1 else (WIDTH - region_w * (n - 1))
        g[load_id] = {"inputs": {"image": fn}, "class_type": "LoadImage"}
        # Full black mask (value 0 over whole canvas)
        g[full_id] = {"inputs": {"value": 0.0, "width": WIDTH, "height": HEIGHT}, "class_type": "SolidMask"}
        # White rectangle the size of this region
        g[rect_id] = {"inputs": {"value": 1.0, "width": w_this, "height": HEIGHT}, "class_type": "SolidMask"}
        # Composite the white rect onto the black canvas at x_off (paint region white)
        g[comp_id] = {"inputs": {"destination": [full_id, 0], "source": [rect_id, 0],
                                  "x": x_off, "y": 0, "operation": "add"}, "class_type": "MaskComposite"}
        g[apply_id] = {"inputs": {"weight": PULID_WEIGHT, "start_at": 0, "end_at": 1,
                                   "model": prev_model, "pulid_flux": ["114", 0],
                                   "eva_clip": ["119", 0], "face_analysis": ["124", 0],
                                   "image": [load_id, 0], "attn_mask": [comp_id, 0],
                                   "options": ["197", 0]}, "class_type": "ApplyPulidFlux"}
        prev_model = [apply_id, 0]
    # Sampler chain uses the final patched model.
    g["110"] = {"inputs": {"scheduler": "simple", "steps": STEPS, "denoise": 1, "model": prev_model}, "class_type": "BasicScheduler"}
    g["115"] = {"inputs": {"model": prev_model, "conditioning": ["112", 0]}, "class_type": "BasicGuider"}
    g["116"] = {"inputs": {"noise": ["111", 0], "guider": ["115", 0], "sampler": ["109", 0], "sigmas": ["110", 0], "latent_image": ["113", 0]}, "class_type": "SamplerCustomAdvanced"}
    g["117"] = {"inputs": {"samples": ["116", 0], "vae": ["108", 0]}, "class_type": "VAEDecode"}
    g["300"] = {"inputs": {"filename_prefix": f"flux_scene_{sid}", "images": ["117", 0]}, "class_type": "SaveImage"}
    return g


def run_flux_multi_phase(prompt, seed, portrait_filenames, sid):
    graph = build_flux_pulid_multi_graph(prompt, seed, portrait_filenames, sid)
    pid = post_prompt(graph)
    if not pid:
        return None
    ok, _ = wait_for_prompt(pid, timeout=FLUX_TIMEOUT)
    if not ok:
        return None
    for _ in range(10):
        found = sorted(glob.glob(os.path.join(COMFY_OUTPUT, f"flux_scene_{sid}_*.png")),
                       key=os.path.getmtime, reverse=True)
        if found:
            return found[0]
        time.sleep(2)
    return None


def run_plain_flux(prompt, seed, sid):
    """Plain FLUX (no PuLID, no face reference) for NARRATOR scenes, so a
    single character portrait is never stamped onto a multi-person or
    atmospheric narration shot."""
    graph = build_plain_flux_graph(prompt, seed, sid)
    pid = post_prompt(graph)
    if not pid:
        return None
    ok, _ = wait_for_prompt(pid, timeout=FLUX_TIMEOUT)
    if not ok:
        return None
    for _ in range(10):
        found = sorted(glob.glob(os.path.join(COMFY_OUTPUT, f"newchar_{sid}_*.png")),
                       key=os.path.getmtime, reverse=True)
        if found:
            return found[0]
        time.sleep(2)
    return None

def run_plain_flux_faceless(prompt, sid, max_tries=4):
    """Plain FLUX for a scene the screenplay declares faceless, re-rolled until
    the rendered frame actually contains no face.

    FLUX is deterministic: the same prompt+seed always yields the same image, so
    re-running an environment shot that hallucinated a person just reproduces the
    same person (as observed with S38). To escape that we vary the seed each
    attempt. If every attempt still shows a face we return the last frame anyway;
    the caller's static-still safety net then keeps its mouth from being animated,
    so the mouth is safe either way — the re-roll just tries to get a cleaner,
    genuinely person-free environment shot first.

    Only for declared-faceless scenes (char_ids empty). Character/narration scenes
    are supposed to show a face and never call this.
    """
    last = None
    for attempt in range(max_tries):
        # Distinct, stable-per-attempt seeds; attempt 0 keeps the original seed so
        # behavior is unchanged when the first render is already clean.
        seed = sid * 444 if attempt == 0 else (abs(hash((sid, attempt))) % (2**31)) or 1
        png = run_plain_flux(prompt, seed, sid)
        if not png:
            # generation failed this attempt; keep trying other seeds
            continue
        last = png
        if not frame_has_face(png):
            if attempt > 0:
                print(f"\n   ↻ scene {sid}: re-rolled {attempt} time(s) to a face-free frame", end="")
            return png, False   # clean environment frame
        if attempt < max_tries - 1:
            print(f"\n   ↻ scene {sid}: FLUX put a face in a faceless shot — "
                  f"re-rolling seed ({attempt + 1}/{max_tries - 1})", end="", flush=True)
    # Exhausted tries and still a face: return the last frame; caller forces static.
    if last is not None:
        print(f"\n   ⚠️  scene {sid}: still a face after {max_tries} tries — "
              f"will render static so its mouth can't move", end="")
    return last, (last is not None)


def make_source_video(portrait_png, duration, out_path):
    cmd = [
        "ffmpeg", "-y", "-loop", "1", "-i", portrait_png,
        "-vf", f"scale={FACE_SIZE}:{FACE_SIZE}:force_original_aspect_ratio=decrease,"
               f"pad={FACE_SIZE}:{FACE_SIZE}:(ow-iw)/2:(oh-ih)/2",
        "-t", str(max(duration, 1.0)), "-r", "25",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", out_path
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

def build_musetalk_graph(video_filename, audio_filename):
    return {
        "1": {"inputs": {"audio": audio_filename}, "class_type": "LoadAudio"},
        "2": {"inputs": {"file": video_filename}, "class_type": "LoadVideo"},
        "3": {"inputs": {"audio": ["1", 0], "video": ["2", 0], "bbox_shift": 0,
                         "fps": 25, "batch_size": 4, "batch_size_fa": 2,
                         "use_saved_coord": False}, "class_type": "MuseTalk"},
    }

def run_musetalk_phase(source_video_path, audio_path, sid):
    # MuseTalk truncates the output basename at the FIRST '.', so any dot before
    # the scene id destroys per-scene uniqueness and every scene collides on the
    # same stem — the old mtime fallback then hands scene N the clip that really
    # belongs to a neighbor (the "S39 static / S40 mouth-moving" swap). Build the
    # input stem with NO dots and the sid up front so the truncated name still
    # carries the sid: 'musetalkNNN_face' -> MuseTalk writes 'musetalkNNN_face_musetalk_src_audio.mp4'.
    safe_stem = f"musetalk{sid}_face"
    unique_vid = os.path.join(COMFY_INPUT, f"{safe_stem}.mp4")
    shutil.copy2(source_video_path, unique_vid)
    vid_name = upload_to_comfy(unique_vid)
    aud_name = upload_to_comfy(audio_path)
    graph = build_musetalk_graph(vid_name, aud_name)
    # Note when we submit, so we can identify the freshly-written result even if
    # the MuseTalk node mangles the output filename.
    submit_time = time.time() - 2  # small margin for clock/mtime skew
    pid = post_prompt(graph)
    if not pid:
        return None
    ok, entry = wait_for_prompt(pid, timeout=900)
    if not ok:
        # Surface the real ComfyUI error instead of silently falling back.
        try:
            st = entry.get("status", {}) if isinstance(entry, dict) else {}
            msgs = st.get("messages", [])
            errs = [m for m in msgs if isinstance(m, (list, tuple)) and m and "error" in str(m[0]).lower()]
            print(f"\n   MuseTalk ComfyUI error: {errs or st.get('status_str') or 'unknown'}", flush=True)
        except Exception as _e:
            print(f"\n   MuseTalk error (unparseable): {_e}", flush=True)
        return None
    vid_base = os.path.splitext(os.path.basename(vid_name))[0]  # 'musetalk39_face'
    # The stem is now dot-free, so the truncated output keeps the sid. Match ONLY
    # scene-specific patterns — never a bare "any recent *musetalk*.mp4", which is
    # what used to swap neighboring scenes under ret/timing races.
    scene_patterns = [
        os.path.join(COMFY_OUTPUT, f"{vid_base}_musetalk_src_audio.mp4"),
        os.path.join(COMFY_OUTPUT, f"{vid_base}_*musetalk*.mp4"),
        os.path.join(COMFY_OUTPUT, f"{vid_base}_*.mp4"),
    ]
    for _ in range(10):
        for pat in scene_patterns:
            # Only accept a file written after we submitted, so a stale same-sid
            # output from a previous run can't be picked up.
            found = [p for p in glob.glob(pat) if os.path.getmtime(p) >= submit_time]
            if found:
                return sorted(found, key=os.path.getmtime, reverse=True)[0]
        time.sleep(2)
    # Nothing found — show what's actually in the output dir to make any future
    # naming mismatch obvious instead of silently failing.
    try:
        present = sorted(glob.glob(os.path.join(COMFY_OUTPUT, "*musetalk*.mp4")))
        print(f"\n   MuseTalk output not found for scene {sid} (stem '{vid_base}'). "
              f"Present *musetalk*.mp4: {[os.path.basename(p) for p in present[-5:]]}", flush=True)
    except Exception:
        pass
    return None

def audio_readable(path):
    """Can ffmpeg actually decode this track?

    A track that fails here will fail identically in MuseTalk and in the static
    fallback, so there is no point restarting ComfyUI three times over it — the
    file is the problem, not the VRAM.
    """
    if not path:
        return True          # silent scenes legitimately have no audio
    if not os.path.exists(path) or os.path.getsize(path) < 512:
        return False
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "null", "-"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                           text=True, timeout=60)
        return r.returncode == 0 and not (r.stderr or "").strip()
    except Exception:
        return False


def fallback_static(portrait_png, audio_path, out_path, duration=None):
    # Silent scene: no audio track, hold the still for `duration` seconds.
    if audio_path is None:
        d = float(duration) if duration else 4.0
        cmd = [
            "ffmpeg", "-y", "-loop", "1", "-i", portrait_png,
            "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p",
            "-t", f"{d:.3f}", out_path
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return
    cmd = [
        "ffmpeg", "-y", "-loop", "1", "-i", portrait_png, "-i", audio_path,
        "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", out_path
    ]
    # check=False: this is already the fallback path. If it fails too, say so and
    # let the run continue — one bad scene should not throw away the other 135.
    rc = subprocess.run(cmd, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL).returncode
    if rc != 0:
        raise RuntimeError(f"static fallback failed (ffmpeg exit {rc}); "
                           f"audio may be unreadable: {audio_path}")


# ---- ComfyUI restart (move/nocap; self-contained, video.move standard) ----
# move/nocap restart uses video.move's original self-contained kill+start: no
# "wait for memory to settle" step. That settle check waits for TOTAL GPU memory
# to drop, but Ollama (qwen 35B, ~12GB) may still hold VRAM unrelated to ComfyUI,
# so it would burn the full 90s timeout every scene. Killing ComfyUI by port
# frees ComfyUI's own VRAM; that's all we need before relaunch.
_COMFY_PORT_INT = int(COMFY_URL.rsplit(":", 1)[-1])
_COMFY_BOOT_TIMEOUT = 600

def _comfy_port_open():
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(1)
    try:
        return s.connect_ex(("127.0.0.1", _COMFY_PORT_INT)) == 0
    finally:
        s.close()

def _comfy_fully_loaded():
    try:
        with urllib.request.urlopen(f"{COMFY_URL}/object_info", timeout=10) as r:
            nodes = json.loads(r.read())
        return all(n in nodes for n in ("UnetLoaderGGUF", "PulidFluxModelLoader"))
    except Exception:
        return False

def _kill_comfyui():
    if _comfy_port_open():
        os.system(f"fuser -k -9 {_COMFY_PORT_INT}/tcp >/dev/null 2>&1")
        for _ in range(40):
            if not _comfy_port_open():
                break
            time.sleep(1)
        time.sleep(2)

def _start_comfyui():
    main_py = os.path.join(COMFY_DIR_ENV, "main.py")
    if not os.path.exists(main_py):
        print(f"   ⚠️  ComfyUI not found at {COMFY_DIR_ENV}; cannot restart.")
        return False
    log = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "comfyui_autostart.log"), "a")
    subprocess.Popen(
        [COMFY_PYTHON_ENV, "main.py", "--listen", "127.0.0.1",
         "--port", str(_COMFY_PORT_INT), "--lowvram"],
        cwd=COMFY_DIR_ENV, stdout=log, stderr=subprocess.STDOUT, preexec_fn=os.setsid,
    )
    start = time.time()
    while time.time() - start < _COMFY_BOOT_TIMEOUT:
        if _comfy_fully_loaded():
            return True
        time.sleep(5)
    return False

def restart_comfyui(reason=""):
    """Full kill + relaunch (video.move standard): frees ComfyUI's VRAM/RAM and
    clears Wan-polluted state before the next FLUX run. No settle wait."""
    print(f"\n   🔁 Restarting ComfyUI{(' (' + reason + ')') if reason else ''}...", end="", flush=True)
    _kill_comfyui()
    ok = _start_comfyui()
    print(" ready" if ok else " ⚠️ restart failed (continuing on existing state)")
    return ok


# ---- Wan2.2 i2v motion (move standard) --------------------------------------
_WAN_TEMPLATE_CACHE = None

def _load_wan_template():
    """Load & cache the exported Wan i2v API graph. Returns dict or None."""
    global _WAN_TEMPLATE_CACHE
    if _WAN_TEMPLATE_CACHE is not None:
        return _WAN_TEMPLATE_CACHE
    if not os.path.exists(WAN_TEMPLATE):
        print(f"   ⚠️  Wan template not found: {WAN_TEMPLATE} — motion unavailable.")
        return None
    try:
        _WAN_TEMPLATE_CACHE = json.load(open(WAN_TEMPLATE, encoding="utf-8"))
    except Exception as e:
        print(f"   ⚠️  Could not read Wan template ({e}) — motion unavailable.")
        return None
    return _WAN_TEMPLATE_CACHE

def wan_motion(flux_png, audio_path, out_path, prompt, sid, duration=None,
               suppress_mouth=False, suppress_people=False):
    """Animate a still FLUX frame into a short motion clip via Wan2.2 i2v.

    Writes a SILENT motion mp4 to out_path. Stage 4 muxes the scene audio in and
    freeze-pads the last frame to the full audio length (its existing behaviour
    for animated clips). Returns True on success; False lets the caller fall
    back to fallback_static so the pipeline never hard-fails.

    suppress_mouth=True (silent scenes with a visible face): steer Wan to hold the
    mouth closed so a silent character doesn't appear to mouth words, while still
    allowing ambient/head/camera motion.

    suppress_people=True (verified-faceless environment shots): steer Wan away
    from animating a person INTO the empty scene (Wan otherwise sometimes walks a
    figure in whose mouth then moves over silence). Positive damps to ambient-only
    motion; negative pushes hard against any human/face.
    """
    graph = _load_wan_template()
    if graph is None:
        return False
    if duration is None:
        duration = get_audio_duration(audio_path)
    wan_dur = max(1.0, min(float(duration), WAN_MAX_SECONDS))
    try:
        start_name = upload_to_comfy(flux_png)
    except Exception as e:
        print(f"\n   ⚠️  Wan: could not upload start image ({e})")
        return False
    import copy
    g = copy.deepcopy(graph)
    # node ids from the exported wan_i2v_480.json
    try:
        g["97"]["inputs"]["image"] = start_name
        if suppress_people:
            _suffix = WAN_NO_PEOPLE_SUFFIX
        elif suppress_mouth:
            _suffix = WAN_SILENT_FACE_SUFFIX
        else:
            _suffix = WAN_MOTION_SUFFIX
        g["129:93"]["inputs"]["text"] = f"{prompt}{_suffix}"
        g["129:98"]["inputs"]["width"]  = WAN_WIDTH
        g["129:98"]["inputs"]["height"] = WAN_HEIGHT
        g["129:161"]["inputs"]["value"] = wan_dur
        g["108"]["inputs"]["filename_prefix"] = f"video/wanmove_{PREFIX_BASE}_scene_{sid}"
    except KeyError as e:
        print(f"\n   ⚠️  Wan template missing expected node {e} — is wan_i2v_480.json the right export?")
        return False
    # Strengthen the negative prompt when we're suppressing something. For silent
    # FACE scenes: against mouth motion. For faceless ENVIRONMENT scenes: against
    # any person Wan might animate in. The negative CLIPTextEncode in the standard
    # i2v export is '129:94'; if the export differs, find any CLIPTextEncode that
    # isn't the positive node. Guarded so a missing/renamed node never breaks a
    # render — worst case the positive suffix alone still steers it.
    _neg_extra = ""
    if suppress_people:
        _neg_extra = WAN_NO_PEOPLE_NEG
    elif suppress_mouth:
        _neg_extra = WAN_SILENT_FACE_NEG
    if _neg_extra:
        neg_id = "129:94" if "129:94" in g else None
        if neg_id is None:
            for _nid, _node in g.items():
                if _nid == "129:93":
                    continue
                if isinstance(_node, dict) and _node.get("class_type") == "CLIPTextEncode":
                    neg_id = _nid
                    break
        if neg_id is not None:
            try:
                _cur = g[neg_id]["inputs"].get("text", "") or ""
                g[neg_id]["inputs"]["text"] = (_cur + ", " + _neg_extra).lstrip(", ")
            except Exception:
                pass  # never let negative-prompt tweaking break a render
    print(f"   [B] Wan i2v motion {WAN_WIDTH}x{WAN_HEIGHT} {wan_dur:.1f}s", end="", flush=True)
    # Wan needs ~15GB of the 16GB card; unload FLUX first so they never stack.
    purge_comfy_vram()
    time.sleep(3)
    pid = post_prompt(g)
    if not pid:
        print(" — submit rejected")
        return False
    try:
        ok, _ = wait_for_prompt(pid, timeout=1800)
    except TimeoutError:
        print(" — timed out")
        return False
    if not ok:
        print(" — Wan run failed")
        return False
    wan_mp4 = None
    for _ in range(10):
        found = sorted(
            glob.glob(os.path.join(COMFY_OUTPUT, "video", f"wanmove_{PREFIX_BASE}_scene_{sid}*.mp4")),
            key=os.path.getmtime, reverse=True)
        if found:
            wan_mp4 = found[0]
            break
        time.sleep(2)
    if not wan_mp4:
        print(" — output mp4 not found")
        return False
    try:
        shutil.copy2(wan_mp4, out_path)
    except Exception as e:
        print(f" — copy failed ({e})")
        return False
    print(f" OK {os.path.basename(out_path)}")
    return True

def main():
    import argparse
    global WIDTH, HEIGHT, TEXT_ONLY, STYLE, MOTION_ENABLED, MUSE_ENABLED, FLUX_TIMEOUT, RESTART_EVERY
    global WAN_WIDTH, WAN_HEIGHT, WAN_MAX_SECONDS
    ap = argparse.ArgumentParser(
        description="Stage 3: per-scene FLUX+PuLID -> MuseTalk generation.")
    ap.add_argument("--vertical", action="store_true",
                    help="Generate 9:16 vertical (768x1344) for YouTube Shorts "
                         "instead of the default 3:4 (768x1024).")
    ap.add_argument("--width", type=int, default=None,
                    help="Explicit generation width (overrides --vertical).")
    ap.add_argument("--height", type=int, default=None,
                    help="Explicit generation height (overrides --vertical).")
    # --- Render style: mutually exclusive. Default (no flag) = text. ---
    style_grp = ap.add_mutually_exclusive_group()
    style_grp.add_argument("--text", dest="style", action="store_const", const="text",
                    help="cons standard: stills only, no audio, timed by on-screen text.")
    style_grp.add_argument("--mouth", dest="style", action="store_const", const="mouth",
                    help="cons standard: stills + narration audio + MuseTalk dialogue lip-sync.")
    style_grp.add_argument("--move", dest="style", action="store_const", const="move",
                    help="move standard: Wan2.2 i2v motion for every scene + audio + subtitles.")
    style_grp.add_argument("--nocap", dest="style", action="store_const", const="nocap",
                    help="move standard: like --move but no subtitles (Stage 4).")
    ap.set_defaults(style="text")
    ap.add_argument("--motion-width", type=int, default=None,
                    help=f"Wan motion width (default {WAN_WIDTH}).")
    ap.add_argument("--motion-height", type=int, default=None,
                    help=f"Wan motion height (default {WAN_HEIGHT}).")
    ap.add_argument("--motion-seconds", type=float, default=None,
                    help=f"Wan duration cap seconds (default {WAN_MAX_SECONDS}).")
    ap.add_argument("--muse", action="store_true",
                    help="move/nocap: dialogue scenes use MuseTalk lip-sync (mouth synced, "
                         "static frame); narration keeps Wan motion.")
    ap.add_argument("--restart-every", type=int, default=None,
                    help="Kill+relaunch ComfyUI every N rendered scenes (default: 1 for "
                         "move/nocap, 0 for text/audio).")
    ap.add_argument("--debug", action="store_true",
                    help="Debug mode (Stage 4 burns scene numbers via VIDEO_DEBUG env).")
    args = ap.parse_args()
    STYLE = args.style
    TEXT_ONLY = (STYLE == "text")
    MOTION_ENABLED = STYLE in ("move", "nocap")
    MUSE_ENABLED = bool(getattr(args, "muse", False)) and MOTION_ENABLED
    if MOTION_ENABLED:
        FLUX_TIMEOUT = 1200      # Wan-adjacent FLUX runs slower even on fresh instances
        RESTART_EVERY = 1        # Wan poisons the next FLUX; restart per scene
    if args.motion_width is not None:
        WAN_WIDTH = args.motion_width
    if args.motion_height is not None:
        WAN_HEIGHT = args.motion_height
    if args.motion_seconds is not None:
        WAN_MAX_SECONDS = args.motion_seconds
    if args.restart_every is not None:
        RESTART_EVERY = max(0, args.restart_every)
    print(f"🎨 Style: {STYLE}" + (f"  (Wan {WAN_WIDTH}x{WAN_HEIGHT}, cap {WAN_MAX_SECONDS:.1f}s, "
          f"restart-every {RESTART_EVERY})" if MOTION_ENABLED else ""))
    if MOTION_ENABLED and not os.path.exists(WAN_TEMPLATE):
        print(f"⚠️  {STYLE} needs Wan but template missing: {WAN_TEMPLATE} — scenes will fall back to static.")

    # Resolve size: explicit --width/--height win, then --vertical, else default.
    if args.vertical:
        WIDTH, HEIGHT = 768, 1344
        # Keep Wan portrait too, else FLUX portrait feeds a landscape Wan (distorts).
        if args.motion_width is None and args.motion_height is None:
            WAN_WIDTH, WAN_HEIGHT = 272, 480
    if args.width is not None:
        WIDTH = args.width
    if args.height is not None:
        HEIGHT = args.height
    if MOTION_ENABLED:
        print(f"🖼️  FLUX still: {WIDTH}x{HEIGHT}  →  Wan motion: {WAN_WIDTH}x{WAN_HEIGHT}")
    else:
        print(f"🖼️  Generation size: {WIDTH}x{HEIGHT}")

    if not os.path.exists(SCENES_JSON):
        print(f"Missing scenes file: {SCENES_JSON}")
        sys.exit(1)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(SCENES_JSON, "r", encoding="utf-8") as f:
        scenes = json.load(f)
    print(f"\nProcessing {len(scenes)} scenes (FLUX+PuLID -> MuseTalk lip-sync)\n")
    _stage3_start = time.time()
    _scene_times = []            # (sid, seconds) for the end-of-stage summary
    _rendered_count = 0          # scenes actually rendered (not cached) — restart cadence
    _failed_scenes = []          # (sid, reason) — skipped so one bad scene can't end the run
    for idx, scene in enumerate(scenes, start=1):
        sid = scene.get("SCENE_ID", scene.get("scene_id", idx))
        out_video = os.path.join(OUT_DIR, output_name(sid))
        _fresh_all = os.environ.get("FRESH_ALL", "0") == "1"
        if os.path.exists(out_video) and not _fresh_all:
            print(f"OK Scene {sid}: cached, skipping")
            continue

        # move/nocap: Wan poisons the next scene's FLUX in the same ComfyUI
        # instance, so restart before each rendered scene (RESTART_EVERY=1).
        # text/audio: RESTART_EVERY=0 -> never fires (cons behaviour unchanged).
        if RESTART_EVERY and _rendered_count and _rendered_count % RESTART_EVERY == 0:
            restart_comfyui(reason=f"every {RESTART_EVERY} scenes")
        _scene_start = time.time()
        try:
            speaker = scene.get("SPEAKER", scene.get("speaker", "NARRATOR"))
            subject = scene.get("SUBJECT", scene.get("subject", "NONE"))
            prompt = scene.get("PROMPT", scene.get("prompt", "A person, portrait."))
            is_dialogue = ("dialogue" in str(scene.get("TYPE","")).lower()) or \
                          (str(speaker).strip().upper() not in ("NARRATOR","NONE",""))
            # Silent "breathing" scene: no audio, timed by its own Duration (or a
            # default). Overrides dialogue detection so it never lip-syncs.
            # The screenplay writes dialogue as `Type: Dialogue - <speaker>` (the
            # speaker is appended after a dash). Depending on how Stage 1 parses
            # that line, TYPE may arrive here as "Dialogue" or as the whole
            # "Dialogue - 差拨" string — so match on the FIRST token, not the whole
            # field, or every dialogue scene would silently lose its lip-sync.
            def _type_head(v):
                # 'Dialogue - 差拨' -> 'dialogue'; 'Silent' -> 'silent'
                return re.split(r"[\s\-:：]", str(v).strip().lower(), 1)[0]
            _type_head_str = _type_head(scene.get("TYPE", ""))
            is_silent = (_type_head_str == "silent") or (scene.get("SILENT") is True)
            if is_silent:
                is_dialogue = False
            # ---- Lip-sync gate (fixes "mouth moving but nobody's speaking") -----
            # `is_dialogue` above is deliberately loose: it fires whenever a scene
            # carries any named SPEAKER, which is right for face-lock composition
            # but WRONG for driving the mouth. A Narration/voiceover scene that
            # happens to name a subject would otherwise get lip-synced, so the
            # character silently mouths words on top of narration.
            #
            # MuseTalk should only ever fire on a scene the screenwriter typed as
            # an actual spoken line, i.e. an EXPLICIT `Type: Dialogue`. Merely
            # having a speaker name is not enough. This is the treat-the-root fix:
            # non-dialogue scenes never reach MuseTalk, so their mouths stay still.
            is_spoken_dialogue = (_type_head_str == "dialogue") and (not is_silent) and \
                                 (str(speaker).strip().upper() not in ("NARRATOR", "NONE", ""))
            _silent_dur = scene.get("DURATION")
            try:
                _silent_dur = float(_silent_dur) if _silent_dur else 4.0
            except (TypeError, ValueError):
                _silent_dur = 4.0

            # Characters present in this scene (from the screenplay's Characters: line).
            scene_chars = scene.get("CHARACTERS", [])
            char_ids, profile_text = profiles_for(scene_chars)

            # Inject every present character's fixed profile so they render correctly
            # (right ethnicity / age / wardrobe) even in narration / multi-char shots.
            if profile_text:
                prompt = f"{prompt}. Character references -> {profile_text}"

            # Art-style bias (VIDEO_STYLE env: realistic|cartoon, default realistic).
            # Classical-beauty descriptions drift to anime without a photoreal anchor.
            _art_scene = os.environ.get("VIDEO_STYLE", "realistic").strip().lower()
            if _art_scene != "cartoon":
                prompt = ("Cinematic photorealistic film still, 35mm photography, "
                          "real people, " + prompt +
                          ", ultra realistic skin texture, photorealistic, "
                          "not anime, not cartoon, not illustration")

            # Dialogue guard: MuseTalk lip-syncs exactly one face. If a dialogue scene
            # somehow lists more than one character, force the face down to the speaker
            # only — otherwise the multi-face branch below renders two faces into one
            # frame and MuseTalk can animate the wrong mouth. This never affects
            # narration (which keeps multi-char composition) and is a no-op when the
            # dialogue scene already lists just the speaker.
            if is_dialogue and len(char_ids) > 1:
                _spk_id, _ = resolve_char(speaker)
                if _spk_id:
                    if _spk_id in char_ids:
                        char_ids = [_spk_id]
                    else:
                        char_ids = [_spk_id]
                    print(f"   ↳ dialogue scene: locking to speaker '{_spk_id}' only "
                          f"(dropped extra faces to protect lip-sync)")

            # Face-lock strategy:
            #   1 known char  -> single PuLID (and may lip-sync if dialogue)
            #   2+ known chars -> multi PuLID with regional attn_mask (no lip-sync)
            #   0 known chars  -> plain FLUX from prompt
            target = char_ids[0] if len(char_ids) == 1 else None
            multi_targets = char_ids if len(char_ids) >= 2 else []
            # Align region order with the Visual's actual left->right placement so each
            # reference locks onto the correct band (fixes mislock when the Characters:
            # line and the Visual disagree on who is on the left).
            if multi_targets:
                multi_targets = order_by_visual_position(multi_targets, prompt)
            audio_file = audio_name(sid)
            audio_path = os.path.join(AUDIO_DIR, audio_file)
            # Silent scenes have no audio by design; don't treat that as an error.
            if not TEXT_ONLY and not is_silent and not os.path.exists(audio_path):
                print(f"Missing audio: {audio_path}")
                sys.exit(1)
            if is_silent:
                audio_path = None
            if multi_targets:
                # Multi-character scene: lock each present character to a screen region
                # via regional attn_mask. No lip-sync (still composition).
                portrait_names = []
                missing = False
                for t in multi_targets:
                    pr = char_portrait(t)
                    if not pr:
                        _pid, _prof = resolve_char(t)
                        pr = generate_character_portrait(t, _prof if _prof else prompt, f"{sid}_{t}")
                        if pr:
                            purge_comfy_vram()
                    if not pr:
                        print(f"   ⚠️  No portrait for '{t}' in multi-scene; falling back to plain FLUX")
                        missing = True
                        break
                    portrait_names.append(upload_to_comfy(pr))
                if missing or not portrait_names:
                    print(f"Scene {sid}/{len(scenes)} [MULTI->plain]: {prompt[:48]}...")
                    print(f"   [A] FLUX (plain fallback) generating scene", end="", flush=True)
                    flux_png = run_plain_flux(prompt, sid * 444, sid)
                else:
                    names = ", ".join(multi_targets)
                    print(f"Scene {sid}/{len(scenes)} [MULTI: {names}]: {prompt[:40]}...")
                    print(f"   [A] FLUX+PuLID multi ({len(portrait_names)} faces, regional mask) generating", end="", flush=True)
                    flux_png = run_flux_multi_phase(prompt, sid * 444, portrait_names, sid)
            elif target is None:
                # No known character in this scene (pure scenery / atmosphere, or an
                # unresolved name). Plain FLUX from the PROMPT — nothing to face-lock.
                # This scene is declared faceless, so re-roll the seed until FLUX
                # stops hallucinating a person (it's deterministic per seed).
                print(f"Scene {sid}/{len(scenes)} [SCENIC]: {prompt[:55]}...")
                print(f"   [A] FLUX (plain, no known character) generating scene", end="", flush=True)
                flux_png, _scenic_face_remains = run_plain_flux_faceless(prompt, sid)
            else:
                # Exactly one known character (narration OR dialogue): single PuLID so
                # the real character face is locked. Lip-sync is decided separately
                # below (NARRATOR -> static, dialogue -> MuseTalk), so a narration
                # scene still gets the locked face but no mouth animation.
                portrait_ref = char_portrait(target)
                if not portrait_ref:
                    print(f"   🆕 No portrait for '{target}' — generating from character profile", end="", flush=True)
                    _pid, _prof = resolve_char(target)
                    _portrait_prompt = _prof if _prof else prompt
                    portrait_ref = generate_character_portrait(target, _portrait_prompt, sid)
                    if portrait_ref:
                        print(f" OK -> {os.path.basename(portrait_ref)}")
                        purge_comfy_vram()
                    else:
                        # No portrait and couldn't make one: for a narration scene fall
                        # back to plain FLUX rather than stamping an arbitrary face.
                        if speaker.strip().upper() == "NARRATOR":
                            print(f"\n   ⚠️  No portrait for '{target}' — narration falls back to plain FLUX")
                            print(f"Scene {sid}/{len(scenes)} [NARRATOR->plain]: {prompt[:48]}...")
                            print(f"   [A] FLUX (plain fallback) generating scene", end="", flush=True)
                            flux_png = run_plain_flux(prompt, sid * 444, sid)
                            if not flux_png:
                                print(f"\n   FLUX failed - skipping scene {sid}")
                                continue
                            print(f" OK {os.path.basename(flux_png)}")
                            purge_comfy_vram()
                            print(f"   [B] NARRATOR voiceover - no lip-sync, static visual")
                            fallback_static(flux_png, audio_path, out_video)
                            print(f"   saved {output_name(sid)} (narration)")
                            continue
                        # Dialogue with no portrait: last-resort use any available face.
                        print(f"\n   ⚠️  Could not generate portrait — trying any available")
                        any_png = sorted(glob.glob(os.path.join(CHAR_DIR, "*.png")))
                        if any_png:
                            portrait_ref = any_png[0]
                        else:
                            print(f"   ❌ No portraits at all in {CHAR_DIR}")
                            sys.exit(1)
                tag = "NARRATOR+face" if speaker.strip().upper() == "NARRATOR" else target
                print(f"Scene {sid}/{len(scenes)} [{tag}]: {prompt[:55]}...")
                ref_name = upload_to_comfy(portrait_ref)
                print(f"   [A] FLUX+PuLID generating portrait", end="", flush=True)
                flux_png = run_flux_phase(prompt, sid * 444, ref_name, sid)
            if not flux_png:
                print(f"\n   FLUX failed - skipping scene {sid}")
                continue
            print(f" OK {os.path.basename(flux_png)}")
            purge_comfy_vram()

            # Text-only mode: no audio, no lip-sync. Save the FLUX still as the PNG
            # that Stage 4 reads, then move on. Stage 4 times the scene by its text.
            if TEXT_ONLY:
                png_out = os.path.join(OUT_DIR, f"{PREFIX_BASE}_scene_{sid}_output.png")
                shutil.copy2(flux_png, png_out)
                print(f"   [B] text mode - static still, no audio/lip-sync")
                print(f"   saved {os.path.basename(png_out)}")
                continue

            # move/nocap: animate scenes via Wan i2v (body moves, mouth not synced).
            # With --muse, DIALOGUE scenes instead fall through to the MuseTalk path
            # below (static frame, mouth precisely lip-synced), while NARRATION still
            # uses Wan motion. Both run on the current backend (8189 has mmpose now).
            #
            # A scene "has a face" if the screenplay declared one OR FLUX rendered
            # one anyway (it hallucinates people into environment shots). Either way
            # Wan must not animate it, so we detect on the actual frame as a safety
            # net. Computed once here and reused by both motion branches below.
            _has_face = (len(char_ids) > 0) or frame_has_face(flux_png)
            if MOTION_ENABLED:
                # Silent breathing shot: Wan motion, no audio, timed by Duration.
                if is_silent:
                    # A silent scene that shows a FACE cannot use Wan: prompt-level
                    # mouth suppression doesn't reliably hold (verified — Wan still
                    # animates lips/jaw), so a silent character ends up mouthing or
                    # "gasping". Render those as a static still instead: the frame
                    # can't move, so the mouth is guaranteed still. We trade the
                    # ambient motion on these shots for correctness.
                    #
                    # Pure ENVIRONMENT silent scenes (no face) keep full Wan motion —
                    # that's the whole point of the 空镜 breathing shots, and with no
                    # face there's nothing to mouth.
                    if _has_face:
                        print(f"   [B] silent face scene - static still "
                              f"(no Wan; guarantees mouth stays still)")
                        fallback_static(flux_png, None, out_video, duration=_silent_dur)
                        print(f"   saved {output_name(sid)} (silent static face, {_silent_dur:.1f}s)")
                        purge_comfy_vram()
                        continue
                    _ok = False
                    for _attempt in range(1, 4):
                        if wan_motion(flux_png, None, out_video, prompt, sid,
                                      duration=_silent_dur, suppress_people=True):
                            print(f"   saved {output_name(sid)} (silent Wan motion, {_silent_dur:.1f}s)")
                            purge_comfy_vram()
                            _ok = True
                            break
                        if _attempt < 3:
                            print(f"\n   ⚠️  Wan failed (OOM?) — restarting ComfyUI, "
                                  f"retry {_attempt + 1}/3...")
                            restart_comfyui(reason="retry after Wan failure (silent)")
                    if _ok:
                        continue
                    print(f"\n   Wan failed after 3 tries — static fallback (silent)")
                    fallback_static(flux_png, None, out_video, duration=_silent_dur)
                    print(f"   saved {output_name(sid)} (silent static)")
                    purge_comfy_vram()
                    continue
                # Only an EXPLICIT Type: Dialogue drives the mouth. Narration and
                # any other type keep Wan motion with the lips left alone — EXCEPT
                # when the shot shows a face. Wan animates a face's mouth even with
                # no audio (same root cause as the silent-face case), so a narration
                # close-up would mouth over the voiceover. Face present -> static
                # still (guaranteed still mouth); faceless narration -> Wan motion.
                _use_musetalk = MUSE_ENABLED and is_spoken_dialogue
                if not _use_musetalk:
                    if not is_spoken_dialogue and _has_face:
                        print(f"   [B] narration face scene - static still "
                              f"(no Wan; guarantees mouth stays still)")
                        fallback_static(flux_png, audio_path, out_video)
                        print(f"   saved {output_name(sid)} (narration static face)")
                        purge_comfy_vram()
                        continue
                    _ok = False
                    for _attempt in range(1, 4):   # up to 3 tries; OOM is transient
                        if wan_motion(flux_png, audio_path, out_video, prompt, sid,
                                      suppress_people=True):
                            print(f"   saved {output_name(sid)} (Wan motion)")
                            purge_comfy_vram()
                            _ok = True
                            break
                        if _attempt < 3:
                            print(f"\n   ⚠️  Wan failed (OOM?) — restarting ComfyUI, "
                                  f"retry {_attempt + 1}/3...")
                            restart_comfyui(reason="retry after Wan failure")
                    if _ok:
                        continue
                    print(f"\n   Wan failed after 3 tries — static fallback")
                    fallback_static(flux_png, audio_path, out_video)
                    print(f"   saved {output_name(sid)} (static fallback)")
                    purge_comfy_vram()
                    continue
                # else: --muse dialogue -> fall through to MuseTalk lip-sync below
                print(f"   [muse] dialogue scene -> MuseTalk lip-sync")

            # Voiceover scenes show the visual with no lip-sync. This covers plain
            # NARRATOR scenes AND any scene that isn't an explicit Type: Dialogue
            # (e.g. a Narration scene that names a subject) — those must not drive
            # the mouth, or the character silently mouths words over the narration.
            if not is_spoken_dialogue:
                _why = "NARRATOR" if speaker.strip().upper() == "NARRATOR" else "non-dialogue"
                print(f"   [B] {_why} voiceover - no lip-sync, static visual")
                fallback_static(flux_png, audio_path, out_video)
                print(f"   saved {output_name(sid)} (narration)")
                continue

            # Trim trailing silence for the DRIVING audio only, so the mouth stops
            # when the words stop. The viewer still hears the original scene audio
            # (muxed back by the compositor); this only bounds the lip motion.
            lipsync_audio = trim_trailing_silence(audio_path)
            duration = get_audio_duration(lipsync_audio)
            src_video = os.path.join(OUT_DIR, f"{PREFIX_BASE}_scene_{sid}_src.mp4")
            make_source_video(flux_png, duration, src_video)
            # MuseTalk can OOM at model-load on 16GB; OOM is transient, so retry up
            # to 3 times with a full ComfyUI restart between tries (fresh VRAM) —
            # exactly what a manual re-run does. Static fallback only if all fail.
            result = None
            tries = 3 if audio_readable(audio_path) else 0
            if tries == 0:
                print(f"\n   ❌ Scene {sid}: audio track is unreadable "
                      f"({os.path.basename(audio_path)}) — skipping MuseTalk.")
                print(f"      Delete it and re-run Stage 2 to regenerate that line.")
            for _attempt in range(1, tries + 1):
                print(f"   [B] MuseTalk lip-syncing", end="", flush=True)
                result = run_musetalk_phase(src_video, lipsync_audio, sid)
                if result:
                    break
                if _attempt < tries:
                    print(f"\n   ⚠️  MuseTalk failed (OOM?) — restarting ComfyUI, "
                          f"retry {_attempt + 1}/{tries}...")
                    restart_comfyui(reason="retry after MuseTalk failure")
            if result:
                shutil.copy2(result, out_video)
                print(f" OK {output_name(sid)}")
            else:
                if tries:
                    print(f"\n   MuseTalk failed after {tries} tries - static fallback")
                try:
                    fallback_static(flux_png, audio_path, out_video)
                    print(f"   saved {output_name(sid)} (static)")
                except Exception as e:
                    print(f"   ❌ Scene {sid}: {e}")
                    print(f"      Scene {sid} has no render; the film will be "
                          f"assembled without it.")
            purge_comfy_vram()
        except KeyboardInterrupt:
            raise
        except TimeoutError as e:
            # A prompt that never came back. The next scene gets a fresh ComfyUI
            # (restart_comfyui below / RESTART_EVERY), so one wedged generation
            # should cost one scene, not the whole run.
            _failed_scenes.append((sid, f"timed out: {e}"))
            print(f"\n   ❌ Scene {sid}: generation timed out — skipping this scene.")
            print(f"      The remaining scenes will still render.")
        except Exception as e:
            _failed_scenes.append((sid, str(e)))
            print(f"\n   ❌ Scene {sid}: {type(e).__name__}: {e}")
            print(f"      Skipping this scene; the remaining scenes will still render.")
        finally:
            _elapsed = time.time() - _scene_start
            _scene_times.append((sid, _elapsed))
            _rendered_count += 1
            _m, _s = divmod(int(_elapsed), 60)
            print(f"   ⏱️  Scene {sid} took {_m}m{_s:02d}s")

    # ---- Optional title-card background image (plain FLUX, no face) ------
    if os.path.exists(TITLE_JSON):
        try:
            tj = json.load(open(TITLE_JSON, encoding="utf-8"))
            tprompt = tj.get("image_prompt", "").strip()
            title_png = os.path.join(OUT_DIR, "title_bg.png")
            if tprompt and not os.path.exists(title_png):
                # After Wan scenes the ComfyUI instance is polluted and a plain
                # FLUX run crawls (observed 20min). Restart once for a clean run.
                if MOTION_ENABLED:
                    restart_comfyui(reason="before title image")
                print("\n🎬 Title image: generating background via plain FLUX")
                _t0 = time.time()
                flux_png = run_plain_flux(tprompt, 777777, "title")
                if flux_png and os.path.exists(flux_png):
                    import shutil as _sh
                    _sh.copy(flux_png, title_png)
                    _tm, _ts = divmod(int(time.time() - _t0), 60)
                    print(f"   saved {title_png} ({_tm}m{_ts:02d}s)")
        except Exception as e:
            print(f"   ⚠️  Title image generation skipped: {e}")

    # ---- Timing summary ----
    _total = time.time() - _stage3_start
    if _scene_times:
        print("\n──────── Stage 3 timing ────────")
        for _sid, _sec in _scene_times:
            _m, _s = divmod(int(_sec), 60)
            print(f"   Scene {_sid:>3}: {_m}m{_s:02d}s")
        _slow_sid, _slow_sec = max(_scene_times, key=lambda t: t[1])
        _sm, _ss = divmod(int(_slow_sec), 60)
        print(f"   slowest: Scene {_slow_sid} ({_sm}m{_ss:02d}s)")
    _tm, _ts = divmod(int(_total), 60)
    print(f"   Stage 3 total: {_tm}m{_ts:02d}s ({len(_scene_times)} rendered)")
    if _failed_scenes:
        print(f"\n⚠️  {len(_failed_scenes)} scene(s) were skipped and have no render:")
        for _sid, _why in _failed_scenes:
            print(f"   Scene {_sid}: {_why}")
        print("   The film will be assembled without them. Re-run with "
              f"--only-scenes {','.join(str(s) for s, _ in _failed_scenes)} to retry just these.")
    print(f"\nStage 3 complete.")

if __name__ == "__main__":
    main()
