#!/usr/bin/env python3
"""
tensorart_portrait.py
---------------------
Generate a single canonical character portrait on Tensor.Art (TAMS REST API)
and download it to disk. Designed as a drop-in source for video.cons's
`generate_character_portrait` step: produce ONE high-quality reference face per
character, then let local PuLID lock that face across all scenes.

Auth: Bearer token (simple). Get your token + appId at https://tams.tensor.art
Model: pick a checkpoint on tensor.art and copy its model id into TA_MODEL_ID.

Env vars:
  TA_TOKEN      - your TAMS Bearer token (required)
  TA_MODEL_ID   - sd_model checkpoint id, e.g. "600423083519508503" (required)
  TA_BASE       - API base (default https://ap-east-1.tensorart.cloud)
  TA_WIDTH/TA_HEIGHT - portrait size (default 1024x1024)
  TA_STEPS      - diffusion steps (default 30)
  TA_CFG        - cfg scale (default 7)

Standalone test:
  TA_TOKEN=xxx TA_MODEL_ID=yyy python3 tensorart_portrait.py \
      "Han Chinese man, age 22, heroic, topknot, indigo robe" out/hufei.png
"""
import os
import sys
import time
import json
import hashlib
import urllib.request
import urllib.error

TA_BASE     = os.environ.get("TA_BASE", "https://ap-east-1.tensorart.cloud")
TA_TOKEN    = os.environ.get("TA_TOKEN", "")
TA_MODEL_ID = os.environ.get("TA_MODEL_ID", "")
TA_WIDTH    = int(os.environ.get("TA_WIDTH", "1024"))
TA_HEIGHT   = int(os.environ.get("TA_HEIGHT", "1024"))
TA_STEPS    = int(os.environ.get("TA_STEPS", "30"))
TA_CFG      = float(os.environ.get("TA_CFG", "7"))

# Tuning knobs for the polling loop.
POLL_INTERVAL = 3      # seconds between status checks
POLL_TIMEOUT  = 300    # give up after this many seconds


def _req(method, path, body=None):
    """Minimal JSON request helper against the TAMS API with Bearer auth."""
    url = f"{TA_BASE}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    req.add_header("Accept", "application/json")
    req.add_header("Authorization", f"Bearer {TA_TOKEN}")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "ignore")
        raise RuntimeError(f"TAMS HTTP {e.code}: {detail}") from None


def _new_request_id():
    # Per TAMS docs: md5 of current timestamp, hex. Add pid for uniqueness in
    # case two portraits are kicked off within the same second.
    raw = f"{int(time.time()*1000)}-{os.getpid()}"
    return hashlib.md5(raw.encode()).hexdigest()


def submit_job(prompt, seed=-1):
    """Submit a text-to-image job; return the job id."""
    body = {
        "request_id": _new_request_id(),
        "stages": [
            {"type": "INPUT_INITIALIZE",
             "inputInitialize": {"seed": seed, "count": 1}},
            {"type": "DIFFUSION",
             "diffusion": {
                 "width": TA_WIDTH,
                 "height": TA_HEIGHT,
                 "prompts": [{"text": prompt}],
                 "steps": TA_STEPS,
                 "sd_model": TA_MODEL_ID,
                 "clip_skip": 2,
                 "cfg_scale": TA_CFG,
             }},
        ],
    }
    resp = _req("POST", "/v1/jobs", body)
    # Response shape: {"job": {"id": "...", "status": "..."}} (defensive extract)
    job = resp.get("job", resp)
    job_id = job.get("id") or job.get("jobId")
    if not job_id:
        raise RuntimeError(f"No job id in response: {resp}")
    return job_id


def poll_job(job_id):
    """Poll until SUCCESS/FAILED or timeout. Return the first image URL."""
    deadline = time.time() + POLL_TIMEOUT
    while time.time() < deadline:
        resp = _req("GET", f"/v1/jobs/{job_id}")
        job = resp.get("job", resp)
        status = (job.get("status") or "").upper()
        if status in ("SUCCESS", "SUCCEED", "SUCCEEDED", "COMPLETED"):
            # Images live under successInfo.images[].url (defensive across shapes)
            info = job.get("successInfo") or job.get("result") or {}
            images = info.get("images") or job.get("images") or []
            if images:
                first = images[0]
                return first.get("url") or first.get("imageUrl")
            raise RuntimeError(f"Job succeeded but no image url: {job}")
        if status in ("FAILED", "ERROR", "CANCELLED"):
            raise RuntimeError(f"Job {job_id} failed: {job}")
        time.sleep(POLL_INTERVAL)
    raise RuntimeError(f"Job {job_id} timed out after {POLL_TIMEOUT}s")


def download(url, dest):
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as r:
        data = r.read()
    with open(dest, "wb") as f:
        f.write(data)
    return dest


def generate_portrait_tensorart(prompt, dest, seed=-1):
    """
    High-level: prompt -> finished PNG on disk at `dest`.
    Returns dest on success, or None on any failure (so callers can fall back
    to local FLUX without crashing the pipeline).
    """
    if not TA_TOKEN or not TA_MODEL_ID:
        print("   ⚠️  TA_TOKEN / TA_MODEL_ID not set — skipping Tensor.Art.")
        return None
    # Bias toward a clean, front-facing reference face for good PuLID locking.
    portrait_prompt = (
        f"{prompt}. Clear front-facing portrait, single person, face clearly "
        f"visible, looking at camera, neutral background, sharp focus, "
        f"photorealistic, high detail."
    )
    try:
        print("   🌐 Tensor.Art: submitting portrait job...", flush=True)
        job_id = submit_job(portrait_prompt, seed=seed)
        print(f"   ⏳ Tensor.Art: job {job_id} queued, polling...", flush=True)
        img_url = poll_job(job_id)
        download(img_url, dest)
        print(f"   ✅ Tensor.Art: saved {dest}", flush=True)
        return dest
    except Exception as e:
        print(f"   ⚠️  Tensor.Art failed ({e}); will fall back to local FLUX.")
        return None


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: tensorart_portrait.py <prompt> <output.png>")
        sys.exit(1)
    out = generate_portrait_tensorart(sys.argv[1], sys.argv[2])
    sys.exit(0 if out else 1)
