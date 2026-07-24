#!/usr/bin/env python3
"""
comfy_utils.py — shared ComfyUI lifecycle management for the video pipeline.

Extracted verbatim (behaviour-preserving) from make_video.py so that every
entry point — make_video.py, p2v.py, gen_portraits.py — uses ONE implementation
for starting/stopping ComfyUI and waiting for its custom nodes to register.

Design notes carried over from make_video.py:
  * 16GB GPU, no sudo. ComfyUI is killed by port (fuser -k 8188/tcp) to free
    VRAM for Ollama; started only right before it's needed.
  * "Reachable" is NOT enough: we wait until the required custom nodes
    (GGUF/PuLID/MuseTalk depending on caller) are actually registered, because
    generating before PuLID has loaded is a known cause of face drift.
  * ensure_comfy_running(required_nodes=...) lets each caller wait only for the
    nodes it actually uses. Portrait generation (FLUX + PuLID) does NOT need
    MuseTalk, so it shouldn't pay the extra load-wait for it.
"""
import os
import sys
import time
import json
import subprocess
import urllib.request

# ---- paths / config (kept identical to make_video.py) ----
# Backend selectable via env (make_video sets these per render style):
#   text/audio -> 8188 + system python (cons standard; MuseTalk needs mmpose here)
#   move/nocap -> 8189 + ComfyUI_move venv (fp8-scaled Wan models load ONLY here)
# Defaults = cons standard, so p2v.py / gen_portraits.py behave exactly as before.
COMFY_PYTHON = os.environ.get("COMFY_PYTHON", "/usr/bin/python3")
COMFY_DIR    = os.path.expanduser(os.environ.get("COMFY_DIR", "~/softspace/ai/ComfyUI"))
COMFY_URL    = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
COMFY_PORT   = COMFY_URL.rsplit(":", 1)[-1]
COMFY_BOOT_TIMEOUT = 300                                # full node load can take ~2 min

# Full set used by the main render pipeline (make_video.py Stage 3).
FULL_NODES     = ["UnetLoaderGGUF", "PulidFluxModelLoader", "MuseTalk"]
# Portrait generation only needs FLUX(GGUF) + PuLID — no talking-head driver.
PORTRAIT_NODES = ["UnetLoaderGGUF", "PulidFluxModelLoader"]


def comfy_port_open():
    try:
        urllib.request.urlopen(f"{COMFY_URL}/system_stats", timeout=4)
        return True
    except Exception:
        return False


def comfy_nodes_loaded(required_nodes):
    """True once ComfyUI is reachable AND every required custom node is registered."""
    try:
        with urllib.request.urlopen(f"{COMFY_URL}/object_info", timeout=10) as r:
            nodes = json.loads(r.read())
        return all(n in nodes for n in required_nodes)
    except Exception:
        return False


def _gpu_used_mb():
    """Return GPU memory used in MB via nvidia-smi, or None if unavailable."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            timeout=5,
        ).decode().strip().splitlines()
        return int(out[0])
    except Exception:
        return None


def _ram_available_mb():
    """Return available system RAM in MB from /proc/meminfo, or None."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    return None


def wait_for_resources_to_settle(gpu_below_mb=2000, ram_above_mb=4000, timeout=90):
    """Block until the GPU has drained and system RAM has recovered.

    After a SIGKILL, CUDA VRAM and CPU-side model RAM are freed with a delay.
    Starting the next ComfyUI instance before that happens stacks peak memory
    and can OOM the machine — the exact failure mode when long+short run back
    to back. We poll until used-VRAM drops below gpu_below_mb AND available-RAM
    rises above ram_above_mb (whichever metrics are readable), or timeout.
    """
    start = time.time()
    while time.time() - start < timeout:
        gpu = _gpu_used_mb()
        ram = _ram_available_mb()
        gpu_ok = (gpu is None) or (gpu < gpu_below_mb)
        ram_ok = (ram is None) or (ram > ram_above_mb)
        if gpu_ok and ram_ok:
            print(f"   ✅ resources settled (GPU used={gpu}MB, RAM avail={ram}MB)")
            return
        print(f"   ⏳ waiting for memory to settle (GPU used={gpu}MB, RAM avail={ram}MB)...")
        time.sleep(3)
    print(f"   ⚠️  resources did not fully settle within {timeout}s "
          f"(GPU used={_gpu_used_mb()}MB, RAM avail={_ram_available_mb()}MB); continuing.")


def kill_comfyui(wait_settle=True):
    """Free VRAM by stopping ComfyUI (by port, no sudo).

    With wait_settle=True (default), also blocks until VRAM/RAM have actually
    recovered, so the next stage doesn't start on top of not-yet-freed memory.
    """
    if comfy_port_open():
        print(f"🧹 Clearing VRAM: stopping ComfyUI (port {COMFY_PORT})...")
        os.system(f"fuser -k -9 {COMFY_PORT}/tcp >/dev/null 2>&1")
        for _ in range(40):
            if not comfy_port_open():
                break
            time.sleep(1)
        time.sleep(2)
        if wait_settle:
            wait_for_resources_to_settle()
    else:
        print("🧹 VRAM check: ComfyUI already offline.")



def ensure_comfy_running(required_nodes=FULL_NODES, boot_timeout=COMFY_BOOT_TIMEOUT):
    """Start ComfyUI if needed and block until required_nodes are registered.

    If the port is open but the required nodes are NOT all present, the instance
    is treated as stale/partial and restarted clean (same policy as make_video).
    """
    if comfy_nodes_loaded(required_nodes):
        print("✅ ComfyUI already running and required nodes loaded.")
        return

    if comfy_port_open():
        # Port open but nodes not (all) registered -> stale/partial; restart clean.
        kill_comfyui()

    main_py = os.path.join(COMFY_DIR, "main.py")
    if not os.path.exists(main_py):
        print(f"❌ ComfyUI not found at {COMFY_DIR} (expected {main_py}).")
        sys.exit(1)

    print("🟡 Starting ComfyUI in the background...")
    log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "comfyui_autostart.log")
    # Append, don't truncate: with RESTART_EVERY=1 this file is reopened once per
    # scene, so "w" means every restart erases the log of the run that just
    # failed — exactly when it's needed. Mark each boot so sessions stay legible.
    # Rotate once it gets large, since 125 restarts a run would otherwise grow it
    # without bound.
    try:
        if os.path.exists(log_path) and os.path.getsize(log_path) > 50 * 1024 * 1024:
            os.replace(log_path, log_path + ".1")
    except Exception:
        pass
    log = open(log_path, "a")
    log.write(f"\n{'='*70}\n=== ComfyUI start {time.strftime('%Y-%m-%d %H:%M:%S')} "
              f"(port {COMFY_PORT})\n{'='*70}\n")
    log.flush()
    subprocess.Popen(
        [COMFY_PYTHON, "main.py", "--listen", "127.0.0.1", "--port", COMFY_PORT, "--lowvram"],
        cwd=COMFY_DIR, stdout=log, stderr=subprocess.STDOUT, preexec_fn=os.setsid,
    )

    print("⏳ Waiting for ComfyUI to fully load required nodes", end="", flush=True)
    start = time.time()
    while time.time() - start < boot_timeout:
        if comfy_nodes_loaded(required_nodes):
            print(f"\n✅ ComfyUI fully loaded ({int(time.time()-start)}s).")
            return
        print(".", end="", flush=True)
        time.sleep(5)
    print(f"\n❌ ComfyUI did not fully load within {boot_timeout}s. Check {log_path}.")
    sys.exit(1)
