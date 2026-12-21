"""Detect GPUs, Ollama and installed models, pick model tiers, and write the router config.

Usage:
  python setup.py              detect and write config (backs up an existing one), print a summary
  python setup.py --show       print the current config summary without changing anything
  python setup.py --dry-run    detect and print what would be written
  python setup.py --shortcut   (Windows) also put an "Unload local models" shortcut on the Desktop
  python setup.py --speed      speed-first layout (small models per GPU) instead of the default quality-first
Quality-first (default): every call goes to the best-scoring installed model for that kind of work, using the
measured scores in server/model_scores.json (models not measured get an estimate from their size).
Never downloads models or changes system settings; it only prints recommendations.
"""
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from llmhome import IS_WIN, config_path, hidden_flags, home, load_config  # noqa: E402

MAIN_PORT = 11434
LANE_PORT_BASE = 11435
GB = 1024 ** 3
RESERVE_GB = 1.5      # VRAM left for the desktop / other apps on each card
OVERHEAD = 1.35       # model file size -> VRAM with KV cache at the router's context sizes
TIER_TARGET_B = {"fast": 4.0, "standard": 9.0}
TIER_BAND_B = {"fast": (1.5, 6.5), "standard": (6.5, 16.0)}
SUGGESTED_PULLS = {"fast": "qwen3.5:4b", "standard": "qwen3.5:9b"}
SCORES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server", "model_scores.json")
COMFY_URL = "http://127.0.0.1:8188"
COMFY_GPU = 0          # ComfyUI uses the first CUDA device unless told otherwise
QUALITY_PULLS = [(24, "qwen3.8:27b"), (12, "qwen3.5:9b"), (0, "qwen3.5:4b")]  # (min total VRAM GB, model)

TASK_TIERS = {
    "classify": "fast", "extract": "fast", "format": "fast", "tag": "fast", "image_triage": "fast",
    "summarize": "standard", "draft": "standard", "explain": "standard", "translate": "standard",
    "transform": "standard", "code": "standard", "docs": "standard", "commit_message": "standard",
    "describe": "standard", "ocr": "standard",
    "reason": "heavy", "review": "heavy", "analyze": "heavy", "plan": "heavy",
}


# ---------------------------------------------------------------- detection
def http(path, body=None, timeout=10):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{MAIN_PORT}{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def find_ollama():
    exe = shutil.which("ollama")
    if not exe and IS_WIN:
        cand = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Ollama", "ollama.exe")
        exe = cand if os.path.isfile(cand) else None
    if not exe and sys.platform == "darwin":
        cand = "/Applications/Ollama.app/Contents/Resources/ollama"
        exe = cand if os.path.isfile(cand) else None
    return exe


def ollama_up():
    try:
        return http("/api/version", timeout=2).get("version")
    except Exception:
        return None


def start_ollama(exe):
    """Start Ollama the way the user normally would (tray app on Windows), then wait for it."""
    app = os.path.join(os.path.dirname(exe), "ollama app.exe") if IS_WIN else None
    if app and os.path.isfile(app):
        subprocess.Popen([app], **hidden_flags())
    else:
        subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         stdin=subprocess.DEVNULL, start_new_session=not IS_WIN, **hidden_flags())
    for _ in range(40):
        if ollama_up():
            return True
        time.sleep(0.5)
    return False


def user_env(name):
    """A variable from this process, or (Windows) the user/system environment the tray Ollama reads."""
    if os.environ.get(name):
        return os.environ[name]
    if IS_WIN:
        try:
            import winreg
            for root, key in ((winreg.HKEY_CURRENT_USER, r"Environment"),
                              (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")):
                try:
                    with winreg.OpenKey(root, key) as k:
                        return str(winreg.QueryValueEx(k, name)[0])
                except OSError:
                    pass
        except ImportError:
            pass
    return None


def models_dir():
    """Where the user's Ollama keeps models, so the per-GPU instances see the same library."""
    if os.environ.get("OLLAMA_MODELS"):
        return os.environ["OLLAMA_MODELS"]
    if IS_WIN:
        try:
            import winreg
            for root, key in ((winreg.HKEY_CURRENT_USER, r"Environment"),
                              (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")):
                try:
                    with winreg.OpenKey(root, key) as k:
                        return winreg.QueryValueEx(k, "OLLAMA_MODELS")[0]
                except OSError:
                    pass
        except ImportError:
            pass
        # The tray app can store a custom location in its own settings; its server log records it.
        logs = sorted(glob.glob(os.path.join(os.environ.get("LOCALAPPDATA", ""), "Ollama", "server*.log")),
                      key=os.path.getmtime, reverse=True)
        for lp in logs:
            try:
                text = open(lp, encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            m = re.findall(r"OLLAMA_MODELS:(.*?) OLLAMA_", text)
            if m and m[-1].strip():
                return m[-1].strip().replace("\\\\", "\\")
    return None  # Ollama's default location; child instances find it on their own


def detect_gpus():
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        out = subprocess.run([smi, "--query-gpu=index,name,memory.total,pci.bus_id", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15, **hidden_flags()).stdout
    except Exception:
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            gpus.append({"index": int(parts[0]), "name": parts[1].replace("NVIDIA GeForce ", ""),
                         "vram_gb": round(int(parts[2]) / 1024, 1)})
    return gpus


def parse_params_b(s):
    m = re.match(r"([\d.]+)\s*([BMK])", (s or "").upper())
    if not m:
        return None
    v = float(m.group(1))
    return v if m.group(2) == "B" else v / 1000 if m.group(2) == "M" else v / 1e6


def detect_models():
    out = []
    for m in http("/api/tags").get("models", []):
        name = m["name"]
        try:
            info = http("/api/show", {"model": name}, timeout=20)
        except Exception:
            continue
        caps = info.get("capabilities") or []
        if caps and "completion" not in caps:
            continue  # embedding-only etc.
        params = parse_params_b((info.get("details") or {}).get("parameter_size")) \
            or parse_params_b((m.get("details") or {}).get("parameter_size"))
        if not params:
            params = m.get("size", 0) / GB * 1.7  # rough guess from Q4 file size
        out.append({"name": name, "params_b": round(params, 1), "size_gb": round(m.get("size", 0) / GB, 2),
                    "vision": "vision" in caps, "modified": m.get("modified_at", "")})
    return out


# ---------------------------------------------------------------- quality registry
def known_scores():
    try:
        with open(SCORES_PATH, encoding="utf-8") as f:
            d = json.load(f)["models"]
    except Exception:
        return {}
    out = {}
    for n, v in d.items():
        out[n] = v
        out[n[:-7] if n.endswith(":latest") else n + ":latest"] = v
    return out


def estimated_scores(m):
    """Unmeasured model: assume quality grows with size (a rough prior; measured models always win ties)."""
    q = round(min(0.95, 0.70 + 0.01 * m["params_b"]), 3)
    sc = {k: q for k in ("extract", "comprehension", "code", "reasoning", "overall")}
    sc["vision"] = q if m["vision"] else 0.0
    return sc


def registry(gpus, models):
    """Every installed chat model that fits, with its scores, lane and context size, best first."""
    known = known_scores()
    total = sum(g["vram_gb"] for g in gpus)
    budget_all = (total - RESERVE_GB * len(gpus)) if gpus else 12.0
    # With 2+ GPUs, models that fit on one card away from ComfyUI's live there, so they keep working
    # (as the fallback) while ComfyUI has its GPU.
    side = sorted([g for g in gpus if g["index"] != COMFY_GPU], key=lambda g: -g["vram_gb"]) if len(gpus) >= 2 else []
    reg = {}
    for m in models:
        if m["size_gb"] * 1.05 > budget_all:
            continue
        k = known.get(m["name"])
        g = next((g for g in side if fits(m, g)), None)
        if g:
            lane, ctx = f"gpu{g['index']}", 32768
        else:
            lane = "main"
            if k and total >= 24:
                ctx = k.get("max_ctx", 32768)
            else:
                ctx = 65536 if total >= 24 and m["size_gb"] * 1.05 + 6 <= budget_all else 32768
        reg[m["name"]] = {"lane": lane, "ctx": ctx, "vision": m["vision"],
                          "scores": dict(k["scores"]) if k else estimated_scores(m), "measured": bool(k)}
    return dict(sorted(reg.items(), key=lambda kv: (-kv[1]["scores"]["overall"], not kv[1]["measured"])))


# ---------------------------------------------------------------- planning
def vram_need(model):
    return model["size_gb"] * OVERHEAD


def fits(model, gpu, alongside=0.0):
    return vram_need(model) + alongside <= gpu["vram_gb"] - RESERVE_GB


def pick(models, tier, exclude=()):
    lo, hi = TIER_BAND_B[tier]
    pool = [m for m in models if lo <= m["params_b"] < hi and m["name"] not in exclude]
    if not pool:
        return None
    target = TIER_TARGET_B[tier]
    # closest to the target size; vision-capable and newer models win ties
    best = min(pool, key=lambda m: abs(math.log(m["params_b"] / target)) - (0.25 if m["vision"] else 0))
    return best


def plan(gpus, models, mdir, exe, ollama_version, prefer="quality"):
    notes = []
    total_vram = sum(g["vram_gb"] for g in gpus)
    by_name = {m["name"]: m for m in models}
    fast = pick(models, "fast")
    standard = pick(models, "standard", exclude=[fast["name"]] if fast else [])
    if not fast and standard:
        fast = standard
    if not standard and fast:
        standard = fast
    if not fast:
        smallest = min(models, key=lambda m: m["params_b"]) if models else None
        fast = standard = smallest
    # heavy: largest model that fits across all GPUs (or a modest CPU choice with no NVIDIA GPU)
    budget = (total_vram - RESERVE_GB * max(1, len(gpus))) if gpus else 12.0
    # weights must fit; the KV cache may be tight (Ollama spills a few layers to RAM if needed)
    heavy_pool = [m for m in models if m["size_gb"] * 1.05 <= budget]
    heavy = max(heavy_pool, key=lambda m: m["params_b"]) if heavy_pool else standard
    if heavy and standard and heavy["params_b"] <= standard["params_b"]:
        heavy = standard

    main_label = ("your Ollama (CPU)" if not gpus else
                  f"your Ollama ({gpus[0]['name']})" if len(gpus) == 1 else "your Ollama (all GPUs)")
    lanes = {"main": {"port": MAIN_PORT, "gpu": None, "label": main_label}}
    tiers = {}
    multi = len(gpus) >= 2
    if multi:
        for g in gpus:
            lanes[f"gpu{g['index']}"] = {"port": LANE_PORT_BASE + g["index"], "gpu": str(g["index"]),
                                         "label": f"{g['name']} {g['vram_gb']:.0f}GB"}
        by_vram = sorted(gpus, key=lambda g: g["vram_gb"])
        small_gpu, big_gpu = by_vram[0], by_vram[-1]
        std_gpu = big_gpu if standard and fits(standard, big_gpu) else None
        fast_gpu = next((g for g in by_vram if fast and fits(fast, g) and g is not std_gpu), None) \
            or (std_gpu if fast and std_gpu and fits(fast, std_gpu, vram_need(standard)) else None)
        tiers["fast"] = {"model": fast["name"], "lane": f"gpu{fast_gpu['index']}" if fast_gpu else "main"}
        tiers["standard"] = {"model": standard["name"], "lane": f"gpu{std_gpu['index']}" if std_gpu else "main"}
    else:
        tiers["fast"] = {"model": fast["name"], "lane": "main"} if fast else None
        tiers["standard"] = {"model": standard["name"], "lane": "main"} if standard else None
    tiers["heavy"] = {"model": heavy["name"], "lane": "main"} if heavy else None
    if not all(tiers.values()):
        return None, ["No usable chat models are installed in Ollama."]

    big = total_vram >= 24
    for t, spec in tiers.items():
        roomy = big if t == "heavy" else False
        if t == "standard" and spec["lane"] != "main":  # fast-tier jobs are small: 32K is plenty
            g = next(g for g in gpus if f"gpu{g['index']}" == spec["lane"])
            roomy = fits(by_name[spec["model"]], g, alongside=4.0)  # room for a 64K KV cache
        spec["max_ctx"] = 65536 if roomy else 32768

    # Batch work can fan one tier's model out over every pinned GPU only if it fits next to
    # whatever tier already lives on each card.
    spread = []
    pinned = {n: l for n, l in lanes.items() if l["gpu"] is not None}
    for t in ("fast", "standard"):
        m = by_name[tiers[t]["model"]]
        ok = len(pinned) >= 2
        for lname, l in pinned.items():
            g = next(g for g in gpus if str(g["index"]) == l["gpu"])
            resident = sum(vram_need(by_name[s["model"]]) for tt, s in tiers.items()
                           if s["lane"] == lname and tt != t)
            ok = ok and fits(m, g, resident)
        if ok:
            spread.append(t)
    if multi:
        prewarm = [t for t in ("fast", "standard") if tiers[t]["lane"] != "main"]
    elif gpus and fast and fits(fast, gpus[0]):
        prewarm = ["fast"]
    else:
        prewarm = []

    for t in ("fast", "standard"):
        if by_name[tiers[t]["model"]]["params_b"] > TIER_BAND_B[t][1] or \
           by_name[tiers[t]["model"]]["params_b"] < TIER_BAND_B[t][0]:
            notes.append(f"No {t}-sized model installed; using {tiers[t]['model']}. "
                         f"Suggested: ollama pull {SUGGESTED_PULLS[t]}")
    if not any(m["vision"] for m in models):
        notes.append("No vision-capable model installed, so image tools will fail. "
                     "Suggested: ollama pull qwen3.5:4b (it reads images).")
    if not gpus:
        notes.append("No NVIDIA GPU detected (nvidia-smi not found): everything runs on your one Ollama.")

    extra = {"prefer": "speed"}
    if prefer == "quality":
        reg = registry(gpus, models)
        if reg:
            best = next(iter(reg))
            b = reg[best]
            tiers["heavy"] = {"model": best, "lane": b["lane"], "max_ctx": b["ctx"]}
            spread, prewarm = [], ["heavy"]
            extra = {"prefer": "quality", "models": reg, "swap_margin": 0.12}
            if len(gpus) >= 2:
                extra["comfyui"] = {"url": COMFY_URL, "gpu": COMFY_GPU}
            total = sum(g["vram_gb"] for g in gpus)
            want = next(name for vram, name in QUALITY_PULLS if total >= vram)
            if want not in reg and want + ":latest" not in reg and reg[best]["scores"]["overall"] < 1.0:
                notes.append(f"For the best quality on {total:.0f} GB of VRAM: ollama pull {want}, "
                             "then run setup again.")
            if not b["measured"]:
                notes.append(f"{best} has no measured score; its quality is estimated from its size.")
            par = user_env("OLLAMA_NUM_PARALLEL")
            if b["lane"] == "main" and par and par.isdigit() and int(par) > 1 and len(gpus) >= 1:
                notes.append(f"Your Ollama runs OLLAMA_NUM_PARALLEL={par}: each slot reserves the full "
                             f"{b['ctx'] // 1024}K context, so {best} may not fit in VRAM and part of it runs from "
                             "system RAM (much slower). Set it to 1, then restart Ollama. /local-llm:status shows "
                             "how much of a loaded model is in VRAM.")
        else:
            notes.append("No installed model fits in VRAM for quality-first mode; using the speed layout.")

    cfg = {
        "version": 1,
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "ollama_exe": exe,
        "ollama_version": ollama_version,
        "models_dir": mdir,
        "gpus": gpus,
        "lanes": lanes,
        "tiers": tiers,
        "task_tiers": TASK_TIERS,
        "heavy_think_tasks": ["reason", "review", "analyze", "plan"],
        "spread_tiers": spread,
        "prewarm_tiers": prewarm,
        "prewarm_pause_hours": 4,
        "keep_alive": "60m",
        "cold_load_ui": "popup" if IS_WIN else "off",
        "chunk_tokens": 12000,
        "workers_per_lane": 4,
        "request_timeout_s": 900,
    }
    if len(gpus) >= 2:  # scheduled tasks stay on the cards away from ComfyUI's (and most games')
        cfg["background_lanes"] = [f"gpu{g['index']}" for g in gpus if g["index"] != COMFY_GPU]
    cfg.update(extra)
    return cfg, notes


def summary(cfg):
    lines = [f"Config: {config_path()}"]
    g = cfg.get("gpus") or []
    lines.append("GPUs: " + (", ".join(f"[{x['index']}] {x['name']} {x['vram_gb']:.0f} GB" for x in g) or "none (CPU)"))
    for t in ("fast", "standard", "heavy"):
        s = cfg["tiers"][t]
        lines.append(f"  {t:<9} {s['model']:<22} on {cfg['lanes'][s['lane']]['label']} (port {cfg['lanes'][s['lane']]['port']})")
    if cfg.get("models"):
        lines.append("Quality-first: each call uses the best-scoring model below that fits (score = share of a "
                     "46-question eval; 'est.' = estimated from size):")
        for n, m in cfg["models"].items():
            lines.append(f"  {n:<22} {m['scores']['overall']:.2f}{'' if m['measured'] else ' est.'}  "
                         f"on {cfg['lanes'][m['lane']]['label']}, {m['ctx'] // 1024}K context")
        if cfg.get("comfyui"):
            lines.append(f"While ComfyUI runs ({cfg['comfyui']['url']}), models using GPU {cfg['comfyui']['gpu']} "
                         "step aside and calls use the best model on another GPU.")
    if cfg.get("background_lanes"):
        lines.append("Scheduled tasks use only: " + ", ".join(cfg["lanes"][l]["label"] for l in cfg["background_lanes"]))
    lines.append("Batch work spread over every GPU for: " + (", ".join(cfg["spread_tiers"]) or "none"))
    lines.append("Pre-loaded when a Claude session starts: " + (", ".join(cfg["prewarm_tiers"]) or "nothing")
                 + f" (unloaded after {cfg['keep_alive']} idle)")
    return "\n".join(lines)


def make_shortcut():
    if not IS_WIN:
        return "Shortcuts are only created on Windows."
    pyw = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "unload.py")
    desktop = os.path.join(os.path.expanduser("~"), "Desktop")
    made = []
    for name, extra, icon, desc in (
            ("Unload local models", "", 131, "Unload every local model (Ollama, LM Studio, ComfyUI) and pause local models"),
            ("Resume local models", " --resume", 137, "End the local-model pause so Claude can load local models again")):
        lnk = os.path.join(desktop, name + ".lnk")
        ps = (f"$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{lnk}');"
              f"$s.TargetPath='{pyw}';$s.Arguments='\"{script}\"{extra}';"
              f"$s.IconLocation='%SystemRoot%\\System32\\shell32.dll,{icon}';"
              f"$s.Description='{desc}';$s.Save()")
        r = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                           **hidden_flags())
        made.append(name if r.returncode == 0 else f"{name} failed: {r.stderr[:200]}")
    return "Desktop shortcuts: " + "; ".join(made)


def main():
    args = set(sys.argv[1:])
    if "--show" in args:
        cfg = load_config()
        print(summary(cfg) if cfg else f"Not set up yet ({config_path()} missing). Run setup without --show.")
        return 0
    exe = find_ollama()
    if not exe:
        print("Ollama not found. Install it from https://ollama.com/download, pull at least one model, "
              "then run setup again.")
        return 1
    version = ollama_up()
    if not version:
        print("Starting Ollama...")
        if not start_ollama(exe):
            print(f"Could not reach Ollama on port {MAIN_PORT}. Start it, then run setup again.")
            return 1
        version = ollama_up()
    models = detect_models()
    if not models:
        print("Ollama has no chat models. Pull some first, for example:\n"
              "  ollama pull qwen3.5:4b\n  ollama pull qwen3.5:9b\nthen run setup again.")
        return 1
    gpus = detect_gpus()
    cfg, notes = plan(gpus, models, models_dir(), exe, version, "speed" if "--speed" in args else "quality")
    if not cfg:
        print("\n".join(notes))
        return 1
    if "--dry-run" in args:
        print(json.dumps(cfg, indent=2))
        print(summary(cfg))
    else:
        p = config_path()
        if os.path.exists(p):
            shutil.copyfile(p, p + ".bak")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        print(summary(cfg))
        if "--shortcut" in args:
            print(make_shortcut())
    for n in notes:
        print("Note: " + n)
    print(f"Models seen: {', '.join(m['name'] for m in sorted(models, key=lambda m: m['params_b']))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
