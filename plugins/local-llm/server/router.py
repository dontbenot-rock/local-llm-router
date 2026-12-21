"""local-llm router: an MCP stdio server that offloads work from Claude to local Ollama models.

Layout comes from config.json in the plugin's data folder (written by scripts/setup.py, or
automatically on first use):
  main   -> the user's own Ollama on 11434, sees every GPU (heavy tier, split across cards)
  gpuN   -> extra `ollama serve` instances, each pinned to one GPU (fast / standard tiers),
            only created on machines with 2+ NVIDIA GPUs
On multi-GPU machines the router keeps the cards in one of two modes so models never fight
for VRAM: "lanes" (small models resident per card, batches fan out across cards) or "heavy"
(lane models evicted, the big model spans all cards). Single-GPU and CPU machines just use
the user's Ollama for everything.
Standard library only. Speaks newline-delimited JSON-RPC (MCP stdio transport).
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from llmhome import IS_WIN, SERVER_DIR, hidden_flags, home, load_config

HOME = home()
LOG_PATH = os.path.join(HOME, "router.log")
LOAD_TIMES_PATH = os.path.join(HOME, "load_times.json")
PAUSE_PATH = os.path.join(HOME, "prewarm_paused_until")
SCRIPTS_DIR = os.path.join(SERVER_DIR, "..", "scripts")
CHARS_PER_TOKEN = 3.5
TIER_ORDER = ["fast", "standard", "heavy"]
VERSION = "1.2.0"
_log_lock = threading.Lock()
CFG = None
_cfg_lock = threading.Lock()


def log(msg):
    with _log_lock:
        try:
            with open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
        except OSError:
            pass


def get_cfg():
    """Load the config; on first use with none present, run setup's detection automatically."""
    global CFG
    with _cfg_lock:
        if CFG is not None:
            return CFG
        CFG = load_config()
        if CFG is None:
            sys.path.insert(0, SCRIPTS_DIR)
            import setup as setup_mod
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):  # stdout is the MCP channel: keep setup's prints off it
                rc = setup_mod.main()
            log("auto-setup: " + buf.getvalue().replace("\n", " | "))
            CFG = load_config()
            if CFG is None or rc != 0:
                CFG = None
                raise RuntimeError("local-llm is not set up: " + buf.getvalue().strip()[-400:]
                                   + "\nRun /local-llm:setup after fixing that.")
        return CFG


def pinned_lanes():
    return [n for n, l in CFG["lanes"].items() if l["gpu"] is not None]


def managed_models(lane):
    """Models the router itself loads on a lane (tier and registry models): it never evicts the user's others."""
    names = {s["model"] for s in CFG["tiers"].values() if s["lane"] == lane}
    names |= {n for n, m in (CFG.get("models") or {}).items() if m["lane"] == lane}
    return names


_comfy = {"t": 0.0, "v": False}


def comfy_active():
    """True while ComfyUI answers on its port (checked at most every 5 s)."""
    c = CFG.get("comfyui")
    if not c:
        return False
    if time.time() - _comfy["t"] < 5:
        return _comfy["v"]
    try:
        urllib.request.urlopen(c["url"].rstrip("/") + "/system_stats", timeout=0.7).close()
        v = True
    except Exception:
        v = False
    if v != _comfy["v"]:
        log("ComfyUI " + ("detected: models on its GPU step aside" if v else "gone: every model available again"))
    _comfy.update(t=time.time(), v=v)
    return v


def lane_blocked(lane):
    """While ComfyUI runs, lanes that use its GPU (including the all-GPU main lane) are off limits."""
    c = CFG.get("comfyui")
    return bool(c) and comfy_active() and int(c.get("gpu", 0)) in lane_gpu_indices(lane)


def comfy_watch():
    """Free ComfyUI's GPU as soon as it starts, even when no local call is in flight."""
    while True:
        time.sleep(10)
        try:
            if CFG is None or not CFG.get("comfyui") or not comfy_active():
                continue
            for ln in CFG["lanes"]:
                if lane_blocked(ln):
                    unload(ln, only=managed_models(ln) if CFG["lanes"][ln]["gpu"] is None else None)
        except Exception as e:
            log(f"comfy watch error: {e}")


# ---------------------------------------------------------------- HTTP / lanes
def http(port, path, body=None, timeout=10):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def lane_up(port):
    try:
        http(port, "/api/version", timeout=2)
        return True
    except Exception:
        return False


_start_lock = threading.Lock()


def _spawn(cmd, env=None, logf=None):
    kw = dict(env=env, stdin=subprocess.DEVNULL,
              stdout=logf or subprocess.DEVNULL, stderr=logf or subprocess.DEVNULL)
    if IS_WIN:
        # CREATE_NO_WINDOW gives the server a hidden console that its children (llama-server, GPU probes)
        # inherit. Never DETACHED_PROCESS: each child would then open a new, visible console window.
        NO_WINDOW, NEW_GROUP, BREAKAWAY = 0x08000000, 0x00000200, 0x01000000
        try:
            return subprocess.Popen(cmd, creationflags=NO_WINDOW | NEW_GROUP | BREAKAWAY, **kw)
        except OSError:
            return subprocess.Popen(cmd, creationflags=NO_WINDOW | NEW_GROUP, **kw)
    return subprocess.Popen(cmd, start_new_session=True, **kw)


def ensure_lane(name):
    lane = CFG["lanes"][name]
    port = lane["port"]
    if lane_up(port):
        return
    with _start_lock:
        if lane_up(port):
            return
        exe = CFG["ollama_exe"]
        if lane["gpu"] is None:
            app = os.path.join(os.path.dirname(exe), "ollama app.exe") if IS_WIN else ""
            _spawn([app] if app and os.path.isfile(app) else [exe, "serve"])
            log("started the user's Ollama")
        else:
            env = dict(os.environ)
            env.update({
                "OLLAMA_HOST": f"127.0.0.1:{port}",
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "CUDA_VISIBLE_DEVICES": lane["gpu"],
                "GGML_VK_VISIBLE_DEVICES": "-1",  # stop Vulkan exposing the other cards
                "OLLAMA_VULKAN": "0",
                "OLLAMA_FLASH_ATTENTION": "1",
                "OLLAMA_KV_CACHE_TYPE": "q8_0",
                "OLLAMA_NUM_PARALLEL": str(CFG["workers_per_lane"]),
                "OLLAMA_MAX_LOADED_MODELS": "2",
                "OLLAMA_KEEP_ALIVE": CFG.get("keep_alive", "60m"),
            })
            if CFG.get("models_dir"):
                env["OLLAMA_MODELS"] = CFG["models_dir"]
            logf = open(os.path.join(HOME, f"lane-{name}.log"), "ab")
            _spawn([exe, "serve"], env=env, logf=logf)
            log(f"started lane {name} on :{port} gpu={lane['gpu']}")
    for _ in range(60):
        if lane_up(port):
            return
        time.sleep(0.5)
    raise RuntimeError(f"Ollama lane '{name}' on port {port} did not come up")


def unload(lane_name, only=None):
    """Unload models from a lane. On the user's own Ollama, `only` limits it to models we load."""
    port = CFG["lanes"][lane_name]["port"]
    if not lane_up(port):
        return
    try:
        for m in http(port, "/api/ps").get("models", []):
            if only is not None and m["name"] not in only:
                continue
            http(port, "/api/generate", {"model": m["name"], "keep_alive": 0}, timeout=60)
            log(f"evicted {m['name']} from {lane_name}")
    except Exception as e:
        log(f"evict {lane_name} failed: {e}")


# ---------------------------------------------------------------- cold loads with progress
_progress_lock = threading.Lock()
_progress_listeners = {}   # MCP progressToken -> callback(pct, message)
_loading = {}              # (model, lane) -> Event, so concurrent callers share one load
_loading_lock = threading.Lock()


def lane_gpu_indices(lane):
    g = CFG["lanes"][lane]["gpu"]
    return [x["index"] for x in CFG.get("gpus", [])] if g is None else [int(g)]


def vram_used_mib(indices):
    if not indices:
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5, **hidden_flags()).stdout
        used = {int(a): int(b) for a, b in (l.split(",") for l in out.strip().splitlines())}
        return sum(used.get(i, 0) for i in indices)
    except Exception:
        return None


def model_loaded(port, model):
    try:
        return any(m.get("name") == model or m.get("model") == model for m in http(port, "/api/ps").get("models", []))
    except Exception:
        return False


def model_file_mib(port, model):
    try:
        for m in http(port, "/api/tags").get("models", []):
            if m.get("name") == model:
                return m.get("size", 0) / 2**20
    except Exception:
        pass
    return 5000


def _load_times():
    try:
        return json.load(open(LOAD_TIMES_PATH, encoding="utf-8"))
    except Exception:
        return {}


def _save_load_time(key, secs):
    with _progress_lock:
        d = _load_times()
        old = d.get(key)
        d[key] = round((old + secs) / 2 if old else secs, 1)  # running average: cached vs disk loads vary
        try:
            json.dump(d, open(LOAD_TIMES_PATH, "w", encoding="utf-8"), indent=1)
        except Exception:
            pass


def notify_progress(pct, message):
    with _progress_lock:
        listeners = list(_progress_listeners.values())
    for cb in listeners:
        try:
            cb(pct, message)
        except Exception:
            pass


class ProgressWindow:
    """Small always-on-top progress window (Windows), driven over stdin. No-op elsewhere or when off."""

    def __init__(self, title, body, slot=0):
        self.p = None
        if not IS_WIN or CFG.get("cold_load_ui", "popup") != "popup":
            return
        try:
            self.p = subprocess.Popen(
                ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                 os.path.join(SERVER_DIR, "progress.ps1"), "-Title", title, "-Body", body, "-Slot", str(slot)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                text=True, encoding="utf-8", **hidden_flags())
        except Exception as e:
            log(f"progress window unavailable: {e}")

    def send(self, line):
        if self.p and self.p.poll() is None:
            try:
                self.p.stdin.write(line.replace("\n", " ") + "\n")
                self.p.stdin.flush()
            except Exception:
                pass

    def close(self, final_line):
        self.send(final_line)
        if self.p:
            try:
                self.p.stdin.close()
            except Exception:
                pass


def _pid_alive(pid):
    if not pid:
        return False
    if IS_WIN:
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not h:
            return False
        try:
            return k32.WaitForSingleObject(h, 0) == 0x102  # WAIT_TIMEOUT -> still running
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _lock_owner_alive(lock_path):
    try:
        return _pid_alive(int(open(lock_path).read().strip() or 0))
    except Exception:
        return False


FOCUS_APPS = {"claude.exe", "windowsterminal.exe", "code.exe", "cursor.exe", "powershell.exe", "pwsh.exe",
              "cmd.exe", "wezterm-gui.exe", "alacritty.exe"}
IDLE_LIMIT_S = 600
_sched = {}


def scheduled_task():
    """The scheduled task this router's Claude session runs for, or None. The Claude desktop app records it as
    "scheduledTaskId" in the session's file; the session id reaches us as CLAUDE_CODE_HOST_SESSION_ID."""
    if "v" in _sched:
        return _sched["v"]
    sid = os.environ.get("CLAUDE_CODE_HOST_SESSION_ID", "")
    if not sid.startswith("local_"):
        _sched["v"] = None
        return None
    import glob
    roots = [os.path.join(os.environ.get("APPDATA", ""), "Claude"),
             os.path.expanduser("~/Library/Application Support/Claude"),
             os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "Claude")]
    for root in roots:
        for f in glob.glob(os.path.join(root, "claude-code-sessions", "*", "*", sid + ".json")):
            try:
                with open(f, encoding="utf-8") as fh:
                    v = json.load(fh).get("scheduledTaskId") or None
            except Exception:
                continue
            _sched["v"] = v  # the file exists: the answer is final
            if v:
                log(f"scheduled task session ({v}): local models limited to {CFG.get('background_lanes')}")
            return v
    return None  # not written yet: look again on the next call


def background_lanes():
    """Lanes a scheduled task may use (GPUs away from games and ComfyUI), or None for normal sessions."""
    return (CFG.get("background_lanes") or None) if scheduled_task() else None


def paused_until():
    """End time of the /local-llm:unload pause (game mode), or 0. Clears an expired pause."""
    try:
        with open(PAUSE_PATH) as f:
            until = float(f.read().strip())
    except (OSError, ValueError):
        return 0
    if time.time() < until:
        return until
    try:
        os.remove(PAUSE_PATH)
    except OSError:
        pass
    return 0


def check_pause(lane):
    """Game mode: refuse to load anything new, except a scheduled task on its own GPU."""
    until = paused_until()
    if until and lane not in (background_lanes() or []):
        raise RuntimeError("Local models are paused (game mode, from /local-llm:unload) until "
                           + time.strftime("%H:%M", time.localtime(until)) + ", so nothing new is loaded. Do "
                           "this work yourself; the user can run /local-llm:resume to end the pause.")


def user_at_claude():
    """(ok, why): on Windows, a Claude / terminal / editor window has focus and there was input in the last
    10 minutes. Elsewhere always ok."""
    if not IS_WIN:
        return True, "not Windows"
    try:
        import ctypes
        from ctypes import wintypes
        u, k = ctypes.windll.user32, ctypes.windll.kernel32

        class LII(ctypes.Structure):
            _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]
        lii = LII(ctypes.sizeof(LII), 0)
        k.GetTickCount.restype = wintypes.DWORD
        if u.GetLastInputInfo(ctypes.byref(lii)):
            idle = ((k.GetTickCount() - lii.dwTime) & 0xFFFFFFFF) / 1000
            if idle > IDLE_LIMIT_S:
                return False, f"no input for {idle / 60:.0f} min"
        pid = wintypes.DWORD()
        u.GetWindowThreadProcessId(u.GetForegroundWindow(), ctypes.byref(pid))
        name = ""
        h = k.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
        if h:
            buf, n = ctypes.create_unicode_buffer(1024), wintypes.DWORD(1024)
            if k.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)):
                name = os.path.basename(buf.value).lower()
            k.CloseHandle(h)
        return name in FOCUS_APPS, f"{name or 'unknown app'} has focus"
    except Exception as e:
        return True, f"focus check failed: {e}"


def ensure_model_loaded(model, lane, num_ctx, reason="request"):
    """Make sure `model` is resident on `lane`; if not, load it with visible progress."""
    port = CFG["lanes"][lane]["port"]
    if lane_up(port) and model_loaded(port, model):
        return 0.0
    check_pause(lane)
    key = (model, lane)
    with _loading_lock:
        ev = _loading.get(key)
        owner = ev is None
        if owner:
            ev = _loading[key] = threading.Event()
    if not owner:
        ev.wait(CFG["request_timeout_s"])
        return 0.0

    # Cross-process guard: if another Claude session's router is loading this model, wait for it.
    lock_path = os.path.join(HOME, f"loading-{lane}-{model.replace(':', '_').replace('/', '_')}.lock")
    try:
        if os.path.exists(lock_path) and time.time() - os.path.getmtime(lock_path) > 900:
            os.remove(lock_path)
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except FileExistsError:
        try:
            t0 = time.time()
            while time.time() - t0 < CFG["request_timeout_s"] and os.path.exists(lock_path):
                if lane_up(port) and model_loaded(port, model):
                    return 0.0
                if not _lock_owner_alive(lock_path):
                    try:
                        os.remove(lock_path)
                    except Exception:
                        pass
                    break
                notify_progress(None, f"Another session is cold loading {model}... {time.time() - t0:.0f}s")
                time.sleep(2)
        finally:
            with _loading_lock:
                _loading.pop(key, None)
            ev.set()
        return ensure_model_loaded(model, lane, num_ctx, reason)
    except Exception:
        lock_path = None

    label = CFG["lanes"][lane]["label"]
    hist_key = f"{model}@{lane}"
    est = _load_times().get(hist_key)
    t0 = time.time()
    win = ProgressWindow("Cold loading models...", f"{model} -> {label}", slot=list(CFG["lanes"]).index(lane))
    done = threading.Event()
    log(f"cold load {model} on {lane} ({reason}), estimate {est}s")

    def monitor():
        indices = lane_gpu_indices(lane)
        base = vram_used_mib(indices)
        need = model_file_mib(port, model) * 1.1
        best = 0.0
        while not done.wait(1.0):
            el = time.time() - t0
            fv = 0.0
            cur = vram_used_mib(indices)
            if base is not None and cur is not None and need:
                fv = max(0.0, (cur - base) / need)
            ft = el / est if est else el / max(20.0, need / 100.0)
            best = max(best, min(0.95, max(fv, ft * 0.95)))
            if est and el < est:
                status = f"{el:.0f}s elapsed - about {est - el:.0f}s left"
            elif est:
                status = f"{el:.0f}s elapsed - slower than last time ({est:.0f}s), still working"
            else:
                status = f"{el:.0f}s elapsed - first load, still working"
            if done.is_set():
                break
            win.send(f"u|{best:.3f}|{best * 100:.0f}%|{status}")
            notify_progress(best * 100, f"Cold loading {model} on {label}: {best * 100:.0f}% ({status})")

    threading.Thread(target=monitor, daemon=True).start()
    try:
        ensure_lane(lane)
        http(port, "/api/generate", {"model": model, "keep_alive": CFG.get("keep_alive", "60m"),
                                     "options": {"num_ctx": num_ctx}}, timeout=CFG["request_timeout_s"])
        secs = time.time() - t0
        _save_load_time(hist_key, secs)
        done.set()
        win.close(f"done|Ready in {secs:.0f}s - unloads after {CFG.get('keep_alive', '60m')} idle")
        notify_progress(100, f"{model} loaded on {label} in {secs:.0f}s")
        log(f"cold load {model} on {lane} finished in {secs:.1f}s")
        return secs
    except Exception as e:
        done.set()
        win.close(f"fail|Load failed: {str(e)[:120]}")
        log(f"cold load {model} on {lane} failed: {e}")
        raise
    finally:
        if lock_path:
            try:
                os.remove(lock_path)
            except Exception:
                pass
        with _loading_lock:
            _loading.pop(key, None)
        ev.set()


def prewarm():
    """When a Claude session starts, load the everyday tiers so the first call is fast."""
    try:
        get_cfg()
        if scheduled_task():
            log("prewarm skipped: scheduled task session")
            return
        until = paused_until()
        if until:
            log("prewarm skipped: paused until " + time.strftime("%H:%M", time.localtime(until)))
            return
        ok, why = user_at_claude()
        if not ok:  # e.g. a background `claude -p`, or a game in front: don't grab VRAM unasked
            log(f"prewarm skipped: {why}")
            return
        if comfy_active():
            log("prewarm skipped: ComfyUI is running")
            return
        if pinned_lanes() and "heavy" not in CFG.get("prewarm_tiers", []):
            heavy = CFG["tiers"]["heavy"]["model"]
            if model_loaded(CFG["lanes"]["main"]["port"], heavy):
                log(f"prewarm skipped: heavy model {heavy} is in use")
                return
        # A model on a background GPU (e.g. a scheduled task's) leaves no room to put an all-GPU model fully in
        # VRAM, and evicting it could cut off a running job. Skip; the first real call switches modes.
        if any(CFG["tiers"][t]["lane"] == "main" for t in CFG.get("prewarm_tiers", [])) and pinned_lanes():
            for ln in CFG.get("background_lanes", []):
                port = CFG["lanes"][ln]["port"]
                busy = [m["name"] for m in http(port, "/api/ps").get("models", [])] if lane_up(port) else []
                if busy:
                    log(f"prewarm skipped: {', '.join(busy)} is loaded on {ln}")
                    return
        jobs = [threading.Thread(target=ensure_model_loaded, daemon=True,
                                 args=(CFG["tiers"][t]["model"], CFG["tiers"][t]["lane"],
                                       CFG["tiers"][t]["max_ctx"], "prewarm"))
                for t in CFG.get("prewarm_tiers", [])]
        for j in jobs:
            j.start()
        for j in jobs:
            j.join()
    except Exception as e:
        log(f"prewarm error: {e}")


# ---------------------------------------------------------------- GPU mode manager
class ModeManager:
    """Multi-GPU only: keep either the per-GPU lane models or the big split model resident, not both."""

    def __init__(self):
        self.cond = threading.Condition()
        self.mode = None
        self.active = 0

    def acquire(self, want):
        with self.cond:
            while self.mode not in (None, want) and self.active > 0:
                self.cond.wait()
            if self.mode != want and want != "shared":
                if want == "heavy":
                    for ln in pinned_lanes():
                        unload(ln)
                else:  # only evict the heavy model we loaded, never the user's other models
                    unload("main", only=managed_models("main"))
                log(f"mode -> {want}")
            self.mode = want
            self.active += 1

    def release(self):
        with self.cond:
            self.active -= 1
            self.cond.notify_all()


MODES = ModeManager()


def mode_for_lane(lane):
    if not pinned_lanes():
        return "shared"
    return "heavy" if CFG["lanes"][lane]["gpu"] is None else "lanes"


# ---------------------------------------------------------------- model calls
def chat(model, lane, messages, num_ctx, max_tokens, think, temperature):
    port = CFG["lanes"][lane]["port"]
    body = {"model": model, "messages": messages, "stream": False, "keep_alive": CFG.get("keep_alive", "60m"),
            "options": {"num_ctx": num_ctx, "num_predict": max_tokens, "temperature": temperature}}
    if think is not None:
        body["think"] = bool(think)
    if not model_loaded(port, model):
        check_pause(lane)  # before the mode switch below, which would evict other lanes' models
    MODES.acquire(mode_for_lane(lane))
    t0 = time.time()
    cold = 0.0
    try:
        if model in (CFG.get("models") or {}):  # big models can't share the cards: evict the other ones first
            others = managed_models(lane) - {model}
            if others and not model_loaded(port, model):
                unload(lane, only=others)
        cold = ensure_model_loaded(model, lane, num_ctx)
        try:
            r = http(port, "/api/chat", body, timeout=CFG["request_timeout_s"])
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            if "think" in detail and "think" in body:
                body.pop("think")
                r = http(port, "/api/chat", body, timeout=CFG["request_timeout_s"])
            else:
                raise RuntimeError(f"HTTP {e.code}: {detail[:300]}")
        if body.get("think") and not (r.get("message") or {}).get("content", "").strip():
            # small models can spend the whole budget thinking and return nothing: answer directly instead
            log(f"{model} returned only thinking; retrying with think off")
            body["think"] = False
            r = http(port, "/api/chat", body, timeout=CFG["request_timeout_s"])
    finally:
        MODES.release()
    meta = {"model": model, "lane": lane, "in": r.get("prompt_eval_count"),
            "out": r.get("eval_count"), "secs": round(time.time() - t0, 1)}
    if cold:
        meta["cold_load_secs"] = round(cold, 1)
    log(f"call {meta}")
    return r.get("message", {}).get("content", "").strip(), meta


CATEGORY_OF = {"classify": "extract", "extract": "extract", "format": "extract", "tag": "extract",
               "grep_like": "extract", "summarize": "comprehension", "explain": "comprehension",
               "draft": "comprehension", "docs": "comprehension", "translate": "comprehension",
               "transform": "comprehension", "commit_message": "comprehension", "code": "code", "review": "code",
               "reason": "reasoning", "analyze": "reasoning", "plan": "reasoning", "describe": "vision",
               "ocr": "vision", "image_triage": "vision"}


def category_for(task, has_images=False):
    return "vision" if has_images else CATEGORY_OF.get(task or "", "comprehension")


def select_model(category, need, has_images):
    """Quality first: the best-scoring model for this kind of work that fits the input and isn't blocked by
    ComfyUI. Keeps an already-loaded model on the same lane if it is within swap_margin of the best, since a
    swap between big models costs 20-60 s."""
    models = CFG.get("models")
    if not models:
        return None
    only = background_lanes()
    cands = []
    for name, m in models.items():
        if m.get("disabled") or m["lane"] not in CFG["lanes"] or lane_blocked(m["lane"]):
            continue
        if only and m["lane"] not in only:
            continue
        if need > m["ctx"] or (has_images and not m.get("vision")):
            continue
        sc = m.get("scores", {})
        cands.append((sc.get(category, sc.get("overall", 0.0)), name, m))
    if not cands:
        return None
    best = max(cands, key=lambda c: c[0])
    loaded = [c for c in cands if c[2]["lane"] == best[2]["lane"]
              and model_loaded(CFG["lanes"][c[2]["lane"]]["port"], c[1])]
    if loaded:
        lb = max(loaded, key=lambda c: c[0])
        if best[0] - lb[0] <= CFG.get("swap_margin", 0.12):
            return lb
    return best


def call_tier(tier, messages, est_in, max_tokens, think, temperature, lane_override=None, category=None,
              has_images=False):
    """Quality mode: call the best model for the category. Otherwise (or if that fails) call a tier, falling
    back to the next tier up (or down from heavy)."""
    need = est_in + max_tokens + 1024
    last = None
    if CFG.get("models") and not lane_override:
        pick = select_model(category or "comprehension", need, has_images)
        if pick:
            q, name, m = pick
            try:
                out, meta = chat(name, m["lane"], messages, m["ctx"], max_tokens, think, temperature)
                meta.update(category=category, quality=round(q, 2))
                if comfy_active():
                    meta["comfyui"] = "running"
                return out, meta
            except Exception as e:
                last = e
                log(f"model {name} failed: {e}")
        elif background_lanes():
            raise RuntimeError("This is a scheduled task, which may only use " + ", ".join(
                CFG["lanes"][ln]["label"] for ln in background_lanes()) + f", and no model there can take this "
                f"input (~{need} tokens{', with images' if has_images else ''}). Split it, or do the work yourself.")
        elif comfy_active():
            raise RuntimeError("ComfyUI is running and no model off its GPU can take this input "
                               f"(~{need} tokens{', with images' if has_images else ''}). Retry after it closes.")
    order = TIER_ORDER[TIER_ORDER.index(tier):] + list(reversed(TIER_ORDER[:TIER_ORDER.index(tier)]))
    tried = set()
    for t in order:
        spec = CFG["tiers"][t]
        if need > spec["max_ctx"]:
            continue
        lane = lane_override if (lane_override and t == tier) else spec["lane"]
        if (spec["model"], lane) in tried or (not lane_override and lane_blocked(lane)) \
                or (background_lanes() and lane not in background_lanes()):
            continue
        tried.add((spec["model"], lane))
        try:
            return chat(spec["model"], lane, messages, spec["max_ctx"], max_tokens, think, temperature)
        except Exception as e:
            last = e
            log(f"tier {t} failed: {e}")
    raise RuntimeError(f"all tiers failed: {last}")


# ---------------------------------------------------------------- inputs
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
IMAGE_TOKENS = 2500
MAX_IMAGES_PER_CALL = 8


def est_tokens(text):
    return int(len(text) / CHARS_PER_TOKEN) + 1


def is_image(path):
    return os.path.splitext(path)[1].lower() in IMAGE_EXTS


def split_paths(paths):
    paths = paths or []
    return [p for p in paths if not is_image(p)], [p for p in paths if is_image(p)]


def _shrink(paths):
    """Map each image path to a (possibly) downscaled copy so vision tokens stay bounded."""
    use = {p: p for p in paths}
    cache = os.path.join(HOME, "img-cache")
    if IS_WIN:
        try:
            r = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                                os.path.join(SERVER_DIR, "resize.ps1"), "-OutDir", cache],
                               input="\n".join(paths) + "\n", capture_output=True, text=True, timeout=120,
                               **hidden_flags())
            for line in r.stdout.splitlines():
                parts = line.strip().split("|")
                if len(parts) == 4 and parts[0] in use:
                    use[parts[0]] = parts[1]
        except Exception as e:
            log(f"resize failed, sending originals: {e}")
    else:
        try:
            from PIL import Image  # optional on macOS/Linux
            os.makedirs(cache, exist_ok=True)
            for p in paths:
                im = Image.open(p)
                if max(im.size) > 1568:
                    im.thumbnail((1568, 1568))
                    out = os.path.join(cache, f"{abs(hash(p))}-{time.time_ns()}.jpg")
                    im.convert("RGB").save(out, quality=88)
                    use[p] = out
        except Exception:
            pass
    return use


def prepare_images(paths):
    import base64
    if not paths:
        return []
    for p in paths:
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
    use = _shrink(paths)
    out = []
    for p in paths:
        with open(use[p], "rb") as f:
            out.append(base64.b64encode(f.read()).decode("ascii"))
        if use[p] != p:
            try:
                os.remove(use[p])
            except Exception:
                pass
    return out


def read_files(paths):
    blocks = []
    for p in paths or []:
        if is_image(p):
            continue
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            blocks.append(f"### File: {p}\n```\n{f.read()}\n```")
    return "\n\n".join(blocks)


def pick_tier(task, tier, est_in, max_tokens):
    t = tier or CFG["task_tiers"].get(task or "", "standard")
    if t not in TIER_ORDER:
        t = "standard"
    while CFG["tiers"][t]["max_ctx"] < est_in + max_tokens + 1024 and t != "heavy":
        t = TIER_ORDER[TIER_ORDER.index(t) + 1]
    return t


def chunk_text(text, chunk_tokens):
    size = int(chunk_tokens * CHARS_PER_TOKEN)
    chunks, cur, cur_len = [], [], 0
    for line in text.splitlines(keepends=True):
        while len(line) > size:
            chunks.append(line[:size])
            line = line[size:]
        if cur_len + len(line) > size and cur:
            chunks.append("".join(cur))
            cur, cur_len = [], 0
        cur.append(line)
        cur_len += len(line)
    if cur:
        chunks.append("".join(cur))
    return chunks


def spread_lanes(tier):
    return pinned_lanes() if tier in CFG.get("spread_tiers", []) else []


def map_reduce(prompt, system, material, final_tier, max_tokens, think, temperature, category="comprehension"):
    """Input too big for one context: condense chunks on the fast tier (over every GPU it may use), then reduce."""
    chunks = chunk_text(material, CFG["chunk_tokens"])
    log(f"map-reduce: {len(chunks)} chunks")
    map_sys = ("You are processing one chunk of a larger input. Extract and condense everything in this "
               "chunk that is relevant to the task. Keep exact identifiers, numbers, file paths, line "
               "references, error messages and quotes. If nothing is relevant reply exactly: NONE.")
    lanes = [] if comfy_active() else spread_lanes("fast")

    def do(i):
        msgs = [{"role": "system", "content": map_sys},
                {"role": "user", "content": f"TASK: {prompt}\n\nCHUNK {i + 1}/{len(chunks)}:\n{chunks[i]}"}]
        out, _ = call_tier("fast", msgs, est_tokens(chunks[i]) + 200, 1500, False, 0.2, category="extract",
                           lane_override=lanes[i % len(lanes)] if lanes else None)
        return out

    with ThreadPoolExecutor(max_workers=CFG["workers_per_lane"] * max(1, len(lanes))) as ex:
        notes = list(ex.map(do, range(len(chunks))))
    notes = [f"[chunk {i + 1}]\n{n}" for i, n in enumerate(notes) if n.strip() and n.strip() != "NONE"]
    combined = "\n\n".join(notes) or "(no relevant content found in any chunk)"
    if est_tokens(combined) + max_tokens + 1024 > CFG["tiers"]["heavy"]["max_ctx"]:
        return map_reduce(prompt, system, combined, final_tier, max_tokens, think, temperature, category)
    tier = pick_tier(None, final_tier, est_tokens(combined), max_tokens)
    msgs = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": f"{prompt}\n\nNotes extracted from the full input ({len(chunks)} chunks):\n\n{combined}"}]
    out, meta = call_tier(tier, msgs, est_tokens(combined) + est_tokens(prompt), max_tokens, think, temperature,
                          category=category)
    meta["map_chunks"] = len(chunks)
    return out, meta


def deliver(text, meta, output_file):
    footer = f"\n\n[local-llm: {json.dumps(meta)}]"
    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(text)
        preview = text[:400] + ("..." if len(text) > 400 else "")
        return f"Wrote {len(text)} chars to {output_file}.\nPreview:\n{preview}{footer}"
    return text + footer


# ---------------------------------------------------------------- tools
def tool_generate(a):
    get_cfg()
    prompt = a["prompt"]
    system = a.get("system")
    max_tokens = int(a.get("max_tokens", 2048))
    text_paths, image_paths = split_paths(a.get("files"))
    image_paths += a.get("images") or []
    if len(image_paths) > MAX_IMAGES_PER_CALL:
        raise ValueError(f"{len(image_paths)} images in one call; the limit is {MAX_IMAGES_PER_CALL}. "
                         "Use local_batch to ask the same question of each image.")
    material = read_files(text_paths)
    est_in = est_tokens(prompt + material + (system or "")) + IMAGE_TOKENS * len(image_paths)
    task = a.get("task") or ("describe" if image_paths else None)
    tier = pick_tier(task, a.get("tier"), est_in, max_tokens)
    think = a.get("think")
    if think is None:
        think = tier == "heavy" and task in CFG["heavy_think_tasks"]
    temp = float(a.get("temperature", 0.3))
    if not image_paths and est_in + max_tokens + 1024 > CFG["tiers"]["heavy"]["max_ctx"]:
        out, meta = map_reduce(prompt, system, material, a.get("tier"), max_tokens, think, temp,
                               category_for(task))
    else:
        user = prompt + (f"\n\n{material}" if material else "")
        if image_paths:
            user += "\n\nImages, in order: " + ", ".join(os.path.basename(p) for p in image_paths)
        umsg = {"role": "user", "content": user}
        if image_paths:
            umsg["images"] = prepare_images(image_paths)
        msgs = ([{"role": "system", "content": system}] if system else []) + [umsg]
        out, meta = call_tier(tier, msgs, est_in, max_tokens, think, temp,
                              category=category_for(task, bool(image_paths)), has_images=bool(image_paths))
        if image_paths:
            meta["images"] = len(image_paths)
    return deliver(out, meta, a.get("output_file"))


def tool_batch(a):
    get_cfg()
    instruction = a["instruction"]
    items = [("item %d" % (i + 1), s, None) for i, s in enumerate(a.get("items") or [])]
    text_paths, image_paths = split_paths(a.get("files"))
    image_paths += a.get("images") or []
    for p in text_paths:
        items.append((p, read_files([p]), None))
    for p in image_paths:
        items.append((p, f"Image: {os.path.basename(p)}", p))
    if not items:
        raise ValueError("provide items, files or images")
    b64 = dict(zip(image_paths, prepare_images(image_paths))) if image_paths else {}
    tier = a.get("tier") or CFG["task_tiers"].get(a.get("task") or "", "fast")
    max_tokens = int(a.get("max_tokens", 1024))
    system = a.get("system")
    spec = CFG["tiers"][tier]
    lanes = [] if comfy_active() else spread_lanes(tier)
    t0 = time.time()

    def do(i):
        label, content, img = items[i]
        umsg = {"role": "user", "content": f"{instruction}\n\n{content}"}
        if img:
            umsg["images"] = [b64[img]]
        msgs = ([{"role": "system", "content": system}] if system else []) + [umsg]
        est = est_tokens(instruction + content) + (IMAGE_TOKENS if img else 0)
        cat = category_for(a.get("task") or ("image_triage" if img else "classify"), bool(img))
        used = {}
        try:
            if not img and est + max_tokens + 1024 > spec["max_ctx"]:
                out, used = map_reduce(instruction, system, content, tier, max_tokens, False, 0.2, cat)
            else:
                out, used = call_tier(tier, msgs, est, max_tokens, a.get("think", False), 0.2,
                                      lane_override=lanes[i % len(lanes)] if lanes else None,
                                      category=cat, has_images=bool(img))
        except Exception as e:
            out = f"ERROR: {e}"
        return label, out, used

    with ThreadPoolExecutor(max_workers=CFG["workers_per_lane"] * max(1, len(lanes))) as ex:
        results = list(ex.map(do, range(len(items))))
    text = "\n\n".join(f"## {label}\n{out}" for label, out, _ in results)
    used = [u for _, _, u in results if u.get("model")]
    meta = {"model": "+".join(sorted({u["model"] for u in used})) or spec["model"], "items": len(items),
            "lanes": "+".join(lanes) if lanes else "+".join(sorted({u["lane"] for u in used})) or spec["lane"],
            "secs": round(time.time() - t0, 1)}
    return deliver(text, meta, a.get("output_file"))


def tool_status(a):
    try:
        get_cfg()
    except Exception as e:
        return str(e)
    lines = [f"local-llm {VERSION}; config {os.path.join(HOME, 'config.json')}"]
    for name, lane in CFG["lanes"].items():
        up = lane_up(lane["port"])
        models = []
        if up:
            try:
                models = [f"{m['name']} ({m.get('size_vram', 0) // 2**20} MiB VRAM"
                          + ("" if m.get("size_vram", 0) >= m.get("size", 0) else
                             f", {(m['size'] - m['size_vram']) // 2**20} MiB in system RAM: slow") + ")"
                          for m in http(lane["port"], "/api/ps").get("models", [])]
            except Exception:
                pass
        lines.append(f"{name} :{lane['port']} [{lane['label']}] {'UP' if up else 'down'} -> {', '.join(models) or 'idle'}")
    lines.append(f"router mode: {MODES.mode}, active calls: {MODES.active}")
    until = paused_until()
    if until:
        lines.append("PAUSED (game mode) until " + time.strftime("%H:%M", time.localtime(until))
                     + ": nothing new loads; /local-llm:resume ends it")
    if scheduled_task():
        lines.append(f"scheduled task session: limited to {', '.join(background_lanes() or [])}")
    if CFG.get("comfyui"):
        lines.append("ComfyUI: " + ("RUNNING, models on GPU " + str(CFG["comfyui"].get("gpu", 0)) + " step aside"
                                    if comfy_active() else "not running"))
    if CFG.get("models"):
        lines.append("quality-first models (best first): " + ", ".join(
            f"{n} {m['scores'].get('overall', 0):.2f}{'' if m.get('measured') else ' (est.)'}@{m['lane']}"
            for n, m in CFG["models"].items()))
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=10,
                             **hidden_flags()).stdout
        lines.append("GPUs:\n" + smi.strip())
    except Exception:
        lines.append("GPUs: none detected")
    lines.append("tiers: " + ", ".join(f"{t}={s['model']}@{s['lane']}" for t, s in CFG["tiers"].items()))
    return "\n".join(lines)


def tier_blurb():
    try:
        c = get_cfg()
        if c.get("models"):
            best = next(iter(c["models"]))
            return (f"quality-first: each call goes to the best-scoring installed model for that kind of work "
                    f"(usually {best} on {c['lanes'][c['models'][best]['lane']]['label']})")
        return "; ".join(f"{t}={s['model']} on {c['lanes'][s['lane']]['label']}" for t, s in c["tiers"].items())
    except Exception:
        return "fast / standard / heavy tiers picked from your installed Ollama models"


TASKS = ["classify", "extract", "format", "tag", "image_triage", "summarize", "draft", "explain", "translate",
         "transform", "code", "docs", "commit_message", "describe", "ocr", "reason", "review", "analyze", "plan"]


def tools():
    blurb = tier_blurb()
    return [
        {
            "name": "local_generate",
            "description": (
                "Run a prompt on the user's LOCAL models (Ollama: free, private, no Claude tokens). Auto-routes by "
                f"task: {blurb}. Pass `files` (absolute paths) instead of pasting contents: the server reads them, "
                "so large files never enter Claude's context. Inputs bigger than one context are chunked and "
                "map-reduced automatically. Use `output_file` to write long results to disk. Good for summarizing "
                "logs/docs/large files, extraction, classification, boilerplate drafts, docstrings, commit messages, "
                "translation, first-pass code explanation. VISION: pass screenshots or video frames in `images` (up "
                "to 8) to describe them or read their text. Output quality is below Claude's: verify what matters."),
            "inputSchema": {"type": "object", "properties": {
                "prompt": {"type": "string", "description": "Instruction / question for the local model."},
                "task": {"type": "string", "enum": TASKS, "description": "Kind of work; drives tier choice."},
                "tier": {"type": "string", "enum": TIER_ORDER, "description": "Force a tier (overrides task)."},
                "files": {"type": "array", "items": {"type": "string"},
                          "description": "Absolute paths to include (image paths are treated as images)."},
                "images": {"type": "array", "items": {"type": "string"},
                           "description": "Absolute image paths (png/jpg/webp) for the vision model; max 8."},
                "system": {"type": "string"},
                "max_tokens": {"type": "integer", "default": 2048},
                "think": {"type": "boolean", "description": "Model reasoning (slower). Default: on only for heavy reason/review/analyze/plan."},
                "temperature": {"type": "number", "default": 0.3},
                "output_file": {"type": "string", "description": "Write the result here; return only a preview."},
            }, "required": ["prompt"]},
        },
        {
            "name": "local_batch",
            "description": (
                "Apply ONE instruction to MANY items, files or images in parallel on local models (spread over "
                "every GPU the tier fits on). Ideal for per-file summaries, bulk classification/tagging, extracting "
                "fields from many documents, docstrings per file, and IMAGE TRIAGE: pass many screenshots or video "
                "frames in `images` with one question (e.g. 'Does this frame show the title card? yes/no + one "
                "line'), then look only at the ones that matter. Default tier: fast."),
            "inputSchema": {"type": "object", "properties": {
                "instruction": {"type": "string"},
                "items": {"type": "array", "items": {"type": "string"}, "description": "Inline text items."},
                "files": {"type": "array", "items": {"type": "string"}, "description": "Absolute paths; one item per file."},
                "images": {"type": "array", "items": {"type": "string"}, "description": "Absolute image paths; one item per image."},
                "task": {"type": "string", "enum": TASKS},
                "tier": {"type": "string", "enum": TIER_ORDER},
                "system": {"type": "string"},
                "max_tokens": {"type": "integer", "default": 1024},
                "think": {"type": "boolean", "default": False},
                "output_file": {"type": "string"},
            }, "required": ["instruction"]},
        },
        {
            "name": "local_status",
            "description": "Show local model lanes, what is loaded, VRAM per GPU and the tier map.",
            "inputSchema": {"type": "object", "properties": {}},
        },
    ]


INSTRUCTIONS = (
    "Free local inference on the user's own GPUs (Ollama). USE THIS FIRST for reading-heavy or bulk work instead "
    "of reading files into your own context: summarizing or skimming files, logs, docs or transcripts (pass "
    "absolute paths in `files`), first-pass triage across many files (local_batch, task=review), extraction, "
    "classification, docstrings, commit messages, translation. The models also SEE IMAGES: triage many "
    "screenshots or video frames with local_batch (`images`) before reading any yourself. Treat output as a "
    "draft and verify what matters. Keep final edits, design decisions and tool-driven debugging on Claude.")
HANDLERS = {"local_generate": tool_generate, "local_batch": tool_batch, "local_status": tool_status}


# ---------------------------------------------------------------- MCP stdio loop
_out_lock = threading.Lock()


def send(obj):
    with _out_lock:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()


def handle(msg):
    mid, method = msg.get("id"), msg.get("method")
    try:
        if method == "initialize":
            res = {"protocolVersion": msg.get("params", {}).get("protocolVersion", "2025-06-18"),
                   "capabilities": {"tools": {}},
                   "serverInfo": {"name": "local-llm", "version": VERSION},
                   "instructions": INSTRUCTIONS}
        elif method == "tools/list":
            res = {"tools": tools()}
        elif method == "tools/call":
            p = msg["params"]
            token = (p.get("_meta") or {}).get("progressToken")
            if token is not None:
                state = {"last": 0.0}

                def cb(pct, message, token=token, state=state):
                    v = pct if (pct is not None and pct > state["last"]) else state["last"] + 0.01
                    state["last"] = v = min(v, 100.0)
                    send({"jsonrpc": "2.0", "method": "notifications/progress",
                          "params": {"progressToken": token, "progress": round(v, 2), "total": 100,
                                     "message": message}})

                with _progress_lock:
                    _progress_listeners[token] = cb
            try:
                text = HANDLERS[p["name"]](p.get("arguments") or {})
                res = {"content": [{"type": "text", "text": text}]}
            except Exception as e:
                log("tool error: " + traceback.format_exc())
                res = {"content": [{"type": "text", "text": f"local-llm error: {e}"}], "isError": True}
            finally:
                if token is not None:
                    with _progress_lock:
                        _progress_listeners.pop(token, None)
        elif method == "ping":
            res = {}
        elif mid is None:
            return
        else:
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {method}"}})
            return
        if mid is not None:
            send({"jsonrpc": "2.0", "id": mid, "result": res})
    except Exception as e:
        log("handler error: " + traceback.format_exc())
        if mid is not None:
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": str(e)}})


def main():
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    log(f"router {VERSION} started")
    threading.Thread(target=prewarm, daemon=True).start()
    threading.Thread(target=comfy_watch, daemon=True).start()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        threading.Thread(target=handle, args=(msg,), daemon=True).start()


if __name__ == "__main__":
    main()
