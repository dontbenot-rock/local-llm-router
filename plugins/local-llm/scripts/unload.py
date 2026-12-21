"""Free the GPUs: unload every local model, then pause local models (game mode). Run with pythonw.exe on Windows.

- Unloads from every running Ollama (on Windows found by process, so other apps' private instances count too),
  LM Studio (via its `lms` CLI) and ComfyUI (its /free endpoint).
- Only asks each app to unload; never kills processes. Every request has a short timeout, so it cannot hang.
- Then pauses local models for `prewarm_pause_hours`: the router neither pre-loads nor loads anything on demand
  (Claude does the work itself) until the pause ends. `unload.py --resume` ("Resume local models") ends it early.
- Single instance: a second click while it's running does nothing.
- Shows a small window with the result for a few seconds (`--quiet` skips it).
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from llmhome import IS_WIN, home, load_config  # noqa: E402

HOME = home()
DEFAULT_PORTS = {11434: "your Ollama"}
LOCK = os.path.join(HOME, "unload.lock")
PAUSE = os.path.join(HOME, "prewarm_paused_until")   # name kept from 1.0: the router reads it
LMS = os.path.join(os.path.expanduser("~"), ".lmstudio", "bin", "lms.exe" if IS_WIN else "lms")
NO_WINDOW = 0x08000000 if IS_WIN else 0


def cfg():
    try:
        return load_config() or {}
    except Exception:
        return {}


def req(url, body=None, timeout=5):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8") or "{}")


def run(cmd, timeout):
    kw = {"creationflags": NO_WINDOW} if IS_WIN else {}
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)


def ollama_ports():
    """Every port an ollama process listens on, labelled from the router's config where it can be."""
    labels = dict(DEFAULT_PORTS)
    for name, lane in (cfg().get("lanes") or {}).items():
        labels[int(lane["port"])] = lane.get("label") or name
    found = set(labels)
    if not IS_WIN:
        return {p: labels[p] for p in sorted(found)}
    try:
        ps = ("Get-NetTCPConnection -State Listen | Where-Object { (Get-Process -Id $_.OwningProcess "
              "-ErrorAction SilentlyContinue).ProcessName -eq 'ollama' } | ForEach-Object { $_.LocalPort }")
        out = run(["powershell.exe", "-NoProfile", "-Command", ps], 15).stdout
        found |= {int(x) for x in out.split() if x.isdigit()}
    except Exception:
        pass
    return {p: labels.get(p, f"Ollama on port {p} (another app's)") for p in sorted(found)}


def unload_ollama(lines, errors):
    for port, label in ollama_ports().items():
        try:
            models = req(f"http://127.0.0.1:{port}/api/ps", timeout=3).get("models", [])
        except Exception:
            continue  # not an Ollama API, or not running: nothing loaded there
        for m in models:
            name = m.get("name")
            gb = m.get("size_vram", 0) / 2**30
            try:
                req(f"http://127.0.0.1:{port}/api/generate", {"model": name, "keep_alive": 0}, timeout=30)
                lines.append(f"Unloaded {name} from {label} ({gb:.1f} GB)")
            except Exception as e:
                errors.append(f"{name} on {label}: {e}")


def unload_lm_studio(lines, errors):
    if not os.path.isfile(LMS):
        return
    try:
        if IS_WIN:
            running = "LM Studio.exe" in run(["tasklist", "/FI", "IMAGENAME eq LM Studio.exe", "/NH"], 10).stdout
        else:
            running = run(["pgrep", "-f", "LM Studio"], 10).returncode == 0
    except Exception:
        running = False
    if not running:
        return  # don't let `lms` start LM Studio's server just to find nothing loaded
    try:
        loaded = run([LMS, "ps"], 20).stdout
        if "No models" in loaded or not loaded.strip():
            return
        r = run([LMS, "unload", "--all"], 30)
        if r.returncode == 0:
            lines.append("Unloaded LM Studio's models")
        else:
            errors.append("LM Studio: " + (r.stderr or r.stdout).strip()[:150])
    except Exception as e:
        errors.append(f"LM Studio: {e}")


def unload_comfyui(lines, errors):
    url = ((cfg().get("comfyui") or {}).get("url") or "http://127.0.0.1:8188").rstrip("/")
    try:
        req(url + "/system_stats", timeout=1)
    except Exception:
        return  # not running
    try:
        urllib.request.urlopen(urllib.request.Request(
            url + "/free", json.dumps({"unload_models": True, "free_memory": True}).encode(),
            {"Content-Type": "application/json"}), timeout=15).close()
        lines.append("Freed ComfyUI's models and GPU cache")
    except Exception as e:
        errors.append(f"ComfyUI: {e}")


def pause(hours):
    until = time.time() + hours * 3600
    with open(PAUSE, "w") as f:
        f.write(str(until))
    return time.strftime("%H:%M", time.localtime(until))


def show(title, text, seconds=7):
    try:
        import tkinter as tk
    except Exception:
        return
    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.configure(bg="#202024")
    tk.Frame(root, bg="#d97757", width=4).pack(side="left", fill="y")
    body = tk.Frame(root, bg="#202024", padx=14, pady=10)
    body.pack(side="left", fill="both")
    tk.Label(body, text=title, fg="white", bg="#202024", font=("Segoe UI Semibold", 10), anchor="w").pack(fill="x")
    tk.Label(body, text=text, fg="#c8c8c8", bg="#202024", font=("Segoe UI", 9), justify="left", anchor="w").pack(fill="x")
    root.update_idletasks()
    w, h = root.winfo_width(), root.winfo_height()
    root.geometry(f"+{root.winfo_screenwidth() - w - 16}+{root.winfo_screenheight() - h - 60}")
    root.bind("<Button-1>", lambda e: root.destroy())
    root.after(seconds * 1000, root.destroy)
    root.mainloop()


def resume():
    was = os.path.exists(PAUSE)
    try:
        os.remove(PAUSE)
    except FileNotFoundError:
        pass
    return ("Local models resumed", "Claude can load local models again; the next session pre-loads the best one."
            if was else "Local models weren't paused.")


def main():
    try:
        if os.path.exists(LOCK) and time.time() - os.path.getmtime(LOCK) > 120:
            os.remove(LOCK)
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except FileExistsError:
        return
    try:
        if "--resume" in sys.argv:
            title, text = resume()
        else:
            lines, errors = [], []
            unload_ollama(lines, errors)
            unload_lm_studio(lines, errors)
            unload_comfyui(lines, errors)
            hours = float(cfg().get("prewarm_pause_hours", 4))
            title = "Local models unloaded" if lines else "No local models were loaded"
            text = "\n".join(lines) if lines else "Nothing to unload."
            if hours > 0:
                text += (f"\nPaused until {pause(hours)}: nothing loads, not even for Claude tasks. "
                         "Run \"Resume local models\" to end it sooner.")
            if errors:
                title = "Unload finished with problems"
                text += "\n" + "\n".join(errors)
        print(title + "\n" + text)
        if "--quiet" not in sys.argv:
            show(title, text)
    finally:
        try:
            os.remove(LOCK)
        except Exception:
            pass


if __name__ == "__main__":
    main()
