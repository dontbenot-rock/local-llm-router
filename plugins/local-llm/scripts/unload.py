"""Safely unload the local models from your GPUs. Run with pythonw.exe on Windows (no console window).

- Only asks Ollama to unload (keep_alive=0); never kills processes.
- Every request has a short timeout, so it cannot hang.
- Pauses the router's pre-loading for `prewarm_pause_hours` so new Claude sessions don't reload the
  models straight away (on-demand local-llm calls still load what they need).
- Single instance: a second click while it's running does nothing.
- Shows a small window with the result for a few seconds.
"""
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from llmhome import home, load_config  # noqa: E402

HOME = home()
LOCK = os.path.join(HOME, "unload.lock")
PAUSE = os.path.join(HOME, "prewarm_paused_until")


def cfg():
    return load_config() or {}


def ports():
    lanes = cfg().get("lanes") or {"main": {"port": 11434, "label": "your Ollama"}}
    return {l["port"]: l["label"] for l in lanes.values()}


def req(port, path, body=None, timeout=5):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8") or "{}")


def unload():
    lines, errors = [], []
    for port, label in ports().items():
        try:
            models = req(port, "/api/ps", timeout=3).get("models", [])
        except Exception:
            continue  # instance not running: nothing loaded there
        for m in models:
            name = m.get("name")
            gb = m.get("size_vram", 0) / 2**30
            try:
                req(port, "/api/generate", {"model": name, "keep_alive": 0}, timeout=30)
                lines.append(f"Unloaded {name} from {label} ({gb:.1f} GB)")
            except Exception as e:
                errors.append(f"{name} on {label}: {e}")
    return lines, errors


def pause_prewarm(hours):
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


def main():
    # single instance
    try:
        if os.path.exists(LOCK) and time.time() - os.path.getmtime(LOCK) > 120:
            os.remove(LOCK)
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except FileExistsError:
        return
    try:
        lines, errors = unload()
        hours = float(cfg().get("prewarm_pause_hours", 4))
        until = pause_prewarm(hours) if hours > 0 else None
        if lines:
            title = "Local models unloaded"
            text = "\n".join(lines)
        else:
            title = "No local models were loaded"
            text = "Nothing to unload."
        if until:
            text += f"\nPre-loading paused until {until} (models still load if a Claude task needs them)."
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
