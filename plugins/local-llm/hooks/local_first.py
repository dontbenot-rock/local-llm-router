"""PreToolUse hook (matcher: Read): send big reads through the local models before Claude spends tokens on them.

- Large text file read whole (no offset/limit): deny ONCE with a line-numbered outline plus a short summary
  from the warm local model. Claude then reads only the ranges it needs; reading the same file again is
  allowed (it may really need all of it, e.g. for a broad edit).
- A burst of images (4th image within 5 minutes in one session): deny ONCE with a nudge to triage the rest
  with local_batch. Then image reads pass freely for 15 minutes, and a retried image always passes.
- Everything else passes untouched. Any error, timeout or cold model -> pass (fail open, never block work).
Decisions are logged to hook.log in the plugin's data folder. Set LOCAL_FIRST_OFF=1 to turn the hook off.
"""
import json
import os
import re
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from llmhome import home, load_config  # noqa: E402

ROOT = home()
STATE_DIR = os.path.join(ROOT, "hook-state")
LOG = os.path.join(ROOT, "hook.log")
TOOL = "mcp__plugin_local-llm_local-llm__"

TEXT_LINES = 800            # outline files longer than this...
TEXT_BYTES = 60_000         # ...or bigger than this
MAX_BYTES = 5_000_000       # don't touch anything huge/binary-ish beyond this
SUMMARY_HEAD_CHARS = 10_000   # opening of the file; the outline covers the rest

SUMMARY_TIMEOUT = 35
IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
SKIP_EXT = (".pdf", ".ipynb", ".svg") + IMG_EXT
IMG_BURST, IMG_WINDOW, IMG_QUIET = 4, 300, 900
RETRY_WINDOW = 1800

OUTLINE_RE = re.compile(
    r"^\s{0,8}(?:export\s+)?(?:async\s+)?(?:def |class |function |interface |type |enum |struct |impl |fn |func |"
    r"(?:public|private|protected|static)\s|(?:const|let|var)\s+[A-Za-z_$][\w$]*\s*=\s*(?:async\s*)?(?:\(|function)|"
    r"#{1,4} |[A-Za-z_][\w.-]*\s*:\s*$|\[[^\]]+\]\s*$|@app\.|@router\.|CREATE |ALTER )")


def log(msg):
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
    except OSError:
        pass


def state(session):
    os.makedirs(STATE_DIR, exist_ok=True)
    p = os.path.join(STATE_DIR, re.sub(r"[^\w-]", "_", session or "none") + ".json")
    try:
        s = json.load(open(p, encoding="utf-8"))
    except Exception:
        s = {}
    return p, s


def save(p, s):
    try:
        json.dump(s, open(p, "w", encoding="utf-8"))
    except OSError:
        pass
    # prune state files older than a day
    try:
        for f in os.listdir(STATE_DIR):
            fp = os.path.join(STATE_DIR, f)
            if time.time() - os.path.getmtime(fp) > 86400:
                os.remove(fp)
    except OSError:
        pass


def deny(reason):
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                             "permissionDecision": "deny",
                                             "permissionDecisionReason": reason}}))
    sys.exit(0)


def cfg():
    try:
        return load_config()
    except Exception:
        return None


def http(port, path, body=None, timeout=5):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def local_summary(path, text, hits):
    """Short summary from whichever configured model is already loaded, best first (never cold-loads)."""
    c = cfg()
    if not c:
        return None
    cands = [{"model": n, "lane": m["lane"], "max_ctx": m["ctx"]} for n, m in (c.get("models") or {}).items()] \
        or [c["tiers"][t] for t in ("heavy", "standard", "fast")]
    spec = None
    for cand in cands:
        try:
            port = c["lanes"][cand["lane"]]["port"]
            if cand["model"] in [m["name"] for m in http(port, "/api/ps", timeout=2).get("models", [])]:
                spec = cand
                break
        except Exception:
            continue
    if not spec:
        return None
    try:
        body = {"model": spec["model"], "stream": False, "think": False, "keep_alive": c.get("keep_alive", "60m"),
                "options": {"num_ctx": spec["max_ctx"], "num_predict": 300, "temperature": 0.2},
                "messages": [{"role": "user", "content":
                              f"File: {os.path.basename(path)} ({text.count(chr(10)) + 1} lines)\nOpening:\n```\n"
                              f"{text[:SUMMARY_HEAD_CHARS]}\n```\nOutline of the whole file (line: text):\n"
                              + "\n".join(f"{n}: {t.strip()[:80]}" for n, t in hits[:150]) + "\n\n"
                              "In at most 5 short sentences: what this file is for, its main parts, and anything "
                              "unusual. No preamble."}]}
        r = http(port, "/api/chat", body, timeout=SUMMARY_TIMEOUT)
        return (r.get("message") or {}).get("content", "").strip() or None
    except Exception as e:
        log(f"summary skipped: {e}")
        return None


def outline(lines, limit=120):
    hits = [(i + 1, l.rstrip()[:110]) for i, l in enumerate(lines) if OUTLINE_RE.match(l)]
    if len(hits) > limit:  # keep the shallowest entries
        hits.sort(key=lambda h: (len(h[1]) - len(h[1].lstrip()), h[0]))
        hits = sorted(hits[:limit])
    return hits


def handle_text(sess_p, s, path, inp):
    try:
        size = os.path.getsize(path)
    except OSError:
        return
    if size < TEXT_BYTES // 3 or size > MAX_BYTES:
        return
    with open(path, "rb") as f:
        raw = f.read()
    if b"\0" in raw[:8192]:
        return  # binary
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if len(lines) < TEXT_LINES and size < TEXT_BYTES:
        return
    key = "text:" + os.path.normcase(os.path.abspath(path))
    seen = s.setdefault("seen", {})
    if time.time() - seen.get(key, 0) < RETRY_WINDOW:
        log(f"pass retry {path}")
        return  # second request for the whole file: Claude decided it needs it
    seen[key] = time.time()
    save(sess_p, s)
    t0 = time.time()
    hits = outline(lines)
    summary = local_summary(path, text, hits)
    parts = [f"[local-first] {path} is {len(lines):,} lines ({size // 1024} KB). Not loaded in full yet, to save "
             "context. Read only the line ranges you need with offset/limit (they are not blocked). If you "
             "genuinely need the whole file (e.g. a broad edit), Read it again with the same arguments and it "
             "will go through."]
    if summary:
        parts.append("Local model summary (draft, verify):\n" + summary)
    if hits:
        parts.append("Outline (line: text):\n" + "\n".join(f"{n}: {t.strip()}" for n, t in hits))
    else:
        parts.append(f"No structural outline found. Consider {TOOL}local_generate with "
                     f"files=[\"{path}\"] and a specific question (task=extract).")
    log(f"deny text {path} lines={len(lines)} summary={'y' if summary else 'n'} outline={len(hits)} "
        f"{time.time() - t0:.1f}s")
    deny("\n\n".join(parts))


def handle_image(sess_p, s, path):
    now = time.time()
    key = "img:" + os.path.normcase(os.path.abspath(path))
    seen = s.setdefault("seen", {})
    recent = [t for t in s.get("imgs", []) if now - t < IMG_WINDOW]
    recent.append(now)
    s["imgs"] = recent
    quiet_until = s.get("img_quiet_until", 0)
    if key in seen or now < quiet_until or len(recent) < IMG_BURST:
        save(sess_p, s)
        return
    seen[key] = now
    s["img_quiet_until"] = now + IMG_QUIET
    save(sess_p, s)
    folder = os.path.dirname(path)
    log(f"deny image-burst {path} ({len(recent)} in {IMG_WINDOW}s)")
    deny(f"[local-first] This is image #{len(recent)} in a few minutes. For a set of frames/screenshots, triage "
         f"them on the local GPUs first: call {TOOL}local_batch with images=[absolute paths] (e.g. the "
         f"relevant files in {folder}) and ONE specific question per image (e.g. 'Is the caption fully on screen? "
         "yes/no + why'). Then Read only the images it flags or where the answer is unclear. If you need to see "
         "this image yourself (visual judgment, design check), Read it again: retries and the next 15 minutes of "
         "image reads go through.")


def main():
    try:
        ev = json.load(sys.stdin)
    except Exception:
        return
    if ev.get("tool_name") != "Read" or os.environ.get("LOCAL_FIRST_OFF"):
        return
    inp = ev.get("tool_input") or {}
    path = inp.get("file_path") or ""
    if not path or not os.path.isfile(path):
        return
    low = path.lower()
    sess_p, s = state(ev.get("session_id"))
    if low.endswith(IMG_EXT):
        handle_image(sess_p, s, path)
        return
    if inp.get("offset") or inp.get("limit") or low.endswith(SKIP_EXT):
        return
    # Claude's own instruction/memory files must always load verbatim
    base = os.path.basename(low)
    if base in ("claude.md", "memory.md", "skill.md") or os.sep + ".claude" + os.sep in os.path.normcase(path):
        return
    handle_text(sess_p, s, path, inp)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:  # fail open
        log(f"hook error: {e}")
