"""Shared paths and small helpers for the local-llm plugin (router, setup, unload)."""
import json
import os
import sys

IS_WIN = os.name == "nt"
SERVER_DIR = os.path.dirname(os.path.abspath(__file__))


def home():
    """Per-user data folder: config, logs, locks. Lives outside the plugin so updates keep it."""
    d = os.environ.get("LOCAL_LLM_HOME")
    if not d:
        if IS_WIN:
            d = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "claude-local-llm")
        elif sys.platform == "darwin":
            d = os.path.expanduser("~/Library/Application Support/claude-local-llm")
        else:
            d = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"),
                             "claude-local-llm")
    os.makedirs(d, exist_ok=True)
    return d


def config_path():
    return os.path.join(home(), "config.json")


def load_config():
    try:
        with open(config_path(), encoding="utf-8-sig") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def hidden_flags():
    """subprocess kwargs that keep console windows from appearing on Windows."""
    return {"creationflags": 0x08000000} if IS_WIN else {}
