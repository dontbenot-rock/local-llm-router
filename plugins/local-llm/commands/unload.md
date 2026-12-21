---
description: Free your GPUs (Ollama, LM Studio, ComfyUI) and pause local models for a few hours, e.g. to play a game
allowed-tools: Bash(python:*)
---
Run:

```
python "${CLAUDE_PLUGIN_ROOT}/scripts/unload.py" --quiet
```

Report what it unloaded in one or two lines. It only asks each app to unload (never kills processes): every running Ollama, LM Studio's models, and ComfyUI's models and cache. Then local models stay paused for `prewarm_pause_hours` (default 4): nothing loads, not even for a local-llm call, except scheduled tasks on their own GPU. `/local-llm:resume` ends the pause early.
