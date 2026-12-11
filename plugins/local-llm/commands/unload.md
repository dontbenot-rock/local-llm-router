---
description: Unload the local Ollama models from your GPUs and pause pre-loading for a few hours
allowed-tools: Bash(python:*)
---
Run:

```
python "${CLAUDE_PLUGIN_ROOT}/scripts/unload.py" --quiet
```

Report what it unloaded in one or two lines. It only asks Ollama to unload (never kills processes). Pre-loading for new sessions stays paused for `prewarm_pause_hours` (default 4), but a local-llm call still loads what it needs.
