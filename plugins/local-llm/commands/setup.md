---
description: Detect your GPUs and Ollama models and configure the local-llm router
argument-hint: "[--dry-run] [--speed] [--shortcut]"
allowed-tools: Bash(python:*)
---
Run the local-llm setup script and report the result to the user:

```
python "${CLAUDE_PLUGIN_ROOT}/scripts/setup.py" $ARGUMENTS
```

Then:
- Show the models it printed (score, GPU, context) in a short list, best first. Mention that calls go to the best model for each kind of work.
- If it printed `Note:` lines, explain each in one sentence. Suggested `ollama pull` commands are the user's to run; do not run them yourself, since they download several GB.
- If setup failed (Ollama missing, no models), say exactly what the user needs to do and stop.
- If it succeeded and the config changed, tell the user to run `/mcp` and reconnect `local-llm` (or start a new session) so the router picks up the new config.
- On Windows, offer `--shortcut`, which puts an "Unload local models" shortcut on the Desktop, if they did not pass it.
