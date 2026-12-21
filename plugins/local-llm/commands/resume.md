---
description: End the pause started by /local-llm:unload so local models can load again
allowed-tools: Bash(python:*)
---
Run:

```
python "${CLAUDE_PLUGIN_ROOT}/scripts/unload.py" --resume --quiet
```

Tell the user in one line whether local models were paused and that they can load again now.
