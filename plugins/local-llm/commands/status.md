---
description: Show which local models are loaded, on which GPU, and the tier map
---
Call the `local_status` tool from the local-llm MCP server and show its output to the user as a short table: lane, GPU, loaded models, VRAM. If the server reports it is not set up, tell the user to run `/local-llm:setup`.
