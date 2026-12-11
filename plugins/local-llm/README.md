# local-llm: offload Claude Code's grunt work to your own GPUs

A Claude Code plugin that sends bulk, reading-heavy work to local [Ollama](https://ollama.com) models
running on your own GPUs. That covers summarizing big files and logs, first-pass code-review triage,
extraction, classification, commit-message and docstring drafts, and questions about screenshots or video
frames. Claude spends its tokens on the parts that need Claude, file contents stay on your machine, and the
local work costs nothing.

## What you get

- **Three MCP tools**, loaded in every session:
  - `local_generate`: one prompt, optionally with `files` and `images`.
  - `local_batch`: one instruction over many items, files or images, run in parallel.
  - `local_status`: what is loaded and where.
- **Automatic tiers.** Setup picks three of your installed models:
  - **fast**, about 4B, for classify, extract, tag and image triage
  - **standard**, about 9B, for summarize, explain, draft, docs and OCR
  - **heavy**, the largest model your GPUs can hold, for review, analyze and plan
- **Multi-GPU aware.** With two or more NVIDIA cards, the fast and standard models each get their own card,
  through extra `ollama serve` instances pinned to one GPU each. Batches fan out over every card. The heavy
  model is split across all cards, and the router evicts the small models first so they never fight over
  VRAM. With one GPU or none, everything runs on your normal Ollama.
- **Big inputs just work.** Files larger than a model's context are chunked and map-reduced automatically.
  Pass paths, not contents.
- **Warm when you need it.** The everyday models load when a Claude session starts. They unload after 60
  minutes idle. On Windows a small progress window shows cold loads, so nothing looks frozen.
- **A skill** that tells Claude when to offload, for example before reading more than 3 files, reviewing a
  whole project, reading long logs, or looking at a pile of screenshots. It also tells Claude what to keep
  for itself.
- **Commands:**
  - `/local-llm:setup`: detect hardware and models, then write the config
  - `/local-llm:status`: show what is loaded and where
  - `/local-llm:unload`: free your GPUs and pause pre-loading for 4 hours

## Requirements

- Claude Code with plugin support.
- [Ollama](https://ollama.com/download) installed, with at least one chat model pulled. Recommended:
  ```
  ollama pull qwen3.5:4b
  ollama pull qwen3.5:9b
  ```
  Add a bigger model for the heavy tier if your VRAM allows, such as `qwen3.6` on 24 GB or more across
  your cards. The qwen3.5 models also read images.
- Python 3.10+ on your PATH as `python`. Only the standard library is used.
- Platform support:
  - **Tested on Windows 11 with NVIDIA GPUs.**
  - macOS and Linux should work for single-GPU or CPU setups, but are untested. On those, the progress
    window and image downscaling are skipped (install Pillow to get downscaling).
  - AMD GPUs run through your normal Ollama, but the per-GPU lanes are NVIDIA-only.

## Install

In Claude Code:

```
/plugin marketplace add dontbenot-rock/local-llm-router
/plugin install local-llm@local-llm-router
/local-llm:setup
```

Setup prints the tier table and any suggestions, such as a missing size class or no vision model. It never
downloads models for you. If you skip setup, the first tool call runs it automatically.

On Windows, `/local-llm:setup --shortcut` also adds an **Unload local models** shortcut to your Desktop.

## Configuration

Setup writes `config.json` to a per-user folder that survives plugin updates:

- Windows: `%LOCALAPPDATA%\claude-local-llm\`
- macOS: `~/Library/Application Support/claude-local-llm/`
- Linux: `~/.local/share/claude-local-llm/`

Set `LOCAL_LLM_HOME` to use a different folder. Edit the file to change the models, the task-to-tier map,
`keep_alive`, `prewarm_tiers`, or `cold_load_ui` (`"popup"` or `"off"`). Re-running setup backs up the old
file to `config.json.bak`.

Logs: `router.log`, plus one `lane-gpuN.log` per GPU lane, are in the same folder.

## How the GPUs are used

| Lane | Port | Sees | Used for |
|---|---|---|---|
| `main` | 11434 | your own Ollama, every GPU | heavy tier (and everything on 1-GPU / CPU machines) |
| `gpu0`, `gpu1`, ... | 11435+ | one GPU each (`CUDA_VISIBLE_DEVICES`) | fast / standard tiers, parallel batches |

The lane servers share your Ollama model library, so nothing is downloaded twice. They run hidden and keep
running after Claude exits. Each model unloads after `keep_alive` with no use. On the main Ollama, the
router only ever unloads the heavy model it loaded itself, never your other models.

## Safety

- Everything talks only to `127.0.0.1`.
- `/local-llm:unload` only asks Ollama to unload models. It never kills processes.
- Treat local output as a draft. The skill tells Claude to verify facts and never paste local code
  unreviewed.

## License

MIT
