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
- **Quality-first model choice.** Each call goes to the best installed model for that kind of work
  (extraction, comprehension, code, reasoning or vision), using measured scores. Models swap in and out as
  needed, but a loaded model that is nearly as good is kept rather than paying for a swap. See below.
- **Multi-GPU aware.** The big model is split across all your NVIDIA cards. Small models that fit on one
  card get their own `ollama serve` instance pinned to it, and the router evicts one group before loading
  the other so they never fight over VRAM. With one GPU or none, everything runs on your normal Ollama.
- **Steps aside for ComfyUI.** With two or more GPUs, while ComfyUI is running the router frees its GPU
  and calls use the best model on another card. When ComfyUI closes, the big model comes back.
- **Big inputs just work.** Files larger than a model's context are chunked and map-reduced automatically.
  Pass paths, not contents.
- **Warm when you need it.** The best model loads when a Claude session starts. On Windows that happens
  only while Claude, a terminal or an editor has focus and you've used the mouse or keyboard in the last
  10 minutes, so background `claude -p` runs and games in front don't trigger it. Models unload after 60
  minutes idle. On Windows a small progress window shows cold loads, so nothing looks frozen.
- **Game mode.** `/local-llm:unload` (or the **Unload local models** shortcut) frees your GPUs: every
  running Ollama, including other apps' own instances, plus LM Studio's models and ComfyUI's models and
  cache. Then nothing loads for 4 hours, not even for a Claude task; Claude does that work itself.
  `/local-llm:resume` (or **Resume local models**) ends it early.
- **Scheduled tasks stay off your main GPU.** With 2+ GPUs, sessions started by a Claude desktop scheduled
  task only use the cards away from ComfyUI's (GPU 0, usually the one games run on), even in game mode.
- **Local-first reads.** A hook catches Claude reading a big text file whole (over 800 lines or 60 KB).
  The first time, Claude gets a line-numbered outline plus a short summary from the local model, if one
  is already loaded, and reads only the ranges it needs. Reading the same file again goes through.
  Looking at a 4th image within 5 minutes gets one nudge to triage the rest with `local_batch`. Set
  `LOCAL_FIRST_OFF=1` to turn the hook off.
- **A skill** that tells Claude when to offload, for example before reading more than 3 files, reviewing a
  whole project, reading long logs, or looking at a pile of screenshots. It also tells Claude what to keep
  for itself.
- **Commands:**
  - `/local-llm:setup`: detect hardware and models, then write the config
  - `/local-llm:status`: show what is loaded and where, including any part of a model running from
    system RAM
  - `/local-llm:unload`: free your GPUs and pause local models for 4 hours
  - `/local-llm:resume`: end that pause

## Requirements

- Claude Code with plugin support.
- [Ollama](https://ollama.com/download) installed, with at least one chat model pulled. Recommended:
  | Total VRAM | Pull |
  |---|---|
  | 24 GB or more (across all cards) | `qwen3.8:27b`, plus `qwen3.5:9b` for when ComfyUI is running |
  | 12–24 GB | `qwen3.5:9b` |
  | less, or CPU only | `qwen3.5:4b` |

  All of these read images too.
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

Setup prints the models it will use, with their scores, and any suggestions, such as a better model
that would fit your VRAM. It never
downloads models for you. If you skip setup, the first tool call runs it automatically.

`/local-llm:setup --speed` switches to the older speed-first layout: a small model per GPU for quick
jobs, with the big model only for review, analysis and planning.

On Windows, `/local-llm:setup --shortcut` also adds **Unload local models** and **Resume local models**
shortcuts to your Desktop.

**Keep the big model fully in VRAM.** If your Ollama runs with `OLLAMA_NUM_PARALLEL` above 1, each slot
reserves the full context, and a big model can end up partly in system RAM, which is many times slower.
Setup warns about this. Set it to 1 and restart Ollama. On two cards with 28 GB in total, `qwen3.8:27b`
needed 29 GB with 4 slots (8.7 GB went to system RAM, and a short reply took 38 s). With 1 slot it needed
19 GB, all in VRAM, and the same reply took under a second.

## Configuration

Setup writes `config.json` to a per-user folder that survives plugin updates:

- Windows: `%LOCALAPPDATA%\claude-local-llm\`
- macOS: `~/Library/Application Support/claude-local-llm/`
- Linux: `~/.local/share/claude-local-llm/`

Set `LOCAL_LLM_HOME` to use a different folder. Edit the file to change the models (set `"disabled": true` on one to skip it), `swap_margin`,
the `comfyui` URL and GPU, `keep_alive`, `prewarm_tiers`, or `cold_load_ui` (`"popup"` or `"off"`). Re-running setup backs up the old
file to `config.json.bak`.

Logs: `router.log`, `hook.log`, and one `lane-gpuN.log` per GPU lane, are in the same folder.

## How models are chosen

Setup builds a list of every installed chat model that fits your VRAM, each with five scores from
`server/model_scores.json`. Those come from a 46-question known-answer test (December 2026, Q4_K_M):

| Model | Score | Notes |
|---|---|---|
| `qwen3.8:27b` | 46/46 | the default when it fits (about 24 GB with 64K context) |
| `qwen3.6` | 45/46 | mixture-of-experts, faster than qwen3.8 |
| `gemma4:26b` | 44/46 | fastest of the big three; 32K context only |
| `qwen3.5:9b` | 43/46 | best small model |
| `qwen3.5:4b` | 39/46 | weaker on multi-step reasoning |
| `gemma4` (e4b) | 37/46 | poor at images (1/5) |

A model that was not measured gets an estimate from its size, and setup says so. Each call then:

1. maps its `task` to a kind of work (or to vision, if it has images),
2. drops models that can't take the input's size or images, or that sit on ComfyUI's GPU while it runs,
3. picks the highest score, but keeps an already-loaded model on the same lane if it is within
   `swap_margin` (0.12) of the best.

If a small model spends its whole token budget thinking and returns nothing, the call is retried once
without thinking.

## How the GPUs are used

| Lane | Port | Sees | Used for |
|---|---|---|---|
| `main` | 11434 | your own Ollama, every GPU | models too big for one card (and everything on 1-GPU / CPU machines) |
| `gpu0`, `gpu1`, ... | 11435+ | one GPU each (`CUDA_VISIBLE_DEVICES`) | models that fit one card away from ComfyUI's GPU; in speed mode, the fast / standard tiers and parallel batches |

The lane servers share your Ollama model library, so nothing is downloaded twice. They run hidden and keep
running after Claude exits. Each model unloads after `keep_alive` with no use. On the main Ollama, the
router only ever unloads models from its own list, never your other models.

## Safety

- Everything talks only to `127.0.0.1`.
- `/local-llm:unload` only asks each app to unload models. It never kills processes.
- The hook never blocks anything for good: any error, timeout or cold model lets the read through.
- Treat local output as a draft. The skill tells Claude to verify facts and never paste local code
  unreviewed.

## License

MIT
