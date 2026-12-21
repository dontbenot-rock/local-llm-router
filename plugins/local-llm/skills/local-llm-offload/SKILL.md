---
name: local-llm-offload
description: When and how to offload work to the user's local GPUs with the local-llm tools (local_generate, local_batch, local_status). Use before reading more than ~3 files or any file over ~500 lines just to understand it, before multi-file code review, before reading logs or test output over ~200 lines, before writing commit messages, PR descriptions, docstrings or changelogs, and before looking at more than ~3 screenshots or video frames.
---

# Offloading to local models

The `local-llm` MCP server runs prompts on the user's own Ollama models, split across their GPUs. It costs
no Claude tokens and keeps file contents out of your context. Output is weaker than yours, so treat it as a
draft or a filter, never as the final word.

## Hard triggers: call local-llm before doing it yourself

- **About to read more than ~3 files, or any file over ~500 lines, just to understand or summarize it.**
  Call `local_generate` (or `local_batch`, one item per file) with `files` set to absolute paths. Then read
  only the parts that matter.
- **Whole-project or multi-file code review.** First pass: `local_batch` with `task: "review"`, one item per
  file, asking for concrete suspected bugs with line references. Then review the flagged files yourself.
- **Test or build output, logs, or transcripts longer than ~200 lines.** Use `local_generate` with
  `task: "extract"`, and ask for the failures, errors, or the specific facts you need.
- **Commit messages, PR descriptions, docstrings, changelog entries.** Draft locally
  (`task: "commit_message"` / `"docs"`), then edit the draft yourself.
- **More than ~3 screenshots or video frames.** First `local_batch` with `images` and one specific question
  per image (for example "Is the caption fully on screen? yes/no + why"). Then Read only the images it flags,
  or where the answer is unclear. For one screenshot where you only need its text or a rough description,
  use `local_generate` with `images`. Keep the final visual judgment (design, layout polish, "does this look
  right") for yourself.

Briefly tell the user when work was offloaded.

## Good fits

Bulk, mechanical or reading-heavy work, where the result is low-stakes or something you will check:
summarizing, skimming, extraction, classification, tagging, reformatting, translation, boilerplate, and
first-pass explanations of unfamiliar code. Run the same instruction over many items with `local_batch`, which
spreads the work over every GPU. For long outputs that only need to land on disk, set `output_file`.

## Keep on Claude

- Final code edits.
- Architecture and design decisions.
- Debugging that needs tools.
- Security-sensitive judgment.
- Anything the user will act on without review.
- Short tasks where the local round-trip costs more than doing them directly.

## Using the tools well

- Pass `files` and `images` as **absolute paths**, and don't paste file contents. The server reads the
  files itself, and inputs too big for one context are chunked and map-reduced automatically.
- Always set `task`. In quality-first mode (the default) it decides the kind of work, and the router sends
  the call to the best-scoring installed model for that kind:
  - `classify`, `extract`, `tag`, `format` → extract
  - `summarize`, `explain`, `draft`, `docs`, `commit_message`, `translate` → comprehension
  - `code`, `review` → code
  - `reason`, `analyze`, `plan` → reasoning (thinking on for `review`, `analyze`, `reason`, `plan`)
  - anything with images → vision
  In speed-first mode (`/local-llm:setup --speed`) the task picks a tier instead: fast, standard or heavy.
- Big models take the whole GPU and swap in and out. Group calls of one kind together rather than
  alternating, and don't force `tier` unless you need to.
- While ComfyUI is running on a multi-GPU machine, calls move to a smaller model on another card. A
  very large input can then fail with a "retry after ComfyUI closes" error: split it, or do it yourself.
- The first call after idle may cold-load a model. That takes 10–150 s, and progress is reported. Later
  calls take seconds.
- Spot-check facts. Never paste locally generated code into the project unreviewed.
- If a local-llm call errors, do the work yourself and mention it. A "paused (game mode)" error means the user freed their GPUs on purpose: don't retry, and don't suggest resuming unless they ask. `local_status` shows what's loaded.
  If the server says it is not set up, suggest `/local-llm:setup`.
