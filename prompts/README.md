# prompts/

Ready-made prompts to copy-paste into a coding agent running somewhere else — mainly the BakerH VM, which has
the GPU but not this conversation's context. Each file is written for the agent, not for us: it states the goal,
the exact commands, what to check, and what to send back.

| file | for | what it does |
|---|---|---|
| `bakerh_recon_pipeline.md` | the agent on the BakerH VM | clones/pulls the repo, builds the env, works out what is missing (data, SAM3 masks, MoGe, GPU, disk), reports back and stops; then on a go-ahead runs **reconstruction alone** (`stage1a_recon.sh`, no masks needed) and, when asked, the full removal + extraction pipeline, collecting the 30k and 33k models |

Conventions these prompts follow, worth keeping in any new one:

- **Two phases with a hard stop between them.** Get ready and report first; start the long job only on an
  explicit go-ahead. Most failures are a missing dataset or a missing checkpoint, and those are cheap to find
  before burning hours of GPU.
- **Ask for a report in a fixed shape**, so the answer is comparable between runs and nothing is left out.
- **Name what must not be touched**: the recipe, `--data_device cpu`, committing and pushing, deleting outputs.
- **Say what is NOT needed**, not only what is. Left to itself an agent will happily download 54 GB of
  diffusion weights that this pipeline never loads.
- **Results are renders, not PLYs** — ask for the showcase grids explicitly.
