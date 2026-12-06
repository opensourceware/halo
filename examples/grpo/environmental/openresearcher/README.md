# Editable-context GRPO on OpenResearcher

Halo starts each rollout from a question and keeps its reference answer for grading. The actor can call `search`, `open`, `find`, and `rewrite_context`. A successful rewrite replaces the working conversation with the model's notes, up to 1,800 characters. The system instructions and original question stay visible. An empty note clears the working history. Further tool interactions accumulate until the next edit.

Each rollout keeps its original append-only transcript. Halo scores each assistant turn with the prompt token IDs, sampled completion and log probabilities returned by vLLM. If the server omits prompt IDs, Halo reconstructs the view from the transcript prefix ending immediately before that turn. The `rewrites_history_in_view` setting makes missing sampled IDs on a trainable turn invalidate the episode. The same question can produce different prompts in all four rollouts in its GRPO group.

This experiment uses the public gold-document release. Documents from all selected questions form one SQLite FTS5 collection. Each question's documents serve as distractors for other questions. Retrieval exposes document IDs, URLs and passages. The reference answer and question-to-document mapping stay outside the index. Halo pays its terminal exact-or-numeric answer reward. Context edits receive zero tool reward. The training recipe draws 3,200 distinct usable seeds in source order and holds out 5% before prompt-length filtering. The smoke recipe draws 32. Each run records the Hub revisions and generated recipe. This pilot uses a smaller corpus and a more restricted edit operation than the paper's context file. [OpenResearcher gold documents](https://huggingface.co/datasets/OpenResearcher/OpenResearcher-Corpus-Gold-Doc) · [Context Language Models](https://arxiv.org/html/2609.37725v1)

## Launch on Modal

From the repository root in the `ai` conda environment, the following starts one sandbox with two H100s, one for training and one for rollout generation. The sandbox's wall-time limit is 1,500 seconds including model download and the training process. The two GPUs, eight CPU cores and 128 GiB maximum memory at the public rates total about $4.16 for that lifetime. Image preparation and retained volume storage are separate. The launcher makes one attempt. [Modal pricing](https://modal.com/pricing)

```bash
modal run --env main examples/grpo/environmental/openresearcher/modal_job.py::smoke
```

The smoke prompt asks the actual model to retrieve, edit and answer. A two-step run must save finite metrics, a nonzero gradient, a changed LoRA B matrix, readable rollout traces, and at least one subsequent trainable response with captured prompt IDs, output IDs and log probabilities after an accepted edit. The verifier also decodes vLLM's captured prompt IDs before and after an edit. It checks that retrieved evidence disappeared and the model's notes reached the next request, then writes a concrete example to `verified-edit.json`. An all-equal-reward batch can produce a zero gradient. A run with no learning signal or post-edit capture reports failure. This checks integration. Measuring whether edits improve answers requires a separate held-out comparison.

The launcher prints a unique run ID. The volume `halo-openresearcher-runs` stores `/<run-id>.log`, the search index and prompt seeds, `sources.json`, `recipe.yaml`, `vllm.log`, `training/checkpoint-*/trainer_state.json`, per-rank completion Parquets, per-edit token captures, and `metrics.json` when verification reaches the metrics check. The model cache is ephemeral. Inspect a run with `modal volume ls --env main halo-openresearcher-runs /<run-id>`.

## Full training

The separate `train` entry point takes `--model ministral` or `--model inkling` and an explicit integer `--hours` limit. Full runs use optional edits. Ministral 3 14B uses two H100s and a merged-weight rollout sync. Inkling 2 Small uses four B300s and Halo's attention-LoRA recipe with frozen quantized experts, two training ranks, and two tensor-parallel serving ranks. Each invocation has its own allocation and cost. Set the time limit for the intended run.

```bash
modal run --env main examples/grpo/environmental/openresearcher/modal_job.py::train --model ministral --hours <hours>
modal run --env main examples/grpo/environmental/openresearcher/modal_job.py::train --model inkling --hours <hours>
```

Run the context regressions in the Halo training image with `python -m pytest -q tests/cpu/environments/test_openresearcher_clm.py tests/cpu/grpo/test_openresearcher_clm_rows.py`. The async test records the prompt passed to Halo's generation callback. The trainer tests compare every row with its original observation, both with and without server-provided prompt IDs.
