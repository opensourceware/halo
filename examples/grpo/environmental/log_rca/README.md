# Track 1: Editable-Context GRPO on Large-Scale Logs & Code-Assisted RCA

Halo runs editable-context GRPO (`rewrites_history_in_view = True`) over multi-file observability, microservice RCA, and CI/CD build-log incidents. Each episode mounts only the incident's read-only telemetry files under `./incident` (`$INCIDENT_DIR`) inside an opaque directory (`case_<hash>`) so ground-truth files and directory names never leak to the model.

## Pilot Train / Held-Out Eval Split

| Split | Sources | Task Kinds | Verification |
|---|---|---|---|
| **Train** (`data/train.jsonl`) | `phamquiluan/RCAEval` (RE2 + RE3, 360 multi-source cases: logs, metrics, traces) + 360 deterministic programmatic multi-file log/CI/Splunk-style query cases | `rca_single`, `ci_log`, `log_query` | Deterministic partial-credit + strict exact match (no LLM judge) |
| **Held-Out Eval** (`data/eval.jsonl`) | `anon-ops/ops-lite` (OpenRCA 2.0, excluding `ts` for zero system overlap with RCAEval) + `eyuansu71/logdx-ci` (`v2_holdout` / `holdout` GitHub Actions CI logs) | `rca_multi`, `ci_log` | Deterministic set F1 / exact match on root-cause services, faults, and failing files |

Ground-truth files (`inject_time.txt`, `root_cause.txt`, `env.json`, `injection.json`, `label.json`, `causal_graph.json`, `ground_truth.json`) are never staged into `data/cases/`.

## Tools & Context Editing

- `list_files`, `inspect_file`, `search_logs`, and `run_python` (bounded timeout, truncated stdout, sanitized environment) force the model to filter and aggregate megabyte-scale files programmatically instead of dumping raw logs.
- Two context-editing arms (`--context-mode`) share the same incident sandbox:
  1. `rewrite_context`: whole-context replacement via `rewrite_context(text)` with a `2,400`-char working-note budget (after rewriting, the model sees the original task, the notes under `Your working notes:`, and subsequent turns).
  2. `clm`: follows the Context Language Models paper (arXiv 2609.37725): `./context.md` holds the live context itself, every turn after the system prompt as a `[[CTX_TURN n role=...]]` block.
     - With no edit, each new turn is appended to the file and to the prompt alike.
     - After a `run_bash` or `run_python` command changes the file, the next prompt is the edited file parsed back into turns, followed by the turns recorded after it.
     - A reminder lands in the tool reply when the context comes within `2,048` tokens of the served window less one turn's output. The token count is estimated from characters, so training and evaluation see the same reminder.
     - Training needs no change: each turn trains as its own row on the exact prompt the engine saw (`train_on_sampled_tokens`), with the episode's advantage. This is the paper's stepwise GRPO.

## Puzzle Games Domain

`--domain games` (`clm` arm only) trains on TextArena 0.7.4 single-player puzzles instead of incidents (`games.py`).

- The split draws four puzzles: Sudoku (`Sudoku-v0-easy`), Minesweeper (`Minesweeper-v0-small`), Lights Out and FrozenLake. Each one's layout changes with the seed (Minesweeper's from its first move), shows the whole board after every valid move, and is solvable within 20 moves while keeping only the latest board. Sokoban and Rush Hour are left out because their games run longer.
- The split takes each game's first 188 unique seeded boards and shuffles them into 150 train and 38 eval boards. It keeps only Sudoku and FrozenLake (`PLAYED_GAMES`), so `data/train.jsonl` has 300 rows and `data/eval.jsonl` has 76. Every game is drawn, so the kept games' boards are the same as when all four are played. One epoch is 300 prompts.
- The games domain serves and trains an 8,192-token window (`GAMES_MAX_MODEL_LEN`), not the log arm's 16,384.
- The model plays with `make_move` and edits `./context.md` with `run_python`. Each reply adds a board to the context, so a long game outgrows the window unless the model drops stale boards. The system prompt explains why editing helps and gives `run_python` code that deletes each older board and the move that made it.
- A solve scores 1. A game lost to a second invalid move in a row scores 0. Any other end of the game scores half of TextArena's completion fraction, for example a FrozenLake hole. A game ends the episode when it ends.
- An episode that ends before its game, such as a reply without a tool call, scores 0 plus an `unfinished_game` penalty of -0.5 (`unfinished_game_reward`), plus its move terms.
- Each move adds a term on top: +0.02 for a valid move (`valid_move_reward`) and, by default, 0 for an invalid one (`invalid_move_reward`). Valid moves are paid only up to a Sudoku's blanks or FrozenLake's start-to-goal distance (holes ignored), so walking back and forth earns nothing more.
- An episode whose turn no longer fits the window scores 0 plus a `context_overflow` penalty of -0.5 (`context_overflow_reward`), plus its move terms.
- TextArena seeds the process-wide `random`, so games run one call at a time and reseed before each move. A game's draws, such as Minesweeper's mines, then depend only on its seed and the moves played, not on other episodes.
- `aws_job.py` installs TextArena and its undeclared imports (`GAMES_PIP_PACKAGES`) in the prepare and trainer containers; the Halo image does not ship them.
- `evaluate_games.py` plays the 76 held-out boards of `manpk/TextArena-Puzzles-GRPO` (`sudoku_frozenlake/eval.jsonl`) under `games-eval.yaml`, against a running vLLM server (`--base-url`) or one it starts on this machine's GPU (`--serve <model>`, in an environment with both vLLM and the Halo eval dependencies). A board counts as solved only when the game says so (`outcome/solve_rate`), since the move bonus can lift an unsolved Sudoku's reward to 1 or above.
- `hf_eval_games.py` runs that eval on Hugging Face Jobs: an H200 job serves the model with vLLM, and a CPU job in the same network group runs `evaluate_games.py` and writes `summary.json` and the trajectories to a bucket.

  ```bash
  python3 -m examples.grpo.environmental.log_rca.hf_eval_games manpk/Ministral-3-14B-CLM-GRPO --bucket <namespace>/halo-games-eval
  ```

## Launch on AWS EC2 Capacity Block (`cr-0cde642c3152a035a`, 2x H100 Nodes)

`aws_job.py` uses Python stdlib + `aws` CLI + `ssh` + `rsync` (no local PyTorch required) and runs separate official ECR Public Docker containers (`public.ecr.aws/whitecircle/halo:hopper-1.3.0` for training and `vllm-0.32.0-1.3.0` for serving) with AWS EFA or intra-node NVLink.

- **Ministral-3-14B (16k context):** Runs natively on 2x H100 (`p5.48xlarge`) nodes with FSDP2 ZeRO-3 (`fsdp_reshard_after_forward=True`) + host-offloaded activation checkpointing (`max_train_row_tokens=16384`).
  - `--topology two-node` (16x H100): Node 0 runs 8x H100 trainer (`8 prompts x 8 gens = 64` episodes/step); Node 1 runs 4x TP2 vLLM servers (or 8x TP1 with `--vllm-tp 1`) over 32-card AWS EFA (`rollout_sync_topology=auto` -> `single_group`).
  - `--topology single-node` (8x H100/node): GPUs 0-3 run 4x H100 trainer (`4 prompts x 8 gens = 32` episodes/step) and GPUs 4-7 run 2x TP2 vLLM servers on localhost NVLink — lets you run two CLM arms in parallel across `--node-index 0` and `--node-index 1`.
- **Inkling-2-Small (32k context):** Requires Blackwell B200/B300 GPUs (`--gpu-arch blackwell`) because 80 GiB H100s cannot fit the EP=8 frozen NVFP4/MXFP8 weights + FSDP gather + dequant + 32k activations, and `vllm-0.1.dev25249` NVFP4 kernels target SM100+.

```bash
# 1. Inspect the Capacity Block reservation (auto-reads instance type, AZ, and active window)
python3 examples/grpo/environmental/log_rca/aws_job.py inspect \
  --reservation-id cr-0cde642c3152a035a --region <aws-region>

# 2a. Provision 2x p5.48xlarge nodes into the Capacity Block (add --dry-run to preview first)
python3 examples/grpo/environmental/log_rca/aws_job.py provision \
  --reservation-id cr-0cde642c3152a035a --region <aws-region> \
  --subnet-id <subnet-in-cb-az> --security-group-id <sg-allowing-ssh-and-intra-sg-all> \
  --key-name <ec2-key-name> --ssh-key ~/.ssh/<key>.pem \
  --iam-instance-profile <optional-s3-profile> --associate-public-ip

# 2b. Or, if the 2 nodes are already launched via AWS Console, write aws_capacity_block_cluster.json:
python3 examples/grpo/environmental/log_rca/aws_job.py discover \
  --reservation-id cr-0cde642c3152a035a --region <aws-region> --ssh-key ~/.ssh/<key>.pem

# 3. Sync repo, verify NVIDIA driver / NVLink / EFA / NVMe scratch, pull ECR images, and prefetch weights
python3 examples/grpo/environmental/log_rca/aws_job.py bootstrap \
  --family ministral --env-file .env --prefetch-model

# 4a. Launch 2-node (16x H100) EFA disaggregated run (add --dry-run to inspect Docker commands first)
python3 examples/grpo/environmental/log_rca/aws_job.py launch \
  --topology two-node --family ministral --mode train \
  --context-mode clm --eval-steps 20 \
  --remote-env-file /home/ubuntu/halo-private/.env \
  --s3-uri s3://<your-bucket>/halo-log-rca

# 4b. Or run two CLM arms in parallel (1x 8-GPU H100 node per arm)
python3 examples/grpo/environmental/log_rca/aws_job.py launch \
  --topology single-node --node-index 0 --family ministral --mode train \
  --context-mode clm --eval-steps 20 --s3-uri s3://<your-bucket>/halo-log-rca
python3 examples/grpo/environmental/log_rca/aws_job.py launch \
  --topology single-node --node-index 1 --family ministral --mode train \
  --context-mode rewrite_context --eval-steps 20 --s3-uri s3://<your-bucket>/halo-log-rca

# 5. Standalone held-out dev-set eval (base or trained checkpoint) & final S3 sync before block ends
python3 examples/grpo/environmental/log_rca/aws_job.py eval \
  --node-index 0 --family ministral --context-mode clm \
  --checkpoint /opt/dlami/nvme/runs/<run-id>/training/checkpoint-20 \
  --s3-uri s3://<your-bucket>/halo-log-rca-eval
python3 examples/grpo/environmental/log_rca/aws_job.py stop --s3-uri s3://<your-bucket>/halo-log-rca
```

## Launch on Modal

```bash
# Pre-warm Inkling-2-Small weights on a cheap CPU container (no GPU cost)
modal run --env main examples/grpo/environmental/log_rca/modal_job.py::prefetch_model --model inkling

# Two-step smoke test (synthetic log cases + CPU pytest gate + edit capture check)
modal run --env main examples/grpo/environmental/log_rca/modal_job.py::smoke --model ministral
modal run --env main examples/grpo/environmental/log_rca/modal_job.py::smoke --model inkling

# Full Track 1 training (4x8=32 batch; optional --eval-steps and --wandb-secret)
modal run --env main examples/grpo/environmental/log_rca/modal_job.py::train \
  --model ministral --hours 12 --eval-steps 20 --wandb-secret wandb-secret
modal run --env main examples/grpo/environmental/log_rca/modal_job.py::train \
  --model inkling --hours 9 --eval-steps 20 --wandb-secret wandb-secret

# Standalone held-out dev-set eval (ops-lite + LogDx-CI, serving-only GPUs: H100:1 / B300:2)
modal run --env main examples/grpo/environmental/log_rca/modal_job.py::evaluate --model ministral
modal run --env main examples/grpo/environmental/log_rca/modal_job.py::evaluate \
  --model ministral --checkpoint /results/<run>/training/checkpoint-10
modal run --env main examples/grpo/environmental/log_rca/modal_job.py::evaluate \
  --model inkling --checkpoint /results/<run>/training/checkpoint-2
```

Run the CPU regression suite in the Halo image:

```bash
python -m pytest -q \
  tests/cpu/environments/test_log_rca_datasets.py \
  tests/cpu/environments/test_log_rca_clm.py \
  tests/cpu/environments/test_log_rca_eval.py \
  tests/cpu/environments/test_log_rca_aws.py \
  tests/cpu/environments/test_log_rca_games.py \
  tests/cpu/grpo/test_log_rca_clm_rows.py
```
