# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-14B-Instruct-2512-BF16
- Best-use tracks: none
- Team lead: @opensourceware
- Branch of the public fork that holds the final code: clm_training

## What changed and why

Ministral-3-14B-Instruct-2512 is fully fine-tuned with multi-turn GRPO on TextArena 0.7.4 Sudoku and Frozen Lake, in the `clm` context mode of the log_rca example (`examples/grpo/environmental/log_rca/`). In that mode the model's context is mirrored to `./context.md`, and a `run_python` edit of the file becomes the next prompt, so the model has to manage an 8,192-token window itself. The work adds the games domain (`games.py`) and a held-out eval (`evaluate_games.py`, `hf_eval_games.py`, `games-eval.yaml`). It also tunes the reward over six versions, which removed the payouts the policy found for quitting and for guessing out early. Under the final version a game lost to invalid moves still scores above running out of context, and the trained model takes that trade in Sudoku. The writeup covers the context mechanics, the reward versions and examples of the model's own edits: https://huggingface.co/spaces/manpk/clm-puzzle-training.

## Result

Held-out solve rate (fraction of games solved): 0.2270 for the base model, 0.4243 for checkpoint 50 (`manpk/Ministral-3-14B-CLM-GRPO`). The eval plays 76 held-out boards with 4 attempts each; each attempt index is one full pass and one repeat. It runs on one H200 with vLLM 0.32.0, CLM mode, an 8,192-token window, 768 tokens per reply, 50 turns, temperature 0.7 and top-p 0.95. Sampling is unseeded, and the training seed is 42.

- Frozen Lake solve rate: 0.4408 → 0.8486
- Sudoku solve rate: 0.0132 → 0.0
- Mean episode reward: 0.1073 → 0.5188
- Pass 1 / 2 / 3 / 4 solve rate: 0.2500 / 0.2369 / 0.1843 / 0.2369 → 0.3947 / 0.4736 / 0.4078 / 0.4210

## How to reproduce

```bash
python3 -m examples.grpo.environmental.log_rca.hf_eval_games manpk/Ministral-3-14B-CLM-GRPO --bucket <your-namespace>/halo-games-eval
```

It runs on Hugging Face Jobs in about 11 minutes: one H200 job serves the model with vLLM, and one CPU job plays the 76 boards. It needs an HF token that can run Jobs and a bucket for the checkout and the outputs. Pass `mistralai/Ministral-3-14B-Instruct-2512-BF16 --revision e4cc03482199411cf0051723b3303e2c6a93c8b6` to score the base model. On a GPU machine, `evaluate_games.py --base-url` scores a running vLLM server.

## What it builds on

- Context Language Models, Shao et al. (https://arxiv.org/abs/2609.37725): the `clm` context mode follows it.
- TextArena 0.7.4 (https://github.com/LeonGuertler/TextArena): the games and the seeded boards.

## Limits

- Sudoku got worse under every reward version. Checkpoint 50 solves no held-out Sudoku, and loses every game to a second invalid move in a row instead of running out of context.
- The eval is small (38 boards per game, 4 attempts, one training seed), and every Frozen Lake eval board is a near-duplicate of a training board.
- There is no ablation against an append-only context, so the gain is not attributed to context editing.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @opensourceware, 2026-12-03
