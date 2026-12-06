# Multi-Teacher On-Policy Distillation (MT-OPD)

`DistributedMultiTeacherOPDTrainer` (`halo/trainers/distillation/multi_teacher_opd.py`) consolidates multiple
domain-specialized frozen teachers into one student on student-sampled rollouts (`scripts/training/distillation/multi_teacher_opd.py`,
launched with `halo launch multi-teacher-opd`).

## Objective and routing

Every prompt row names a teacher key in `teacher_field` (resolved against `teachers`). Each step:

1. The student runs batched `generate()` in eval mode with `use_cache=True` (temporarily pausing gradient checkpointing
   so KV caching stays active) to sample `num_generations` completions per prompt.
2. The student runs one unified forward over the full mixed-domain `[prompt + completion]` batch.
3. Each frozen teacher present in the micro-batch runs a `no_grad` forward on its own routed rows only, weighted by
   `teacher_weights`. Absent teachers execute no forward and register `rows=0` in `StoredMetricsMixin` so multi-rank
   metric flushes stay key-aligned.

`opd_loss` selects either a full-vocab token divergence (`reverse_kl`, `jensen_shannon`, `forward_kl`,
`unnormalized_kl`) or `sampled_reverse_kl` (detached advantage `sg[log pi_T(y_t) - log pi_S(y_t)]` multiplying
`-log pi_S(y_t) * T**2`, with optional `opd_advantage_clip`).

## Tokenizer and memory contracts

- Every teacher's tokenizer must map identical `(token, id)` pairs to the student's tokenizer (`resolve_shared_vocab_width`
  checks all teachers before loading weights). Model architectures and parameter counts may differ freely, and differing
  padded embedding widths slice to `len(tokenizer)`.
- `use_chunked_distillation_loss` avoids `[B, C, V]` logits planes via `HiddenStateForwardMixin` (using
  `projected_divergence` for full-vocab divergences and `HeadProjector.logprobs` for `sampled_reverse_kl`).
- `offload_teachers_to_cpu` keeps frozen teachers in CPU RAM and streams one active teacher onto the student's device at
  a time.
- Context parallelism (`SUPPORTS_CP = False`) and pipeline parallelism (`PP_REFUSAL`) are refused.

## Dataset format

Rows hold a prompt (`prompt_field`, string or chat message list) and its domain key (`teacher_field`):

```jsonl
{"prompt": [{"role": "user", "content": "Prove that sqrt(2) is irrational."}], "teacher": "math"}
{"prompt": [{"role": "user", "content": "Use web_search to find the population of Kyoto."}], "teacher": "search_tool"}
```

## Metrics

Global keys: `opd_loss`, `sampled_kl`, `teacher_margin`, `completion_length`, `eos_rate`.
Per-teacher keys for each configured `<name>`: `opd_loss/<name>`, `sampled_kl/<name>`, `teacher_margin/<name>`,
`completion_length/<name>`.

## Related pages

- [Distillation Overview](README.md) · [Teacher Distillation](teacher-distillation.md) · [Online SDPG](online-sdpg.md)
