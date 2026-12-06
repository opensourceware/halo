#!/usr/bin/env python
"""``DistributedMultiTeacherOPDTrainer``: config validation, multi-teacher routing, full-vocab and sampled reverse-KL
oracles, chunked-vs-full parity, CPU teacher offloading, on-policy rollout masking and prompt collation."""

import types
from unittest import mock

import pytest
import torch
from torch import nn
from torch.nn.functional import log_softmax
from transformers import Trainer

import halo.trainers.distillation.multi_teacher_opd as mt_opd
from halo.configs.distillation import MultiTeacherOPDConfig, MultiTeacherOPDScriptArguments
from halo.data.collators.multi_teacher_opd import MultiTeacherPromptCollator
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM
from halo.trainers.distillation.divergences import (
    forward_kl_loss,
    generalized_jsd_loss,
    reverse_kl_loss,
)
from halo.trainers.distillation.multi_teacher_opd import (
    DistributedMultiTeacherOPDTrainer,
    build_completion_mask,
    sampled_reverse_kl_terms,
)
from halo.trainers.head_projection import OutputEmbedding
from halo.trainers.hidden_state_forward import ProjectedModel

VOCAB = 13
HIDDEN = 8
EOS_ID = 2
PAD_ID = 0
TEMPERATURE = 1.5
PROMPT_LEN = 3


class _StubTokenizer:
    def __init__(self, vocab: dict[str, int], *, eos_token_id: int = EOS_ID, pad_token_id: int = PAD_ID):
        self._vocab = vocab
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def __len__(self) -> int:
        return len(self._vocab)

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(int(i)) for i in ids)


class _StubBackbone(nn.Module):
    def __init__(self, seed: int, vocab: int = VOCAB, hidden: int = HIDDEN):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.embed = nn.Embedding(vocab, hidden)
        with torch.no_grad():
            self.embed.weight.copy_(torch.randn(vocab, hidden, generator=gen))
        self.proj = nn.Linear(hidden, hidden, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.randn(hidden, hidden, generator=gen) * 0.5)

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False):
        hidden = self.proj(self.embed(input_ids))
        return types.SimpleNamespace(last_hidden_state=hidden)


class _StubCausalLM(nn.Module):
    """Minimal causal LM with an explicit backbone + lm_head so both full-logits and chunked paths run identically."""

    def __init__(self, seed: int, *, vocab_rows: int = VOCAB, scripted_completions: torch.Tensor | None = None):
        super().__init__()
        self.model = _StubBackbone(seed=seed, vocab=VOCAB, hidden=HIDDEN)
        self.lm_head = nn.Linear(HIDDEN, vocab_rows, bias=False)
        with torch.no_grad():
            gen = torch.Generator().manual_seed(seed + 100)
            self.lm_head.weight.copy_(torch.randn(vocab_rows, HIDDEN, generator=gen) * 0.5)
        self.config = types.SimpleNamespace(
            use_cache=True,
            get_text_config=lambda: types.SimpleNamespace(vocab_size=vocab_rows),
        )
        self.generation_config = types.SimpleNamespace(eos_token_id=EOS_ID)
        self.forward_calls = 0
        self.generate_calls = 0
        self.last_generate_kwargs: dict = {}
        self.is_gradient_checkpointing = False
        self._scripted_completions = scripted_completions

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False):
        self.forward_calls += 1
        hidden = self.model(input_ids, attention_mask=attention_mask, position_ids=position_ids).last_hidden_state
        return types.SimpleNamespace(logits=self.lm_head(hidden))

    def generate(self, input_ids, attention_mask=None, **kwargs):
        self.generate_calls += 1
        self.last_generate_kwargs = dict(kwargs)
        if self._scripted_completions is not None:
            comp = self._scripted_completions.to(input_ids.device)
            return torch.cat([input_ids, comp], dim=1)
        max_new = kwargs.get("max_new_tokens", 3)
        comp = torch.full((input_ids.size(0), max_new), 5, dtype=input_ids.dtype, device=input_ids.device)
        comp[:, -1] = EOS_ID
        return torch.cat([input_ids, comp], dim=1)

    def gradient_checkpointing_disable(self):
        self.is_gradient_checkpointing = False

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.is_gradient_checkpointing = True


TOKENS = {f"t{i}": i for i in range(VOCAB)}


def _build_bare_trainer(
    *,
    opd_loss: str = "reverse_kl",
    opd_temperature: float = TEMPERATURE,
    opd_jsd_beta: float = 0.5,
    opd_advantage_clip: float | None = None,
    opd_exclude_eos: bool = False,
    use_chunked: bool = False,
    offload_teachers: bool = False,
    teacher_weights: dict[str, float] | None = None,
    num_generations: int = 1,
    scripted_completions: torch.Tensor | None = None,
    teacher_vocab_rows: dict[str, int] | None = None,
):
    trainer = object.__new__(DistributedMultiTeacherOPDTrainer)
    student = _StubCausalLM(seed=0, scripted_completions=scripted_completions)
    vocab_rows = teacher_vocab_rows or {"math": VOCAB, "search": VOCAB}
    teachers = {
        "math": _StubCausalLM(seed=1, vocab_rows=vocab_rows["math"]),
        "search": _StubCausalLM(seed=2, vocab_rows=vocab_rows["search"]),
    }
    for teacher in teachers.values():
        teacher.eval()
        for param in teacher.parameters():
            param.requires_grad_(False)

    trainer.model = student
    trainer.teacher_names = ("math", "search")
    trainer.teacher_models = teachers
    trainer.teacher_weights = {
        name: float((teacher_weights or {}).get(name, 1.0)) for name in trainer.teacher_names
    }
    trainer._teacher_vocab_widths = {
        name: (None if vocab_rows[name] == VOCAB else VOCAB) for name in trainer.teacher_names
    }
    trainer._is_sampled_loss = opd_loss == "sampled_reverse_kl"
    trainer.opd_loss_fn = (
        None
        if trainer._is_sampled_loss
        else mt_opd.require_divergence(opd_loss, jsd_beta=opd_jsd_beta)
    )
    trainer.args = types.SimpleNamespace(
        opd_loss=opd_loss,
        opd_temperature=opd_temperature,
        opd_jsd_beta=opd_jsd_beta,
        opd_advantage_clip=opd_advantage_clip,
        opd_exclude_eos=opd_exclude_eos,
        max_completion_length=4,
        num_generations=num_generations,
        generation_do_sample=False,
        generation_temperature=1.0,
        generation_top_p=1.0,
        generation_top_k=None,
        use_chunked_distillation_loss=use_chunked,
        offload_teachers_to_cpu=offload_teachers,
        rollout_log_interval=0,
        gradient_checkpointing_kwargs=None,
    )
    trainer.processing_class = _StubTokenizer(TOKENS)
    trainer._stop_token_ids = {EOS_ID}
    trainer._peft_has_been_casted_to_bf16 = False
    trainer._last_logged_rollout_step = -1
    trainer.state = types.SimpleNamespace(global_step=0)
    trainer.accelerator = types.SimpleNamespace(device=torch.device("cpu"), unwrap_model=lambda m: m)
    trainer._chunked_modules = (
        mt_opd._ChunkedTeacherModules(
            student=ProjectedModel(student.model, OutputEmbedding(student.lm_head, None, IDENTITY_HEAD_TRANSFORM)),
            teachers={
                name: ProjectedModel(t.model, OutputEmbedding(t.lm_head, None, IDENTITY_HEAD_TRANSFORM))
                for name, t in teachers.items()
            },
        )
        if use_chunked
        else None
    )
    trainer._forward_redirection = lambda _m, _u, fn, **kw: fn(**kw)
    trainer.eval_split_rows = lambda batch_size: batch_size

    stored: list[tuple[dict, str, int]] = []
    trainer.store_metrics = lambda metrics, train_eval="train", rows=1: stored.append((dict(metrics), train_eval, rows))
    trainer.store_batch_metrics = lambda metrics, train_eval, real_rows: stored.append(
        (dict(metrics), train_eval, real_rows)
    )
    return trainer, stored


def _sample_inputs():
    # Three prompts: rows 0 & 2 -> "math" (idx 0), row 1 -> "search" (idx 1).
    prompt_ids = torch.tensor([[PAD_ID, 3, 4], [5, 6, 7], [PAD_ID, 8, 9]], dtype=torch.long)
    prompt_mask = torch.tensor([[0, 1, 1], [1, 1, 1], [0, 1, 1]], dtype=torch.long)
    teacher_ids = torch.tensor([0, 1, 0], dtype=torch.long)
    # Ragged EOS positions: row 0 stops at col 2, row 1 never hits EOS, row 2 stops at col 1.
    completions = torch.tensor([[4, 6, EOS_ID, 9], [7, 8, 3, 5], [10, EOS_ID, 11, 12]], dtype=torch.long)
    return {"prompt_ids": prompt_ids, "prompt_mask": prompt_mask, "teacher_ids": teacher_ids}, completions


@pytest.mark.cpu
def test_config_validation_rejects_invalid_mt_opd_settings():
    with pytest.raises(ValueError, match="non-empty mapping"):
        MultiTeacherOPDScriptArguments(teachers={})
    with pytest.raises(ValueError, match="unknown teacher"):
        MultiTeacherOPDScriptArguments(teachers={"math": "org/m"}, teacher_weights={"search": 1.0})
    with pytest.raises(ValueError, match="unknown teacher"):
        MultiTeacherOPDScriptArguments(teachers={"math": "org/m"}, teacher_revisions={"search": "abc"})
    with pytest.raises(ValueError):
        MultiTeacherOPDScriptArguments(teachers={"math": "org/m"}, teacher_weights={"math": 0.0})

    with pytest.raises(ValueError):
        MultiTeacherOPDConfig(output_dir="/tmp/mt", opd_loss="reverse_kl", opd_jsd_beta=0.2)
    with pytest.raises(ValueError):
        MultiTeacherOPDConfig(output_dir="/tmp/mt", opd_loss="reverse_kl", opd_advantage_clip=5.0)
    with pytest.raises(ValueError):
        MultiTeacherOPDConfig(
            output_dir="/tmp/mt", generation_do_sample=False, generation_temperature=0.7
        )
    # Valid configs pass.
    cfg = MultiTeacherOPDConfig(
        output_dir="/tmp/mt", opd_loss="sampled_reverse_kl", opd_advantage_clip=2.0, generation_do_sample=True
    )
    assert cfg.opd_loss == "sampled_reverse_kl"


@pytest.mark.cpu
def test_collator_left_pads_prompts_and_packs_teacher_ids():
    collator = MultiTeacherPromptCollator(pad_token_id=PAD_ID)
    batch = collator(
        [
            {"prompt_ids": [3, 4], "teacher_index": 0},
            {"prompt_ids": [5, 6, 7, 8], "teacher_index": 1},
        ]
    )
    assert batch["prompt_ids"].tolist() == [[PAD_ID, PAD_ID, 3, 4], [5, 6, 7, 8]]
    assert batch["prompt_mask"].tolist() == [[0, 0, 1, 1], [1, 1, 1, 1]]
    assert batch["teacher_ids"].tolist() == [0, 1]


@pytest.mark.cpu
def test_build_completion_mask_truncates_at_first_stop_token():
    comp = torch.tensor([[4, EOS_ID, 5, EOS_ID], [6, 7, 8, 9]])
    incl, eos_found = build_completion_mask(comp, {EOS_ID}, exclude_eos=False)
    excl, _ = build_completion_mask(comp, {EOS_ID}, exclude_eos=True)
    assert incl.tolist() == [[True, True, False, False], [True, True, True, True]]
    assert excl.tolist() == [[True, False, False, False], [True, True, True, True]]
    assert eos_found.tolist() == [1.0, 0.0]


@pytest.mark.cpu
@pytest.mark.parametrize("opd_loss", ["reverse_kl", "forward_kl", "jensen_shannon"])
def test_multi_teacher_full_vocab_loss_matches_independent_oracle(opd_loss):
    inputs, completions = _sample_inputs()
    weights = {"math": 1.0, "search": 2.5}
    trainer, stored = _build_bare_trainer(
        opd_loss=opd_loss,
        opd_jsd_beta=0.3 if opd_loss == "jensen_shannon" else 0.5,
        teacher_weights=weights,
        scripted_completions=completions,
    )
    loss = trainer.compute_loss(trainer.model, inputs)
    loss.backward()

    # Independent oracle over the same generated sequences and teacher routing.
    full_ids = torch.cat([inputs["prompt_ids"], completions], dim=1)
    comp_mask, _ = build_completion_mask(completions, {EOS_ID}, exclude_eos=False)
    s_logits = trainer.model.lm_head(trainer.model.model(full_ids).last_hidden_state).detach()[:, PROMPT_LEN - 1 : -1]
    loss_map = {
        "reverse_kl": lambda s, t: reverse_kl_loss(s, t, TEMPERATURE).sum(-1),
        "forward_kl": lambda s, t: forward_kl_loss(s, t, TEMPERATURE).sum(-1),
        "jensen_shannon": lambda s, t: generalized_jsd_loss(s, t, TEMPERATURE, jsd_beta=0.3).sum(-1),
    }
    weighted_sum = 0.0
    weight_mass = 0.0
    for idx, name in enumerate(("math", "search")):
        rows = (inputs["teacher_ids"] == idx).nonzero(as_tuple=True)[0]
        teacher = trainer.teacher_models[name]
        t_logits = teacher.lm_head(teacher.model(full_ids[rows]).last_hidden_state).detach()[:, PROMPT_LEN - 1 : -1]
        div = loss_map[opd_loss](s_logits[rows], t_logits)
        m = comp_mask[rows].float()
        weighted_sum += weights[name] * (div * m).sum().item()
        weight_mass += weights[name] * m.sum().item()
    expected = weighted_sum / weight_mass

    assert loss.item() == pytest.approx(expected, rel=1e-5, abs=1e-6)
    assert trainer.model.lm_head.weight.grad.abs().sum().item() > 0
    for teacher in trainer.teacher_models.values():
        assert teacher.lm_head.weight.grad is None
    logged_keys = {k for metrics, _, _ in stored for k in metrics}
    assert {"opd_loss", "opd_loss/math", "opd_loss/search", "sampled_kl/math", "sampled_kl/search"} <= logged_keys


@pytest.mark.cpu
@pytest.mark.parametrize("clip", [None, 0.5])
def test_sampled_reverse_kl_matches_independent_oracle_and_gradient(clip):
    inputs, completions = _sample_inputs()
    weights = {"math": 1.0, "search": 3.0}
    trainer, _ = _build_bare_trainer(
        opd_loss="sampled_reverse_kl",
        opd_advantage_clip=clip,
        teacher_weights=weights,
        scripted_completions=completions,
    )
    loss = trainer.compute_loss(trainer.model, inputs)
    loss.backward()
    actual_grad = trainer.model.lm_head.weight.grad.clone()

    # Independent oracle with autograd through student only.
    trainer.model.zero_grad()
    full_ids = torch.cat([inputs["prompt_ids"], completions], dim=1)
    comp_mask, _ = build_completion_mask(completions, {EOS_ID}, exclude_eos=False)
    s_logits = trainer.model.lm_head(trainer.model.model(full_ids).last_hidden_state)[:, PROMPT_LEN - 1 : -1]
    s_logp = log_softmax(s_logits.float() / TEMPERATURE, dim=-1).gather(-1, completions.unsqueeze(-1)).squeeze(-1)

    total = torch.zeros((), dtype=torch.float32)
    mass = 0.0
    for idx, name in enumerate(("math", "search")):
        rows = (inputs["teacher_ids"] == idx).nonzero(as_tuple=True)[0]
        teacher = trainer.teacher_models[name]
        with torch.no_grad():
            t_logits = teacher.lm_head(teacher.model(full_ids[rows]).last_hidden_state)[:, PROMPT_LEN - 1 : -1]
            t_logp = log_softmax(t_logits.float() / TEMPERATURE, dim=-1).gather(
                -1, completions[rows].unsqueeze(-1)
            ).squeeze(-1)
        adv = (t_logp - s_logp[rows].detach())
        if clip is not None:
            adv = adv.clamp(-clip, clip)
        per_tok = -(adv * s_logp[rows]) * (TEMPERATURE**2)
        m = comp_mask[rows].float()
        total = total + weights[name] * (per_tok * m).sum()
        mass += weights[name] * m.sum().item()
    oracle_loss = total / mass
    oracle_loss.backward()

    assert loss.item() == pytest.approx(oracle_loss.item(), rel=1e-5, abs=1e-6)
    torch.testing.assert_close(actual_grad, trainer.model.lm_head.weight.grad, rtol=1e-5, atol=1e-6)


@pytest.mark.cpu
@pytest.mark.parametrize("opd_loss", ["reverse_kl", "sampled_reverse_kl"])
def test_chunked_projection_matches_full_logits_loss_and_gradients(opd_loss):
    inputs, completions = _sample_inputs()
    weights = {"math": 1.0, "search": 1.5}
    full_trainer, _ = _build_bare_trainer(
        opd_loss=opd_loss,
        teacher_weights=weights,
        use_chunked=False,
        scripted_completions=completions,
    )
    chunked_trainer, _ = _build_bare_trainer(
        opd_loss=opd_loss,
        teacher_weights=weights,
        use_chunked=True,
        scripted_completions=completions,
    )
    full_loss = full_trainer.compute_loss(full_trainer.model, inputs)
    full_loss.backward()
    chunked_loss = chunked_trainer.compute_loss(chunked_trainer.model, inputs)
    chunked_loss.backward()

    assert chunked_loss.item() == pytest.approx(full_loss.item(), rel=1e-5, abs=1e-6)
    torch.testing.assert_close(
        chunked_trainer.model.lm_head.weight.grad,
        full_trainer.model.lm_head.weight.grad,
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        chunked_trainer.model.model.proj.weight.grad,
        full_trainer.model.model.proj.weight.grad,
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.cpu
def test_absent_teacher_skips_forward_and_logs_zero_rows():
    inputs, completions = _sample_inputs()
    inputs["teacher_ids"] = torch.tensor([0, 0, 0], dtype=torch.long)  # math only
    trainer, stored = _build_bare_trainer(scripted_completions=completions)

    loss = trainer.compute_loss(trainer.model, inputs)
    loss.backward()

    assert trainer.teacher_models["math"].forward_calls == 1
    assert trainer.teacher_models["search"].forward_calls == 0
    # Both teachers still register their metric keys; absent teacher records rows=0 for world-uniform collective flush.
    search_entries = [(m, r) for m, _, r in stored if "opd_loss/search" in m]
    assert len(search_entries) == 1 and search_entries[0][1] == 0


@pytest.mark.cpu
def test_offload_teachers_keeps_teachers_on_cpu_and_matches_resident_loss():
    inputs, completions = _sample_inputs()
    resident, _ = _build_bare_trainer(offload_teachers=False, scripted_completions=completions)
    offloaded, _ = _build_bare_trainer(offload_teachers=True, scripted_completions=completions)

    loss_resident = resident.compute_loss(resident.model, inputs)
    loss_offloaded = offloaded.compute_loss(offloaded.model, inputs)
    assert loss_offloaded.item() == pytest.approx(loss_resident.item(), rel=1e-6, abs=1e-7)
    for teacher in offloaded.teacher_models.values():
        assert next(teacher.parameters()).device.type == "cpu"


@pytest.mark.cpu
def test_rollout_generation_restores_training_and_gradient_checkpointing():
    inputs, completions = _sample_inputs()
    trainer, _ = _build_bare_trainer(num_generations=2, scripted_completions=completions.repeat_interleave(2, dim=0))
    trainer.model.train()
    trainer.model.is_gradient_checkpointing = True

    loss = trainer.compute_loss(trainer.model, inputs)
    assert torch.isfinite(loss)
    assert trainer.model.generate_calls == 1
    assert trainer.model.training is True
    assert trainer.model.is_gradient_checkpointing is True


@pytest.mark.cpu
def test_constructor_rejects_mismatched_teacher_tokenizer():
    student = _StubCausalLM(seed=0)
    teacher = _StubCausalLM(seed=1)
    bad_vocab = {**TOKENS, "t0": 999}
    args = MultiTeacherOPDConfig(output_dir="/tmp/mt", opd_loss="reverse_kl")

    def init_config(self, kwargs, **explicit):
        self.parallelism_config = explicit["parallelism_config"]
        return {**kwargs, "model": explicit["model"]}

    with (
        mock.patch.object(mt_opd, "resolve_trainer_model", lambda model, *a, **k: model),
        mock.patch.object(DistributedMultiTeacherOPDTrainer, "_init_distributed_config", init_config),
        mock.patch.object(Trainer, "__init__", lambda self, model, **kw: vars(self).update(kw, model=model)),
        mock.patch.object(_StubCausalLM, "add_model_tags", create=True),
        mock.patch.object(DistributedMultiTeacherOPDTrainer, "_configure_distributed_modes"),
        pytest.raises(ValueError, match="disagree on"),
    ):
        DistributedMultiTeacherOPDTrainer(
            student_model=student,
            teacher_models={"math": teacher},
            teacher_tokenizers={"math": _StubTokenizer(bad_vocab)},
            args=args,
            processing_class=_StubTokenizer(TOKENS),
            parallelism_config=ParallelismConfig(),
        )


@pytest.mark.cpu
def test_padded_teacher_vocab_slices_to_tokenizer_width():
    inputs, completions = _sample_inputs()
    trainer, _ = _build_bare_trainer(
        opd_loss="reverse_kl",
        scripted_completions=completions,
        teacher_vocab_rows={"math": VOCAB + 4, "search": VOCAB},
    )
    loss = trainer.compute_loss(trainer.model, inputs)
    loss.backward()
    assert torch.isfinite(loss)
    assert trainer.model.lm_head.weight.grad.abs().sum().item() > 0


@pytest.mark.cpu
def test_prediction_step_routes_through_compute_loss_without_labels():
    inputs, completions = _sample_inputs()
    trainer, stored = _build_bare_trainer(scripted_completions=completions)
    trainer.args.generation_do_sample = True
    trainer._prepare_inputs = lambda batch: batch
    trainer.model.eval()

    loss, logits, labels = trainer.prediction_step(trainer.model, inputs, prediction_loss_only=True)
    assert loss is not None and torch.isfinite(loss)
    assert logits is None and labels is None
    assert trainer.model.last_generate_kwargs["do_sample"] is False
    assert any(mode == "eval" for _, mode, _ in stored)


@pytest.mark.cpu
def test_sampled_reverse_kl_terms_identity_has_zero_advantage():
    logp = torch.tensor([[-1.2, -0.4], [-2.5, -0.1]], requires_grad=True)
    surrogate, kl = sampled_reverse_kl_terms(logp, logp.detach(), temperature=1.0)
    assert kl.abs().max().item() < 1e-6
    assert surrogate.abs().max().item() < 1e-6
    surrogate.sum().backward()
    assert logp.grad.abs().max().item() < 1e-6


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
