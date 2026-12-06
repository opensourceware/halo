"""Multi-teacher on-policy distillation (MT-OPD / MOPD): the student samples completions on-policy and each prompt's
routed frozen domain teacher supplies dense token-level supervision. Supports full-vocab divergences (full or chunked)
and MiMo-style sampled-token reverse-KL policy-gradient distillation."""

import contextlib
import functools
import logging
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass

import torch
import torch.nn as nn
from datasets import Dataset, IterableDataset
from transformers import DataCollator, PreTrainedModel, PreTrainedTokenizerBase, Trainer
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.trainer_callback import TrainerCallback

from halo.configs.distillation import MultiTeacherOPDConfig
from halo.data.turn_markers import resolve_eos_token_ids
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.logprobs import logit_chunk_rows, map_token_chunks
from halo.model_loading.dtype import resolve_training_dtype
from halo.model_loading.parallel.frozen_models import place_and_freeze
from halo.model_loading.parallel.peft_setup import peft_bf16_autocast, prepare_policy_model
from halo.model_loading.parallel.whole_model import resolve_trainer_model
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.attention.gpt_oss_sinks import (
    NEUTRALIZED_TEACHER_SINKS_COST,
    SINK_CARRYING_ATTN_HINT,
    SinksPolicy,
    stamped_sinks_policy,
)
from halo.runtime.ranks import is_global_main_process
from halo.trainers.construction.training_args_overrides import keep_all_dataset_columns
from halo.trainers.distillation.divergences import (
    pooled_token_mean,
    projected_divergence,
    require_divergence,
    resolve_shared_vocab_width,
    softened_log_probs,
    temperature_rescaled,
    token_divergence,
)
from halo.trainers.distillation.teacher_distillation import reject_lowp_teacher
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.full_logits_memory import LogitsWidth, warn_if_full_logits_large
from halo.trainers.head_projection import HeadProjector
from halo.trainers.hidden_state_forward import (
    HiddenStateForwardMixin,
    ProjectedModel,
    reject_metrics_reading_logits,
)
from halo.trainers.metrics.stored_metrics import StoredMetricsMixin

logger = logging.getLogger(__name__)

# Full-logits peak planes: student logits, student grad, and one active teacher's logits.
_FULL_LOGITS_PLANES = 3
_SAMPLED_REVERSE_KL = "sampled_reverse_kl"


@dataclass(frozen=True)
class _ChunkedTeacherModules:
    student: ProjectedModel
    teachers: dict[str, ProjectedModel]


@dataclass(frozen=True)
class _RolloutBatch:
    full_ids: torch.Tensor
    full_mask: torch.Tensor
    position_ids: torch.Tensor
    completion_ids: torch.Tensor
    completion_mask: torch.Tensor
    teacher_ids: torch.Tensor
    prompt_len: int
    eos_found: torch.Tensor


@dataclass(frozen=True)
class _TeacherChunkTarget:
    name: str
    weight: float
    row_indices: torch.Tensor
    positions: torch.Tensor
    targets: torch.Tensor
    vocab_width: int | None
    head: HeadProjector
    rows: list[torch.Tensor]
    teacher_logp: torch.Tensor | None = None


def _project_teacher_on_device(head: HeadProjector, *rows: torch.Tensor) -> torch.Tensor:
    """Project teacher rows on ``rows[0].device``, streaming only the head weight when the teacher is CPU-offloaded."""
    device = rows[0].device
    if head.weight.device == device:
        return head.project(*rows)
    on_device = HeadProjector(
        weight=head.weight.to(device),
        bias=None if head.bias is None else head.bias.to(device),
        adapters=head.adapters,
        transform=head.transform,
        casts_adapter_input=head.casts_adapter_input,
    )
    return on_device.project(*rows)


def build_completion_mask(
    completion_ids: torch.Tensor,
    stop_token_ids: set[int],
    *,
    exclude_eos: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(mask, eos_found)`` for generated ``[B, C]`` completions: 1 through the first stop token (exclusive when
    ``exclude_eos``), 0 after it; ``eos_found`` is ``[B]`` float indicating rows that hit a stop token."""
    batch_size, comp_len = completion_ids.shape
    device = completion_ids.device
    if comp_len == 0 or not stop_token_ids:
        return (
            torch.ones((batch_size, comp_len), dtype=torch.bool, device=device),
            torch.zeros(batch_size, dtype=torch.float32, device=device),
        )
    stop_ids = torch.tensor(sorted(stop_token_ids), dtype=completion_ids.dtype, device=device)
    is_stop = torch.isin(completion_ids, stop_ids)
    eos_found = is_stop.any(dim=-1)
    first_stop = is_stop.int().argmax(dim=-1)
    positions = torch.arange(comp_len, device=device).unsqueeze(0)
    limit = torch.where(eos_found, first_stop, torch.full_like(first_stop, comp_len))
    mask = positions < limit.unsqueeze(1) if exclude_eos else positions <= limit.unsqueeze(1)
    # Rows without EOS have limit == comp_len, so both branches keep all comp_len tokens.
    return mask, eos_found.float()


def sampled_token_logprobs(
    logits: torch.Tensor, targets: torch.Tensor, temperature: float
) -> torch.Tensor:
    """``[B, C]`` softened fp32 log-probs at ``targets``, computed in checkpointed token chunks."""

    def per_chunk(chunk_logits: torch.Tensor, chunk_targets: torch.Tensor) -> torch.Tensor:
        return softened_log_probs(chunk_logits, temperature).gather(-1, chunk_targets.unsqueeze(-1)).squeeze(-1)

    return map_token_chunks(per_chunk, logits, targets)


def sampled_reverse_kl_terms(
    student_logp: torch.Tensor,
    teacher_logp: torch.Tensor,
    temperature: float,
    advantage_clip: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(surrogate_loss, sampled_kl)`` per token for MiMo-style sampled reverse-KL OPD:
    ``A_t = sg[log pi_T(y_t) - log pi_S(y_t)]``, ``L_t = -A_t * log pi_S(y_t) * T**2``."""
    detached_student = student_logp.detach()
    detached_teacher = teacher_logp.detach()
    advantage = detached_teacher - detached_student
    if advantage_clip is not None:
        advantage = advantage.clamp(min=-advantage_clip, max=advantage_clip)
    surrogate = temperature_rescaled(-(advantage * student_logp), temperature)
    sampled_kl = detached_student - detached_teacher
    return surrogate, sampled_kl


def _build_position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    """0-indexed causal positions under left padding; masked tokens clamp to 0."""
    positions = attention_mask.long().cumsum(dim=-1) - 1
    return positions.masked_fill(attention_mask == 0, 0)


def _freeze_on_cpu(model: nn.Module) -> None:
    """Freeze parameters on CPU in eval mode for ``offload_teachers_to_cpu``."""
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    model.to("cpu")


class DistributedMultiTeacherOPDTrainer(
    HiddenStateForwardMixin, StoredMetricsMixin, DistributedTrainerMixin, Trainer
):
    """On-policy distillation from a map of domain-specialized frozen teachers. Each prompt row routes to its teacher
    key while the student runs one unified forward over the mixed micro-batch."""

    _tag_names = ["trl", "distillation", "on-policy-distillation", "multi-teacher-opd"]
    LOSS_IS_OWN_MEAN = True
    SUPPORTS_CP = False
    SUPPORTS_LOWP_PRECISION = True
    _chunked_modules: _ChunkedTeacherModules | None = None

    PP_REFUSAL = (
        "each step runs on-policy student generation followed by per-domain frozen teacher forwards whose "
        "token distributions feed the student loss on the same micro-batch; pipeline stages neither run "
        "autoregressive decoding nor hold whole frozen teachers"
    )

    def __init__(
        self,
        student_model: str | PreTrainedModel | nn.Module,
        teacher_models: Mapping[str, PreTrainedModel | nn.Module],
        teacher_tokenizers: Mapping[str, PreTrainedTokenizerBase],
        teacher_weights: Mapping[str, float] | None = None,
        args: MultiTeacherOPDConfig | None = None,
        data_collator: DataCollator | None = None,
        train_dataset: Dataset | IterableDataset | None = None,
        eval_dataset: Dataset | IterableDataset | dict[str, Dataset] | None = None,
        processing_class: PreTrainedTokenizerBase | None = None,
        compute_metrics: Callable | None = None,
        callbacks: list[TrainerCallback] | None = None,
        optimizers: tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None] = (None, None),
        preprocess_logits_for_metrics: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        peft_config=None,
        parallelism_config: ParallelismConfig = None,
        save_sharded_ep: bool = False,
        dataset_presharded: bool = False,
        **kwargs,
    ):
        if processing_class is None:
            raise ValueError("processing_class (tokenizer) must be provided.")
        if not teacher_models:
            raise ValueError("teacher_models must contain at least one loaded frozen teacher.")
        if set(teacher_tokenizers) != set(teacher_models):
            raise ValueError(
                f"teacher_tokenizers keys {sorted(teacher_tokenizers)} must match teacher_models keys "
                f"{sorted(teacher_models)}."
            )
        weights = dict(teacher_weights or {})
        unknown_weights = sorted(set(weights) - set(teacher_models))
        if unknown_weights:
            raise ValueError(
                f"teacher_weights names unknown teacher(s) {unknown_weights}; available: {sorted(teacher_models)}."
            )

        for name, teacher in teacher_models.items():
            if isinstance(teacher, str):
                raise TypeError(
                    f"teacher_models[{name!r}] must be an already-loaded module, not a path string. "
                    f"Load each frozen teacher through load_frozen_auxiliary_model."
                )
            if stamped_sinks_policy(teacher) is SinksPolicy.NEUTRALIZED:
                raise ValueError(
                    f"Teacher {name!r} has neutralized attention sinks (reset_sinks=True), and "
                    f"{NEUTRALIZED_TEACHER_SINKS_COST}. Load teachers with reset_sinks=False on a sink-carrying "
                    f"attention implementation ({SINK_CARRYING_ATTN_HINT})."
                )
            reject_lowp_teacher(teacher)

        if isinstance(student_model, str) and parallelism_config is not None and parallelism_config.lowp.enabled:
            raise ValueError(
                f"student_model is a path ({student_model!r}), and the trainer loads a path without "
                f"lowp_precision={parallelism_config.lowp.precision!r}. Load the student with "
                f"load_distributed_model under this parallelism_config and pass the module."
            )

        student_model = resolve_trainer_model(student_model, args, parallelism_config=parallelism_config)
        dist_kwargs = self._init_distributed_config(
            kwargs,
            training_args=args,
            model=student_model,
            parallelism_config=parallelism_config,
            save_sharded_ep=save_sharded_ep,
            dataset_presharded=dataset_presharded,
        )
        student_model = dist_kwargs.pop("model")

        student_model, self._peft_has_been_casted_to_bf16 = prepare_policy_model(
            student_model, peft_config, args, disable_dropout=False
        )
        keep_all_dataset_columns(args)

        self.teacher_names: tuple[str, ...] = tuple(sorted(teacher_models))
        self.teacher_models: dict[str, nn.Module] = {name: teacher_models[name] for name in self.teacher_names}
        self.teacher_weights: dict[str, float] = {
            name: float(weights.get(name, 1.0)) for name in self.teacher_names
        }
        self._is_sampled_loss = args.opd_loss == _SAMPLED_REVERSE_KL
        self.opd_loss_fn = (
            None
            if self._is_sampled_loss
            else require_divergence(args.opd_loss, jsd_beta=args.opd_jsd_beta)
        )
        self._last_logged_rollout_step = -1

        super().__init__(
            model=student_model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            compute_metrics=compute_metrics,
            callbacks=callbacks,
            optimizers=optimizers,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics,
            **dist_kwargs,
        )

        self.model.add_model_tags(self._tag_names)
        self._configure_distributed_modes()

        tokenizer = resolve_tokenizer(self.processing_class)
        self._stop_token_ids = set(
            resolve_eos_token_ids(
                tokenizer,
                getattr(self.model, "config", None),
                getattr(self.model, "generation_config", None),
            )
        )
        self._teacher_vocab_widths: dict[str, int | None] = {}
        for name in self.teacher_names:
            teacher = self.teacher_models[name]
            width = resolve_shared_vocab_width(
                self.model.config, teacher.config, tokenizer, teacher_tokenizers[name]
            )
            self._teacher_vocab_widths[name] = width
            if self.args.offload_teachers_to_cpu:
                _freeze_on_cpu(teacher)
            else:
                place_and_freeze(teacher, self.model)

        if self.args.use_chunked_distillation_loss:
            reject_metrics_reading_logits(self.compute_metrics, self.preprocess_logits_for_metrics)
            self._resolve_chunked_modules()
        self._warn_if_full_logits_large()
        if is_global_main_process():
            placement = "CPU (streamed per teacher)" if self.args.offload_teachers_to_cpu else str(self.accelerator.device)
            logger.info(
                "Multi-teacher OPD ready: teachers=%s weights=%s loss=%s placement=%s",
                list(self.teacher_names),
                self.teacher_weights,
                self.args.opd_loss,
                placement,
            )

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, CausalLMOutputWithPast]:
        if "prompt_ids" not in inputs or "teacher_ids" not in inputs:
            raise KeyError(
                "DistributedMultiTeacherOPDTrainer expects prompt_ids, prompt_mask and teacher_ids from "
                "MultiTeacherPromptCollator."
            )
        prompt_ids = inputs["prompt_ids"]
        prompt_mask = inputs["prompt_mask"]
        teacher_ids = inputs["teacher_ids"]

        real_prompts = self.eval_split_rows(prompt_ids.size(0))
        rollout = self._generate_on_policy_rollouts(model, prompt_ids, prompt_mask, teacher_ids)
        real_rows = real_prompts * self.args.num_generations
        active_mask = rollout.completion_mask.clone()
        if real_rows < active_mask.size(0):
            active_mask[real_rows:] = False

        if self.args.use_chunked_distillation_loss:
            loss, per_teacher_stats = self._chunked_multi_teacher_loss(model, rollout, active_mask)
        else:
            loss, per_teacher_stats = self._full_logits_multi_teacher_loss(model, rollout, active_mask)

        self._record_step_metrics(rollout, active_mask, real_rows, loss, per_teacher_stats, model.training)
        if model.training:
            self._maybe_log_rollout_sample(rollout)

        if return_outputs:
            return loss, CausalLMOutputWithPast()
        return loss

    def prediction_step(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor],
        prediction_loss_only: bool = True,
        ignore_keys: list[str] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Route evaluation directly through :meth:`compute_loss`: prompt batches carry no ``labels`` column, which
        would otherwise make HF ``Trainer.prediction_step`` call ``model(**inputs)``."""
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            loss = self.compute_loss(model, inputs).detach()
        return loss, None, None

    @contextlib.contextmanager
    def _active_teacher(self, name: str) -> Iterator[nn.Module]:
        """Yields frozen teacher ``name`` on the student's device; returns it to CPU if offloading is enabled."""
        teacher = self.teacher_models[name]
        if not self.args.offload_teachers_to_cpu:
            yield teacher
            return
        device = self.accelerator.device
        teacher.to(device)
        try:
            yield teacher
        finally:
            teacher.to("cpu")

    def _generate_on_policy_rollouts(
        self,
        model: nn.Module,
        prompt_ids: torch.Tensor,
        prompt_mask: torch.Tensor,
        teacher_ids: torch.Tensor,
    ) -> _RolloutBatch:
        """Sample ``num_generations`` completions on-policy from ``model`` with KV-cache enabled."""
        num_gen = self.args.num_generations
        if num_gen > 1:
            prompt_ids = prompt_ids.repeat_interleave(num_gen, dim=0)
            prompt_mask = prompt_mask.repeat_interleave(num_gen, dim=0)
            teacher_ids = teacher_ids.repeat_interleave(num_gen, dim=0)

        prompt_len = prompt_ids.size(1)
        tokenizer = resolve_tokenizer(self.processing_class)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

        was_training = model.training
        # Use deterministic greedy rollouts during evaluation so eval metrics have zero sampling noise.
        do_sample = self.args.generation_do_sample and was_training
        gen_kwargs: dict = {
            "max_new_tokens": self.args.max_completion_length,
            "do_sample": do_sample,
            "pad_token_id": pad_id,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs["temperature"] = self.args.generation_temperature
            gen_kwargs["top_p"] = self.args.generation_top_p
            if self.args.generation_top_k is not None:
                gen_kwargs["top_k"] = self.args.generation_top_k
        if self._stop_token_ids:
            gen_kwargs["eos_token_id"] = sorted(self._stop_token_ids)

        unwrapped = self.accelerator.unwrap_model(model)
        gen_model = model if hasattr(model, "generate") else unwrapped
        gc_enabled = bool(
            unwrapped.is_activation_checkpointing
            if hasattr(unwrapped, "is_activation_checkpointing")
            else getattr(unwrapped, "is_gradient_checkpointing", False)
        )
        prev_use_cache = getattr(unwrapped.config, "use_cache", None)

        model.eval()
        if gc_enabled:
            if hasattr(unwrapped, "activation_checkpointing_disable"):
                unwrapped.activation_checkpointing_disable()
            else:
                unwrapped.gradient_checkpointing_disable()
        if prev_use_cache is not None:
            unwrapped.config.use_cache = True
        try:
            with torch.no_grad(), peft_bf16_autocast(self._peft_has_been_casted_to_bf16, self.accelerator.device):
                sequences = gen_model.generate(
                    input_ids=prompt_ids,
                    attention_mask=prompt_mask,
                    **gen_kwargs,
                )
        finally:
            if prev_use_cache is not None:
                unwrapped.config.use_cache = prev_use_cache
            if gc_enabled:
                if hasattr(unwrapped, "activation_checkpointing_enable"):
                    unwrapped.activation_checkpointing_enable(
                        activation_checkpointing_kwargs=self.args.gradient_checkpointing_kwargs
                    )
                else:
                    unwrapped.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs=self.args.gradient_checkpointing_kwargs
                    )
            if was_training:
                model.train()

        completion_ids = sequences[:, prompt_len:]
        completion_mask, eos_found = build_completion_mask(
            completion_ids,
            self._stop_token_ids,
            exclude_eos=self.args.opd_exclude_eos,
        )
        # Keep attention valid over all completion tokens up to EOS even when opd_exclude_eos drops EOS from loss.
        attn_completion_mask, _ = build_completion_mask(
            completion_ids,
            self._stop_token_ids,
            exclude_eos=False,
        )
        full_mask = torch.cat([prompt_mask, attn_completion_mask.to(prompt_mask.dtype)], dim=1)
        position_ids = _build_position_ids(full_mask)
        return _RolloutBatch(
            full_ids=sequences,
            full_mask=full_mask,
            position_ids=position_ids,
            completion_ids=completion_ids,
            completion_mask=completion_mask,
            teacher_ids=teacher_ids,
            prompt_len=prompt_len,
            eos_found=eos_found,
        )

    def _full_logits_multi_teacher_loss(
        self,
        model: nn.Module,
        rollout: _RolloutBatch,
        active_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, dict[str, float]]]:
        """One unified student forward; each present teacher scores only its routed rows."""
        comp_len = rollout.completion_ids.size(1)
        with peft_bf16_autocast(self._peft_has_been_casted_to_bf16, self.accelerator.device):
            student_outputs = model(
                input_ids=rollout.full_ids,
                attention_mask=rollout.full_mask,
                position_ids=rollout.position_ids,
                use_cache=False,
            )

        if comp_len == 0:
            zero = student_outputs.logits.sum() * 0.0
            return zero, {}

        # Position prompt_len - 1 predicts completion_ids[:, 0]; prompt_len + comp_len - 2 predicts completion_ids[:, -1].
        start = rollout.prompt_len - 1
        end = start + comp_len
        student_comp_logits = student_outputs.logits[:, start:end, :]

        total_weighted_loss = student_comp_logits.new_zeros((), dtype=torch.float32)
        total_weight_mass = student_comp_logits.new_zeros((), dtype=torch.float32)
        per_teacher_stats: dict[str, dict[str, float]] = {}

        for t_idx, name in enumerate(self.teacher_names):
            row_indices = (rollout.teacher_ids == t_idx).nonzero(as_tuple=True)[0]
            if row_indices.numel() == 0:
                continue

            sub_mask = active_mask[row_indices]
            sub_targets = rollout.completion_ids[row_indices]
            width = self._teacher_vocab_widths[name]
            sub_student = student_comp_logits[row_indices, :, :width]

            with self._active_teacher(name) as teacher, torch.no_grad():
                teacher_outputs = teacher(
                    input_ids=rollout.full_ids[row_indices],
                    attention_mask=rollout.full_mask[row_indices],
                    position_ids=rollout.position_ids[row_indices],
                    use_cache=False,
                )
                sub_teacher = teacher_outputs.logits[:, start:end, :width]

            if self._is_sampled_loss:
                student_logp = sampled_token_logprobs(sub_student, sub_targets, self.args.opd_temperature)
                with torch.no_grad():
                    teacher_logp = sampled_token_logprobs(sub_teacher, sub_targets, self.args.opd_temperature)
                per_token_loss, per_token_kl = sampled_reverse_kl_terms(
                    student_logp,
                    teacher_logp,
                    self.args.opd_temperature,
                    advantage_clip=self.args.opd_advantage_clip,
                )
            else:
                per_token_loss = token_divergence(
                    self.opd_loss_fn, sub_student, sub_teacher, self.args.opd_temperature
                )
                with torch.no_grad():
                    student_logp = sampled_token_logprobs(sub_student.detach(), sub_targets, self.args.opd_temperature)
                    teacher_logp = sampled_token_logprobs(sub_teacher, sub_targets, self.args.opd_temperature)
                    per_token_kl = student_logp - teacher_logp

            weight = self.teacher_weights[name]
            mask_f = sub_mask.to(torch.float32)
            token_count = mask_f.sum()
            total_weighted_loss = total_weighted_loss + weight * (per_token_loss.float() * mask_f).sum()
            total_weight_mass = total_weight_mass + weight * token_count

            per_teacher_stats[name] = {
                "rows": float(row_indices.numel()),
                "opd_loss": float(pooled_token_mean(per_token_loss.detach(), sub_mask).item()),
                "sampled_kl": float(pooled_token_mean(per_token_kl.detach(), sub_mask).item()),
                "teacher_margin": float(pooled_token_mean((-per_token_kl).detach(), sub_mask).item()),
                "completion_length": float(sub_mask.float().sum(dim=-1).mean().item()),
            }

        if total_weight_mass.item() == 0.0:
            loss = student_comp_logits.sum() * 0.0
        else:
            loss = total_weighted_loss / total_weight_mass
        return loss, per_teacher_stats

    def _chunked_multi_teacher_loss(
        self,
        model: nn.Module,
        rollout: _RolloutBatch,
        active_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, dict[str, float]]]:
        """Chunked hidden-state projection: never builds ``[B, C, V]`` logits for student or any teacher."""
        modules = self._resolve_chunked_modules()
        seq_len = rollout.full_ids.size(1)
        start = rollout.prompt_len - 1
        comp_len = rollout.completion_ids.size(1)

        teacher_targets: list[_TeacherChunkTarget] = []
        for t_idx, name in enumerate(self.teacher_names):
            row_indices = (rollout.teacher_ids == t_idx).nonzero(as_tuple=True)[0]
            if row_indices.numel() == 0:
                continue
            sub_mask = active_mask[row_indices]
            local_rows, cols = sub_mask.nonzero().unbind(-1)
            global_rows = row_indices[local_rows]
            # Position in the flattened [B, seq_len] hidden tensor predicting completion col.
            student_positions = global_rows * seq_len + (start + cols)
            teacher_positions = local_rows * seq_len + (start + cols)
            sub_targets = rollout.completion_ids[global_rows, cols]
            width = self._teacher_vocab_widths[name]

            with self._active_teacher(name) as _teacher, torch.no_grad():
                teacher_mod = modules.teachers[name]
                teacher_hidden = teacher_mod.backbone(
                    input_ids=rollout.full_ids[row_indices],
                    attention_mask=rollout.full_mask[row_indices],
                    position_ids=rollout.position_ids[row_indices],
                    use_cache=False,
                ).last_hidden_state
                teacher_head = teacher_mod.head.projector(width)
                teacher_rows = teacher_head.head_inputs_at(teacher_hidden, teacher_positions)
                teacher_logp = None
                if self._is_sampled_loss and sub_targets.numel() > 0:
                    teacher_logp, _ = teacher_head.logprobs(
                        teacher_rows, sub_targets, self.args.opd_temperature, compute_entropy=False
                    )
                    teacher_rows = []
                elif self.args.offload_teachers_to_cpu:
                    teacher_rows = [tensor.detach().clone() for tensor in teacher_rows]

            teacher_targets.append(
                _TeacherChunkTarget(
                    name=name,
                    weight=self.teacher_weights[name],
                    row_indices=row_indices,
                    positions=student_positions,
                    targets=sub_targets,
                    vocab_width=width,
                    head=teacher_head,
                    rows=teacher_rows,
                    teacher_logp=teacher_logp,
                )
            )

        per_teacher_stats: dict[str, dict[str, float]] = {}
        unwrapped = self.accelerator.unwrap_model(model)
        student_fn = functools.partial(
            self._projected_student_loss,
            teacher_targets=teacher_targets,
            active_mask=active_mask,
            comp_len=comp_len,
            per_teacher_stats=per_teacher_stats,
        )
        loss = self._chunked_forward_redirection(
            model,
            unwrapped,
            student_fn,
            input_ids=rollout.full_ids,
            attention_mask=rollout.full_mask,
            position_ids=rollout.position_ids,
        )
        return loss, per_teacher_stats

    def _projected_student_loss(
        self,
        *,
        teacher_targets: list[_TeacherChunkTarget],
        active_mask: torch.Tensor,
        comp_len: int,
        per_teacher_stats: dict[str, dict[str, float]],
        **model_inputs,
    ) -> torch.Tensor:
        modules = self._resolve_chunked_modules()
        autocast = functools.partial(peft_bf16_autocast, self._peft_has_been_casted_to_bf16, self.accelerator.device)
        with autocast():
            hidden = self._backbone_last_hidden_state(modules.student.backbone, **model_inputs)

        if comp_len == 0 or not teacher_targets:
            return hidden.sum() * 0.0

        total_weighted_loss = hidden.new_zeros((), dtype=torch.float32)
        total_weight_mass = hidden.new_zeros((), dtype=torch.float32)

        for target in teacher_targets:
            sub_mask = active_mask[target.row_indices]
            token_count = target.positions.numel()
            if token_count == 0:
                per_teacher_stats[target.name] = {
                    "rows": float(target.row_indices.numel()),
                    "opd_loss": 0.0,
                    "sampled_kl": 0.0,
                    "teacher_margin": 0.0,
                    "completion_length": 0.0,
                }
                continue

            with autocast():
                student_head = modules.student.head.projector(target.vocab_width)
                student_rows = student_head.head_inputs_at(hidden, target.positions)

            def project_student(*rows: torch.Tensor, _head: HeadProjector = student_head) -> torch.Tensor:
                with autocast():
                    return _head.project(*rows)

            if self._is_sampled_loss:
                per_token_loss, per_token_kl = self._projected_sampled_reverse_kl(
                    student_head,
                    student_rows,
                    target,
                )
            else:
                teacher_project = functools.partial(_project_teacher_on_device, target.head)
                per_token_loss = projected_divergence(
                    self.opd_loss_fn,
                    project_student,
                    student_rows,
                    teacher_project,
                    target.rows,
                    self.args.opd_temperature,
                    vocab=student_head.width,
                )
                with torch.no_grad():
                    per_token_kl = self._projected_sampled_kl_metric(
                        project_student,
                        student_rows,
                        target,
                        vocab=student_head.width,
                    )

            total_weighted_loss = total_weighted_loss + target.weight * per_token_loss.float().sum()
            total_weight_mass = total_weight_mass + target.weight * float(token_count)
            per_teacher_stats[target.name] = {
                "rows": float(target.row_indices.numel()),
                "opd_loss": float(per_token_loss.detach().float().mean().item()),
                "sampled_kl": float(per_token_kl.detach().float().mean().item()),
                "teacher_margin": float((-per_token_kl).detach().float().mean().item()),
                "completion_length": float(sub_mask.float().sum(dim=-1).mean().item()),
            }

        if total_weight_mass.item() == 0.0:
            return hidden.sum() * 0.0
        return total_weighted_loss / total_weight_mass

    def _projected_sampled_reverse_kl(
        self,
        student_head: HeadProjector,
        student_rows: list[torch.Tensor],
        target: _TeacherChunkTarget,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        student_logp, _ = student_head.logprobs(
            student_rows, target.targets, self.args.opd_temperature, compute_entropy=False
        )
        return sampled_reverse_kl_terms(
            student_logp,
            target.teacher_logp,
            self.args.opd_temperature,
            advantage_clip=self.args.opd_advantage_clip,
        )

    @torch.no_grad()
    def _projected_sampled_kl_metric(
        self,
        student_project: Callable[..., torch.Tensor],
        student_rows: list[torch.Tensor],
        target: _TeacherChunkTarget,
        *,
        vocab: int,
    ) -> torch.Tensor:
        student_count = len(student_rows)
        temperature = self.args.opd_temperature
        chunk_rows = logit_chunk_rows(vocab)
        out = []
        for chunk in zip(
            *(tensor.split(chunk_rows) for tensor in (target.targets, *student_rows, *target.rows)),
            strict=True,
        ):
            chunk_targets = chunk[0]
            s_logits = student_project(*chunk[1 : 1 + student_count])
            t_logits = _project_teacher_on_device(target.head, *chunk[1 + student_count :])
            s_logp = softened_log_probs(s_logits, temperature).gather(-1, chunk_targets.unsqueeze(-1)).squeeze(-1)
            t_logp = softened_log_probs(t_logits, temperature).gather(-1, chunk_targets.unsqueeze(-1)).squeeze(-1)
            out.append(s_logp - t_logp)
        return torch.cat(out, dim=0)

    def _record_step_metrics(
        self,
        rollout: _RolloutBatch,
        active_mask: torch.Tensor,
        real_rows: int,
        loss: torch.Tensor,
        per_teacher_stats: dict[str, dict[str, float]],
        is_training: bool,
    ) -> None:
        mode = "train" if is_training else "eval"
        real_slice = active_mask[:real_rows]
        mean_comp_len = float(real_slice.float().sum(dim=-1).mean().item()) if real_rows > 0 else 0.0
        eos_rate = float(rollout.eos_found[:real_rows].mean().item()) if real_rows > 0 else 0.0

        total_rows = sum(stats["rows"] for stats in per_teacher_stats.values())
        mean_sampled_kl = (
            sum(stats["sampled_kl"] * stats["rows"] for stats in per_teacher_stats.values()) / total_rows
            if total_rows > 0
            else 0.0
        )
        mean_margin = -mean_sampled_kl

        self.store_batch_metrics(
            {
                "opd_loss": loss.detach(),
                "sampled_kl": mean_sampled_kl,
                "teacher_margin": mean_margin,
                "completion_length": mean_comp_len,
                "eos_rate": eos_rate,
            },
            mode,
            real_rows,
        )
        # Register every configured teacher's metric keys on every rank (rows=0 contributes nothing to the world mean).
        for name in self.teacher_names:
            stats = per_teacher_stats.get(name)
            row_count = int(stats["rows"]) if stats is not None else 0
            self.store_metrics(
                {
                    f"opd_loss/{name}": stats["opd_loss"] if stats is not None else 0.0,
                    f"sampled_kl/{name}": stats["sampled_kl"] if stats is not None else 0.0,
                    f"teacher_margin/{name}": stats["teacher_margin"] if stats is not None else 0.0,
                    f"completion_length/{name}": stats["completion_length"] if stats is not None else 0.0,
                },
                train_eval=mode,
                rows=row_count,
            )

    def _maybe_log_rollout_sample(self, rollout: _RolloutBatch) -> None:
        interval = self.args.rollout_log_interval
        if interval <= 0 or not is_global_main_process():
            return
        step = int(self.state.global_step)
        if step == self._last_logged_rollout_step or step % interval != 0:
            return
        self._last_logged_rollout_step = step
        tokenizer = resolve_tokenizer(self.processing_class)
        teacher_name = self.teacher_names[int(rollout.teacher_ids[0].item())]
        comp_tokens = rollout.completion_ids[0][rollout.completion_mask[0]]
        preview = tokenizer.decode(comp_tokens[:80], skip_special_tokens=False).replace("\n", "\\n")
        logger.info(
            "Step %d rollout sample [teacher=%s, tokens=%d]: %s",
            step,
            teacher_name,
            int(rollout.completion_mask[0].sum().item()),
            preview,
        )

    def _resolve_chunked_modules(self) -> _ChunkedTeacherModules:
        if self._chunked_modules is None:
            self._chunked_modules = _ChunkedTeacherModules(
                student=self._resolve_projected_model(self.model),
                teachers={
                    name: self._resolve_projected_model(teacher)
                    for name, teacher in self.teacher_models.items()
                },
            )
        return self._chunked_modules

    def _warn_if_full_logits_large(self) -> None:
        if self.args.use_chunked_distillation_loss or not torch.cuda.is_available():
            return
        vocab = max(
            model.config.get_text_config().vocab_size
            for model in (self.accelerator.unwrap_model(self.model), *self.teacher_models.values())
        )
        warn_if_full_logits_large(
            self.args,
            LogitsWidth(self.args.max_completion_length, "max_completion_length"),
            vocab,
            self.accelerator.device,
            bytes_per_logit=_FULL_LOGITS_PLANES * resolve_training_dtype(self.args).itemsize,
            loss="multi-teacher OPD loss",
            remedy="Set use_chunked_distillation_loss: true to project completion logits in chunks",
        )
