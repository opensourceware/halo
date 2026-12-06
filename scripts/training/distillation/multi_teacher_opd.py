#!/usr/bin/env python
"""Distributed multi-teacher on-policy distillation (MT-OPD / MOPD): the student samples completions on-policy and
each prompt's routed frozen domain teacher supervises the rollout tokens."""

import logging

from datasets import DatasetDict
from transformers import AutoConfig, AutoTokenizer, PretrainedConfig, PreTrainedModel, PreTrainedTokenizerBase

from halo.configs.distillation import MultiTeacherOPDConfig, MultiTeacherOPDScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.chat_render import render_generation_prompt
from halo.data.collators.collator_rules import evaluation_batch_size, rows_reach_varlen_kernel
from halo.data.collators.multi_teacher_opd import MultiTeacherPromptCollator
from halo.data.conversation import (
    as_conversation,
    chat_template_kwargs,
    fold_system_into_conversation,
    template_column_kwargs,
)
from halo.data.pipeline.coordinated_map import coordinated_map_and_filter, resolve_map_num_proc
from halo.data.render_columns import reject_missing_render_column, render_column_checks_across_ranks
from halo.data.sources.paths import TRAIN_TEST_SPLITS
from halo.data.vlm_detection import reject_image_columns
from halo.entrypoints.data_setup import load_script_datasets
from halo.entrypoints.model_setup import (
    apply_prompt_completion_window,
    default_padded_attn_implementation,
    load_model_and_tokenizer,
    log_model_info,
    reject_fa4_varlen_request,
)
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.dtype import resolve_training_dtype
from halo.model_loading.parallel.frozen_models import load_frozen_auxiliary_model
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.models.attention.gpt_oss_sinks import (
    NEUTRALIZED_TEACHER_SINKS_COST,
    SINK_CARRYING_ATTN_HINT,
    SinksPolicy,
    uses_gpt_oss_sinks,
)
from halo.runtime.collectives import barrier
from halo.runtime.filesystem import hub_metadata_main_first
from halo.runtime.ranks import is_global_main_process
from halo.trainers.distillation.divergences import resolve_shared_vocab_width
from halo.trainers.distillation.multi_teacher_opd import DistributedMultiTeacherOPDTrainer

logger = logging.getLogger(__name__)


def _load_teacher_metadata(
    name: str, model_path: str, revision: str | None, *, trust_remote_code: bool
) -> tuple[PreTrainedTokenizerBase, PretrainedConfig]:
    """Fetch one teacher's tokenizer and config at its configured revision."""

    def fetch(local_files_only: bool):
        kwargs = {
            "revision": revision or None,
            "trust_remote_code": trust_remote_code,
            "local_files_only": local_files_only,
        }
        return (
            AutoTokenizer.from_pretrained(model_path, **kwargs),
            AutoConfig.from_pretrained(model_path, **kwargs),
        )

    return hub_metadata_main_first(f"teacher_metadata_{name}", fetch)


def _reject_neutralized_teacher_sinks(name: str, teacher_config: PretrainedConfig, *, reset_sinks: bool) -> None:
    if reset_sinks and uses_gpt_oss_sinks(teacher_config):
        raise ValueError(
            f"reset_sinks: true would neutralize the attention sinks of GptOss teacher {name!r}, and "
            f"{NEUTRALIZED_TEACHER_SINKS_COST}. Set reset_sinks: false on a sink-carrying attention "
            f"implementation ({SINK_CARRYING_ATTN_HINT})."
        )


def _load_frozen_teacher(
    *,
    name: str,
    model_path: str,
    revision: str | None,
    model_config: ModelArguments,
    training_config: MultiTeacherOPDConfig,
    requested_attn: str | None,
    reset_sinks: bool,
) -> PreTrainedModel:
    return load_frozen_auxiliary_model(
        model_path,
        dtype=resolve_training_dtype(training_config),
        revision=revision or None,
        trust_remote_code=model_config.trust_remote_code,
        attn_implementation=requested_attn,
        reset_sinks=reset_sinks,
        is_vlm=False,
        device_map=None,
        download_tag=f"teacher_model_{name}",
    )


def build_mt_opd_row_fn(args: MultiTeacherOPDScriptArguments, tokenizer, teacher_to_index: dict[str, int]):
    """Render each prompt into ``prompt_ids`` and map its ``teacher_field`` into ``teacher_index``."""

    def process_row(row):
        teacher_name = row[args.teacher_field]
        if teacher_name not in teacher_to_index:
            raise ValueError(
                f"Row has {args.teacher_field}={teacher_name!r}, which is not in configured teachers "
                f"{sorted(teacher_to_index)}."
            )
        prompt_data = as_conversation(row[args.prompt_field])
        if not isinstance(prompt_data, list):
            raise ValueError(f"Invalid prompt format in {args.prompt_field!r}: {type(prompt_data)}")
        messages = fold_system_into_conversation(
            list(prompt_data), args.system_prompt, model_supports_system_role=True
        )
        template_kwargs = chat_template_kwargs(row, interleaved_thinking=False, **template_column_kwargs(args))
        rendered = render_generation_prompt(
            tokenizer, messages, max_prompt_length=args.max_prompt_length, **template_kwargs
        )
        if rendered is None:
            return {"prompt_ids": [], "teacher_index": -1}
        prompt_ids = tokenizer.encode(rendered, add_special_tokens=False)
        if not prompt_ids:
            return {"prompt_ids": [], "teacher_index": -1}
        return {"prompt_ids": prompt_ids, "teacher_index": teacher_to_index[teacher_name]}

    return process_row


def process_dataset(
    args: MultiTeacherOPDScriptArguments,
    training_config: MultiTeacherOPDConfig,
    tokenizer: PreTrainedTokenizerBase,
    ds: DatasetDict,
    teacher_names: tuple[str, ...],
) -> DatasetDict:
    """COLLECTIVE: tokenize prompts and attach integer ``teacher_index`` for every split present in ``ds``."""
    teacher_to_index = {name: index for index, name in enumerate(teacher_names)}
    row_fn = build_mt_opd_row_fn(args, tokenizer, teacher_to_index)
    keep_columns = {"prompt_ids", "teacher_index"}
    num_proc = resolve_map_num_proc(training_config.dataset_num_proc)
    processed = {}
    for split_name in TRAIN_TEST_SPLITS:
        if split_name not in ds:
            continue
        split = ds[split_name]
        processed[split_name] = coordinated_map_and_filter(
            DatasetDict({split_name: split}),
            row_fn,
            filter_field="prompt_ids",
            num_proc=num_proc,
            remove_columns=[col for col in split.column_names if col not in keep_columns],
            desc="Processing dataset for Multi-Teacher OPD",
            cache_key_extras={
                "system_prompt": args.system_prompt,
                **template_column_kwargs(args),
                "prompt_field": args.prompt_field,
                "teacher_field": args.teacher_field,
                "max_prompt_length": args.max_prompt_length,
                "teacher_names": teacher_names,
            },
        )[split_name]
    return DatasetDict(processed)


def main():
    args, training_config, model_config, dist_args = parse_script_args(
        MultiTeacherOPDScriptArguments, MultiTeacherOPDConfig, ModelArguments, ParallelismArguments
    )

    context = init_training_script(
        args,
        training_config,
        model_config,
        dist_args,
        script_prefix="mt-opd",
        trainer_cls=DistributedMultiTeacherOPDTrainer,
    )
    parallelism_config = context.parallelism_config

    ds, dataset_presharded = load_script_datasets(
        args,
        parallelism_config,
        conversation_field=args.prompt_field,
        conversation_knob="prompt_field",
    )
    with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
        reject_image_columns(ds, "Multi-Teacher OPD")
        reject_missing_render_column(ds, str(args.dataset), "teacher_field", args.teacher_field)

    teacher_names = tuple(sorted(args.teachers))
    teacher_tokenizers: dict[str, PreTrainedTokenizerBase] = {}
    teacher_configs: dict[str, PretrainedConfig] = {}
    for name in teacher_names:
        tok, cfg = _load_teacher_metadata(
            name,
            args.teachers[name],
            args.teacher_revisions.get(name),
            trust_remote_code=model_config.trust_remote_code,
        )
        _reject_neutralized_teacher_sinks(name, cfg, reset_sinks=args.reset_sinks)
        teacher_tokenizers[name] = tok
        teacher_configs[name] = cfg

    attn_default = default_padded_attn_implementation(
        model_config,
        sinks_reset=args.reset_sinks,
        companion_configs=tuple(teacher_configs.values()),
    )
    reject_fa4_varlen_request(
        model_config,
        attn_default,
        varlen_rows=rows_reach_varlen_kernel(
            packing=False,
            padding_free=False,
            per_device_train_batch_size=training_config.per_device_train_batch_size * training_config.num_generations,
            per_device_eval_batch_size=evaluation_batch_size(training_config) * training_config.num_generations,
        ),
        dtype=resolve_training_dtype(training_config),
        sinks_policy=SinksPolicy.from_flags(reset_sinks=args.reset_sinks, train_sinks=args.train_sinks),
    )

    student_model, tokenizer = load_model_and_tokenizer(
        context, training_config, model_config, args, attn_default=attn_default
    )
    tokenizer, window = apply_prompt_completion_window(
        args,
        student_model,
        tokenizer,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=training_config.max_completion_length,
        completion_budget_required=True,
    )
    tokenizer.padding_side = "left"

    peft_config = configure_adapter_training(args, student_model, model_config, "CAUSAL_LM")

    # Verify every teacher's tokenizer and vocab width before loading any teacher weights.
    for name in teacher_names:
        resolve_shared_vocab_width(student_model.config, teacher_configs[name], tokenizer, teacher_tokenizers[name])

    teacher_models: dict[str, PreTrainedModel] = {}
    for name in teacher_names:
        teacher_models[name] = _load_frozen_teacher(
            name=name,
            model_path=args.teachers[name],
            revision=args.teacher_revisions.get(name),
            model_config=model_config,
            training_config=training_config,
            requested_attn=attn_default,
            reset_sinks=args.reset_sinks,
        )

    log_model_info(student_model, tokenizer)
    if is_global_main_process():
        for name in teacher_names:
            params_b = sum(p.numel() for p in teacher_models[name].parameters()) / 1e9
            logger.info(
                "Teacher %r: %s (%.2fB params, weight=%.2f)",
                name,
                args.teachers[name],
                params_b,
                args.teacher_weights.get(name, 1.0),
            )

    processed_ds = process_dataset(args, training_config, tokenizer, ds, teacher_names)
    train_dataset = processed_ds["train"]
    eval_dataset = processed_ds.get("test", None)
    if is_global_main_process():
        logger.info(
            "MT-OPD dataset ready: train=%d%s",
            len(train_dataset),
            f", eval={len(eval_dataset)}" if eval_dataset is not None else "",
        )

    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    data_collator = MultiTeacherPromptCollator(pad_token_id=pad_token_id)

    callbacks = configure_balancing_and_build_callbacks(
        args,
        training_config,
        student_model,
        context,
        max_seq_len=window,
    )

    barrier()

    trainer = DistributedMultiTeacherOPDTrainer(
        student_model=student_model,
        teacher_models=teacher_models,
        teacher_tokenizers=teacher_tokenizers,
        teacher_weights=args.teacher_weights,
        args=training_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        peft_config=peft_config,
        callbacks=callbacks,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
    )

    run_trainer(
        trainer,
        context,
        method_name="Multi-Teacher OPD",
        extra_start_log=[
            f"teachers: {list(teacher_names)}",
            f"opd_loss: {training_config.opd_loss}",
        ],
    )


if __name__ == "__main__":
    with_distributed_teardown(main)()
