"""Left-padding prompt collator for multi-teacher on-policy distillation."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class MultiTeacherPromptCollator:
    """Left-pads variable-length ``prompt_ids`` for causal-LM generation and packs each row's ``teacher_index``."""

    pad_token_id: int

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        if not features:
            raise ValueError("MultiTeacherPromptCollator received an empty batch.")
        prompts = [list(row["prompt_ids"]) for row in features]
        if any(len(prompt) == 0 for prompt in prompts):
            raise ValueError("MultiTeacherPromptCollator received an empty prompt_ids row.")
        max_len = max(len(prompt) for prompt in prompts)
        prompt_ids = torch.full((len(prompts), max_len), self.pad_token_id, dtype=torch.long)
        prompt_mask = torch.zeros((len(prompts), max_len), dtype=torch.long)
        for index, prompt in enumerate(prompts):
            offset = max_len - len(prompt)
            prompt_ids[index, offset:] = torch.tensor(prompt, dtype=torch.long)
            prompt_mask[index, offset:] = 1
        teacher_ids = torch.tensor([int(row["teacher_index"]) for row in features], dtype=torch.long)
        return {"prompt_ids": prompt_ids, "prompt_mask": prompt_mask, "teacher_ids": teacher_ids}
