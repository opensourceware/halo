import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from safetensors.torch import save_file

from examples.grpo.environmental.openresearcher.job import verify_run


@pytest.mark.parametrize(
    "grad, captures, weight, loss, error",
    [
        (0.2, 0.25, 1.0, 0.0, None),
        (0.0, 0.25, 1.0, 0.0, "inconclusive"),
        (0.2, 0.0, 1.0, 0.0, "inconclusive"),
        (0.2, 0.25, 0.0, 0.0, "no updated"),
        (0.2, 0.25, 1.0, float("nan"), "Nonfinite metric"),
    ],
)
def test_smoke_validates_real_artifact_formats(tmp_path, grad, captures, weight, loss, error):
    checkpoint = tmp_path / "training/checkpoint-2"
    checkpoint.mkdir(parents=True)
    history = [{"grad_norm": grad, "episode/post_edit_captures": captures, "loss": loss}]
    (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 2, "log_history": history}))
    save_file({"base_model.q_proj.lora_B.weight": torch.tensor([[weight]])}, checkpoint / "adapter_model.safetensors")
    traces = tmp_path / "training/completions/completions_00002"
    traces.mkdir(parents=True)
    pq.write_table(pa.table({"advantage": [1.0, -1.0]}), traces / "rank0.parquet")
    if error:
        with pytest.raises(RuntimeError, match=error):
            verify_run(tmp_path, True)
    else:
        verify_run(tmp_path, True)
        assert json.loads((tmp_path / "metrics.json").read_text())["trace_count"] == 2
