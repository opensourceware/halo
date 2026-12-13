"""CPU tests for AWS EC2 Capacity Block provisioning and multi-container Halo launch builders."""

import json
from pathlib import Path

import pytest

from examples.grpo.environmental.log_rca import aws_job

pytestmark = pytest.mark.cpu


def _sample_cluster() -> aws_job.ClusterState:
    return aws_job.ClusterState(
        reservation_id=aws_job.DEFAULT_CAPACITY_RESERVATION_ID,
        region="us-east-2",
        ssh_user="ubuntu",
        ssh_key="/tmp/test.pem",
        remote_repo_dir="/home/ubuntu/halo-private",
        scratch_dir="/opt/dlami/nvme",
        nodes=[
            aws_job.ClusterNode(
                name="node-0",
                instance_id="i-00000000000000001",
                private_ip="10.0.1.10",
                public_ip="54.1.2.10",
                instance_type="p5.48xlarge",
                availability_zone="us-east-2a",
            ),
            aws_job.ClusterNode(
                name="node-1",
                instance_id="i-00000000000000002",
                private_ip="10.0.1.20",
                public_ip="54.1.2.20",
                instance_type="p5.48xlarge",
                availability_zone="us-east-2a",
            ),
        ],
    )


def test_build_provision_command_targets_capacity_block_with_p5_efa_cards() -> None:
    efa_cards = aws_job.resolve_efa_card_count("p5.48xlarge", None)
    assert efa_cards == 32
    cmd = aws_job.build_provision_command(
        reservation_id=aws_job.DEFAULT_CAPACITY_RESERVATION_ID,
        region="us-east-2",
        instance_type="p5.48xlarge",
        availability_zone="us-east-2a",
        count=2,
        ami_id="ami-12345678",
        key_name="my-key",
        subnet_id="subnet-abc",
        security_group_id="sg-xyz",
        efa_network_cards=efa_cards,
        associate_public_ip=True,
        iam_instance_profile="halo-s3-role",
    )
    assert json.loads(cmd[cmd.index("--instance-market-options") + 1]) == {"MarketType": "capacity-block"}
    assert json.loads(cmd[cmd.index("--capacity-reservation-specification") + 1]) == {
        "CapacityReservationTarget": {"CapacityReservationId": "cr-0cde642c3152a035a"}
    }
    assert json.loads(cmd[cmd.index("--placement") + 1]) == {"AvailabilityZone": "us-east-2a"}
    interfaces = json.loads(cmd[cmd.index("--network-interfaces") + 1])
    assert len(interfaces) == 32
    assert interfaces[0]["NetworkCardIndex"] == 0
    assert interfaces[0]["DeviceIndex"] == 0
    assert interfaces[0]["InterfaceType"] == "efa"
    assert interfaces[0]["AssociatePublicIpAddress"] is True
    for idx in range(1, 32):
        assert interfaces[idx]["NetworkCardIndex"] == idx
        assert interfaces[idx]["DeviceIndex"] == 0
        assert interfaces[idx]["InterfaceType"] == "efa-only"
        assert "AssociatePublicIpAddress" not in interfaces[idx]


def test_resolve_images_blocks_inkling_on_hopper_h100_by_default() -> None:
    train_img, vllm_img = aws_job.resolve_images("ministral", "hopper")
    assert train_img == "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
    assert vllm_img == "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"

    with pytest.raises(ValueError, match="Blackwell"):
        aws_job.resolve_images("inkling", "hopper")

    bw_train, bw_vllm = aws_job.resolve_images("inkling", "blackwell")
    assert bw_train == "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
    assert bw_vllm == "public.ecr.aws/whitecircle/halo:vllm-0.1.dev25249-1.3.0"


def test_build_launch_plan_two_node_disaggregated_efa_16_h100() -> None:
    cluster = _sample_cluster()
    plan = aws_job.build_launch_plan(
        cluster=cluster,
        topology="two-node",
        family="ministral",
        mode="train",
        context_mode="clm",
        run_id="run-efa-test",
        scratch_dir="/opt/dlami/nvme",
        eval_steps=20,
        s3_uri="s3://my-bucket/halo-runs",
    )
    assert plan["ntrain"] == 8
    assert plan["nserve"] == 8
    assert plan["total_episodes"] == 64
    assert plan["use_efa"] is True
    assert plan["trainer_node"]["private_ip"] == "10.0.1.10"
    assert plan["server_node"]["private_ip"] == "10.0.1.20"
    assert plan["rollout_group_host"] == "10.0.1.10"
    assert plan["serve_gpu_slices"] == [[0, 1], [2, 3], [4, 5], [6, 7]]
    assert plan["server_urls"] == [
        "http://10.0.1.20:8000",
        "http://10.0.1.20:8001",
        "http://10.0.1.20:8002",
        "http://10.0.1.20:8003",
    ]
    assert plan["efa_check_cmd"] is not None
    assert "--attn-implementation flash_attention_3" in plan["prepare_cmd"][-1]
    assert "weight_sync_transport.py" in plan["efa_check_cmd"][-1]
    assert "--expect efa" in plan["efa_check_cmd"][-1]

    # Trainer Docker command must pass EFA device/env and S3 sync trap.
    train_cmd = plan["train_cmd"]
    assert "--device" in train_cmd
    assert "/dev/infiniband:/dev/infiniband" in train_cmd
    assert "NCCL_NET=Libfabric" in train_cmd
    assert "NCCL_NET_PLUGIN=ofi" in train_cmd
    assert "NCCL_IB_DISABLE=0" in train_cmd
    assert "NCCL_SOCKET_IFNAME=^lo,docker,veth,tailscale" in train_cmd
    assert "CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7" in train_cmd
    assert "--cap-add=SYS_PTRACE" in train_cmd
    assert "aws s3 sync" in train_cmd[-1]
    assert "trap cleanup EXIT" in train_cmd[-1]

    # vLLM Docker command must keep --gpus all + CUDA_VISIBLE_DEVICES (never --gpus device=...).
    spec0 = plan["vllm_specs"][0]
    vllm_cmd = aws_job.build_vllm_docker_command(
        container_name=spec0["container_name"],
        vllm_image=spec0["vllm_image"],
        family="ministral",
        model_path="/opt/dlami/nvme/hf/model",
        served_model_name="/opt/dlami/nvme/hf/model",
        gpu_slice=spec0["gpu_slice"],
        bind_host=spec0["bind_host"],
        port=spec0["port"],
        scratch_dir="/opt/dlami/nvme",
        use_efa=spec0["use_efa"],
    )
    assert vllm_cmd[vllm_cmd.index("--gpus") + 1] == "all"
    assert "CUDA_VISIBLE_DEVICES=0,1" in vllm_cmd
    assert "/dev/infiniband:/dev/infiniband" in vllm_cmd
    assert "NCCL_NET=Libfabric" in vllm_cmd
    assert "VLLM_USE_V2_MODEL_RUNNER=1" in vllm_cmd
    assert vllm_cmd[vllm_cmd.index("--max-model-len") + 1] == "16384"
    assert vllm_cmd[vllm_cmd.index("--tensor-parallel-size") + 1] == "2"
    assert vllm_cmd[vllm_cmd.index("--tool-call-parser") + 1] == "mistral"


def test_build_launch_plan_single_node_parallel_arms_uses_local_nvlink() -> None:
    cluster = _sample_cluster()
    plan = aws_job.build_launch_plan(
        cluster=cluster,
        topology="single-node",
        node_index=1,
        family="ministral",
        mode="train",
        context_mode="rewrite_context",
        run_id="run-arm-bash",
        scratch_dir="/opt/dlami/nvme",
    )
    assert plan["trainer_node"]["name"] == "node-1"
    assert plan["server_node"]["name"] == "node-1"
    assert plan["ntrain"] == 4
    assert plan["nserve"] == 4
    assert plan["total_episodes"] == 32
    assert plan["train_gpu_ids"] == [0, 1, 2, 3]
    assert plan["serve_gpu_slices"] == [[4, 5], [6, 7]]
    assert plan["server_urls"] == ["http://127.0.0.1:8000", "http://127.0.0.1:8001"]
    assert plan["use_efa"] is False
    assert plan["rollout_group_host"] is None
    assert plan["efa_check_cmd"] is None
    assert "/dev/infiniband:/dev/infiniband" not in plan["train_cmd"]
    assert "NCCL_NET=Socket" in plan["train_cmd"]
    assert "NCCL_IB_DISABLE=1" in plan["train_cmd"]


def test_cli_dry_run_commands_emit_valid_plans_without_network(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cluster_file = tmp_path / "cluster.json"
    cluster_file.write_text(json.dumps(_sample_cluster().to_dict()), encoding="utf-8")

    aws_job.main(
        [
            "provision",
            "--subnet-id",
            "subnet-abc",
            "--security-group-id",
            "sg-xyz",
            "--key-name",
            "k",
            "--dry-run",
        ]
    )
    prov_out = capsys.readouterr().out
    assert "cr-0cde642c3152a035a" in prov_out
    assert "capacity-block" in prov_out

    aws_job.main(
        [
            "launch",
            "--cluster-file",
            str(cluster_file),
            "--topology",
            "two-node",
            "--context-mode",
            "clm",
            "--dry-run",
        ]
    )
    launch_payload = json.loads(capsys.readouterr().out)
    assert len(launch_payload["vllm_docker_commands_preview"]) == 4
    assert launch_payload["ntrain"] == 8

    aws_job.main(
        [
            "eval",
            "--cluster-file",
            str(cluster_file),
            "--checkpoint",
            "/opt/dlami/nvme/runs/r1/training/checkpoint-20",
            "--dry-run",
        ]
    )
    eval_payload = json.loads(capsys.readouterr().out)
    assert "--prepare-only" in eval_payload["prepare_cmd"]
    assert "--base-url http://127.0.0.1:8000/v1" in eval_payload["eval_cmd"]

    aws_job.main(["stop", "--cluster-file", str(cluster_file), "--run-id", "run-123", "--dry-run"])
    stop_out = capsys.readouterr().out
    assert "--filter name=halo-log-rca --filter name=run-123" in stop_out


def test_run_ssh_sends_the_remote_command_as_one_shell_word(monkeypatch):
    """ssh joins its arguments with spaces, so an unquoted ``bash -lc mkdir -p dir`` runs ``mkdir`` alone."""
    sent = {}
    monkeypatch.setattr(aws_job, "_run_local", lambda cmd, capture=False: sent.setdefault("cmd", cmd))
    node = _sample_cluster().nodes[0]
    aws_job._run_ssh(node, "mkdir -p '/home/ubuntu/my repo'", ssh_user="ubuntu", ssh_key=None)
    remote_words = sent["cmd"][sent["cmd"].index("bash") :]
    assert " ".join(remote_words) == "bash -lc 'mkdir -p '\"'\"'/home/ubuntu/my repo'\"'\"''"


def test_build_launch_plan_forwards_explicit_max_turns() -> None:
    cluster = _sample_cluster()
    default_plan = aws_job.build_launch_plan(
        cluster=cluster,
        topology="two-node",
        family="ministral",
        mode="train",
        context_mode="clm",
        run_id="run-default-turns",
        scratch_dir="/opt/dlami/nvme",
    )
    assert "--max-turns" not in default_plan["prepare_cmd"][-1]

    custom_plan = aws_job.build_launch_plan(
        cluster=cluster,
        topology="two-node",
        family="ministral",
        mode="train",
        context_mode="clm",
        run_id="run-custom-turns",
        scratch_dir="/opt/dlami/nvme",
        max_turns=35,
        num_generations=4,
    )
    assert "--max-turns 35" in custom_plan["prepare_cmd"][-1]
    assert "--num-generations 4" in custom_plan["prepare_cmd"][-1]
    assert custom_plan["total_episodes"] == 32


def test_build_launch_plan_forwards_full_finetune_only_when_asked() -> None:
    common = {
        "cluster": _sample_cluster(),
        "topology": "two-node",
        "family": "ministral",
        "mode": "train",
        "context_mode": "clm",
        "scratch_dir": "/opt/dlami/nvme",
    }
    assert "--full-finetune" not in aws_job.build_launch_plan(run_id="run-lora", **common)["prepare_cmd"][-1]
    assert "--full-finetune" in aws_job.build_launch_plan(run_id="run-full", lora=False, **common)["prepare_cmd"][-1]


def test_build_launch_plan_resumes_the_trainer_only_when_asked() -> None:
    common = {
        "cluster": _sample_cluster(),
        "topology": "single-node",
        "family": "ministral",
        "mode": "train",
        "context_mode": "clm",
        "scratch_dir": "/opt/dlami/nvme",
    }
    checkpoint = "/opt/dlami/nvme/resume/checkpoint-3"
    resumed = aws_job.build_launch_plan(run_id="run-resumed", resume_from_checkpoint=checkpoint, **common)
    fresh = aws_job.build_launch_plan(run_id="run-fresh", **common)
    assert f"recipe.yaml --resume_from_checkpoint={checkpoint} 2>&1" in resumed["train_cmd"][-1]
    assert "--resume_from_checkpoint" not in fresh["train_cmd"][-1]
