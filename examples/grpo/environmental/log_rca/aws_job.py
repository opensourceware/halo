"""AWS EC2 Capacity Block setup and Docker job launcher for Track 1 (Logs + Code) editable-context GRPO.

Runs on the host (stdlib only — no local torch/yaml required) via ``aws`` CLI + ``ssh`` + ``rsync``.
Supports inspecting/provisioning/discovering nodes in a Capacity Block (default ``cr-0cde642c3152a035a``),
bootstrapping NVIDIA/NVLink/EFA and ECR Public Halo images, launching either a 2-node (16x H100) disaggregated
EFA RL job or independent 1-node (8x H100) parallel-arm jobs, running standalone held-out OOD evaluation,
and syncing checkpoints/TensorBoard logs to S3.
"""

import argparse
import json
import logging
import shlex
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

logger = logging.getLogger(__name__)

DEFAULT_CAPACITY_RESERVATION_ID = "cr-0cde642c3152a035a"
DEFAULT_CLUSTER_FILE = Path("aws_capacity_block_cluster.json")
DEFAULT_SSH_USER = "ubuntu"
DEFAULT_REMOTE_REPO_DIR = "/home/ubuntu/halo-private"
DEFAULT_DLAMI_SSM_PARAM = "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id"
DEFAULT_ROOT_VOLUME_GB = 200
DEFAULT_GROUP_PORT = 51216
DEFAULT_VLLM_PORT_BASE = 8000
DEFAULT_S3_SYNC_INTERVAL_S = 600
HALO_REGISTRY = "public.ecr.aws/whitecircle/halo"
HALO_IMAGE_VERSION = "1.3.0"
CONTAINER_PREFIX = "halo-log-rca"

MODELS = {
    "ministral": "mistralai/Ministral-3-14B-Instruct-2512-BF16",
    "inkling": "thinkingmachines/Inkling-2-Small",
}
CONTEXT_MODES = ("rewrite_context", "clm")
DOMAINS = ("log_rca", "games")
# TextArena and the imports it needs that the Halo image lacks; the image has openai, rich, python-dotenv, requests.
GAMES_PIP_PACKAGES = ("textarena==0.7.4", "nltk==3.10.4", "chess==2.0.0", "websockets==17.4")
GAMES_MAX_MODEL_LEN = 8192
GAMES_SERVED_NAME = "policy"
GPUS_PER_NODE_BY_INSTANCE = {
    "p5.48xlarge": 8,
    "p5e.48xlarge": 8,
    "p5en.48xlarge": 8,
    "p6-b200.48xlarge": 8,
    "p6-b300.48xlarge": 8,
}
EFA_CARDS_BY_INSTANCE = {
    "p5.48xlarge": 32,
    "p5e.48xlarge": 32,
    "p5en.48xlarge": 32,
    "p6-b200.48xlarge": 8,
    "p6-b300.48xlarge": 16,
}

# Same findmnt selection recipe as Makefile / agent-docs/infrastructure/docker.md.
SCRATCH_RESOLVE_SHELL = (
    "findmnt -rbno TARGET,AVAIL,FSTYPE | "
    "awk '$1!=\"/\" && $3!~/tmpfs|overlay|squashfs|nfs|fuse|autofs/ && $2+0>20e9{print $2,$1}' | "
    "sort -rn | head -1 | awk '{print $2}'"
)

EFA_NCCL_ENV = {
    "NCCL_NET": "Libfabric",
    "NCCL_NET_PLUGIN": "ofi",
    "NCCL_IB_DISABLE": "0",
    "NCCL_SOCKET_IFNAME": "^lo,docker,veth,tailscale",
    "NCCL_DEBUG": "WARN",
}
LOCAL_NCCL_ENV = {
    "NCCL_IB_DISABLE": "1",
    "NCCL_NET": "Socket",
    "NCCL_SOCKET_IFNAME": "^docker,veth",
    "NCCL_DEBUG": "WARN",
}


@dataclass(frozen=True)
class ClusterNode:
    """One EC2 node belonging to the Capacity Block cluster."""

    name: str
    instance_id: str
    private_ip: str
    public_ip: str
    instance_type: str
    availability_zone: str

    @property
    def ssh_host(self) -> str:
        return self.public_ip or self.private_ip


@dataclass(frozen=True)
class ClusterState:
    """Persisted cluster inventory written by ``provision``/``discover`` and consumed by job commands."""

    reservation_id: str
    region: str
    ssh_user: str
    ssh_key: str | None
    remote_repo_dir: str
    scratch_dir: str | None
    nodes: list[ClusterNode]

    def to_dict(self) -> dict[str, Any]:
        return {
            "reservation_id": self.reservation_id,
            "region": self.region,
            "ssh_user": self.ssh_user,
            "ssh_key": self.ssh_key,
            "remote_repo_dir": self.remote_repo_dir,
            "scratch_dir": self.scratch_dir,
            "nodes": [asdict(node) for node in self.nodes],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ClusterState":
        ssh_user = str(payload.get("ssh_user") or DEFAULT_SSH_USER)
        default_repo = f"/home/{ssh_user}/halo-private"
        return cls(
            reservation_id=str(payload["reservation_id"]),
            region=str(payload.get("region") or ""),
            ssh_user=ssh_user,
            ssh_key=payload.get("ssh_key"),
            remote_repo_dir=str(payload.get("remote_repo_dir") or default_repo),
            scratch_dir=payload.get("scratch_dir"),
            nodes=[ClusterNode(**node) for node in payload["nodes"]],
        )


def resolve_remote_repo_dir(remote_repo_dir: str | None, ssh_user: str) -> str:
    """Return an absolute remote repository path (Docker bind mounts reject unexpanded ``~``)."""
    path = remote_repo_dir or f"/home/{ssh_user}/halo-private"
    if path.startswith("~/"):
        return f"/home/{ssh_user}/{path[2:]}"
    if not path.startswith("/"):
        raise ValueError(f"remote_repo_dir must be an absolute path on the remote host, got {path!r}")
    return path


def resolve_images(
    family: str,
    gpu_arch: str = "hopper",
    *,
    allow_unsupported_arch: bool = False,
) -> tuple[str, str]:
    """Return ``(trainer_image, vllm_image)`` for the model family and GPU architecture.

    Refuses Inkling-2-Small on Hopper H100 by default because 80 GiB cards cannot hold its frozen NVFP4/MXFP8
    experts + 32k context activations and vLLM's Inkling NVFP4 kernels target Blackwell SM100+.
    """
    if family not in MODELS:
        raise ValueError(f"Unsupported model family {family!r}; expected one of {sorted(MODELS)}")
    if gpu_arch not in ("hopper", "blackwell"):
        raise ValueError(f"Unsupported gpu_arch {gpu_arch!r}; expected 'hopper' or 'blackwell'")
    if family == "inkling" and gpu_arch == "hopper" and not allow_unsupported_arch:
        raise ValueError(
            "Inkling-2-Small (32k context, frozen NVFP4/MXFP8 experts) requires Blackwell B200/B300 GPUs: "
            "at EP=8 on 80 GiB H100s weights + FSDP gather + dequant exceed ~78 GiB before activations, and "
            "halo:vllm-0.1.dev25249 NVFP4 kernels target SM100+. Run Ministral-3-14B (16k) on Hopper H100s, "
            "or pass --gpu-arch blackwell on a B200/B300 reservation (or --allow-unsupported-arch to override)."
        )
    trainer_image = f"{HALO_REGISTRY}:{gpu_arch}-{HALO_IMAGE_VERSION}"
    vllm_tag = "vllm-0.1.dev25249" if family == "inkling" else "vllm-0.32.0"
    vllm_image = f"{HALO_REGISTRY}:{vllm_tag}-{HALO_IMAGE_VERSION}"
    return trainer_image, vllm_image


def resolve_efa_card_count(instance_type: str, requested_cards: int | None) -> int:
    """Return how many EFA network cards to attach for ``instance_type``."""
    if requested_cards is not None:
        if requested_cards < 1:
            raise ValueError(f"efa_network_cards must be >= 1, got {requested_cards}")
        return requested_cards
    return EFA_CARDS_BY_INSTANCE.get(instance_type, 1)


def build_network_interfaces(
    *,
    subnet_id: str,
    security_group_id: str,
    efa_network_cards: int,
    associate_public_ip: bool = False,
) -> list[dict[str, Any]]:
    """Build AWS EC2 ``--network-interfaces`` spec using ``efa`` on card 0 and ``efa-only`` on cards 1..N-1.

    Using ``efa-only`` on secondary cards gives full multi-Tbps EFA bandwidth on p5.48xlarge while consuming only
    one VPC IPv4 address per node.
    """
    primary: dict[str, Any] = {
        "NetworkCardIndex": 0,
        "DeviceIndex": 0,
        "SubnetId": subnet_id,
        "Groups": [security_group_id],
        "InterfaceType": "efa",
        "DeleteOnTermination": True,
    }
    if associate_public_ip:
        primary["AssociatePublicIpAddress"] = True
    interfaces = [primary]
    for card_idx in range(1, efa_network_cards):
        interfaces.append(
            {
                "NetworkCardIndex": card_idx,
                "DeviceIndex": 0,
                "SubnetId": subnet_id,
                "Groups": [security_group_id],
                "InterfaceType": "efa-only",
                "DeleteOnTermination": True,
            }
        )
    return interfaces


def build_provision_command(
    *,
    reservation_id: str,
    region: str | None,
    instance_type: str,
    availability_zone: str,
    count: int,
    ami_id: str,
    key_name: str,
    subnet_id: str,
    security_group_id: str,
    efa_network_cards: int,
    root_volume_gb: int = DEFAULT_ROOT_VOLUME_GB,
    associate_public_ip: bool = False,
    iam_instance_profile: str | None = None,
    name_prefix: str = "halo-log-rca",
) -> list[str]:
    """Build the ``aws ec2 run-instances`` CLI argv targeting an EC2 Capacity Block for ML."""
    interfaces = build_network_interfaces(
        subnet_id=subnet_id,
        security_group_id=security_group_id,
        efa_network_cards=efa_network_cards,
        associate_public_ip=associate_public_ip,
    )
    block_devices = [
        {
            "DeviceName": "/dev/sda1",
            "Ebs": {
                "VolumeSize": root_volume_gb,
                "VolumeType": "gp3",
                "Iops": 6000,
                "Throughput": 500,
                "DeleteOnTermination": True,
            },
        }
    ]
    tags = [
        {
            "ResourceType": "instance",
            "Tags": [
                {"Key": "Name", "Value": f"{name_prefix}-{reservation_id}"},
                {"Key": "CapacityReservation", "Value": reservation_id},
                {"Key": "Project", "Value": "halo-log-rca"},
            ],
        }
    ]
    cmd = ["aws", "ec2", "run-instances"]
    if region:
        cmd.extend(["--region", region])
    cmd.extend(
        [
            "--image-id",
            ami_id,
            "--instance-type",
            instance_type,
            "--count",
            str(count),
            "--key-name",
            key_name,
            "--instance-market-options",
            json.dumps({"MarketType": "capacity-block"}),
            "--capacity-reservation-specification",
            json.dumps({"CapacityReservationTarget": {"CapacityReservationId": reservation_id}}),
            "--placement",
            json.dumps({"AvailabilityZone": availability_zone}),
            "--network-interfaces",
            json.dumps(interfaces),
            "--block-device-mappings",
            json.dumps(block_devices),
            "--tag-specifications",
            json.dumps(tags),
            "--output",
            "json",
        ]
    )
    if iam_instance_profile:
        cmd.extend(["--iam-instance-profile", json.dumps({"Name": iam_instance_profile})])
    return cmd


def slice_gpu_groups(gpu_ids: Sequence[int], tp_size: int) -> list[list[int]]:
    """Partition ``gpu_ids`` into disjoint tensor-parallel server slices of width ``tp_size``."""
    if tp_size < 1:
        raise ValueError(f"vllm_tp must be >= 1, got {tp_size}")
    if len(gpu_ids) < tp_size or len(gpu_ids) % tp_size != 0:
        raise ValueError(f"Serving GPU count ({len(gpu_ids)}) must be a positive multiple of vllm_tp ({tp_size})")
    return [list(gpu_ids[i : i + tp_size]) for i in range(0, len(gpu_ids), tp_size)]


def build_vllm_serve_args(
    *,
    family: str,
    model_path: str,
    served_model_name: str,
    host: str,
    port: int,
    tp_size: int,
    max_model_len: int | None = None,
) -> list[str]:
    """Build vLLM CLI arguments passed after ``public.ecr.aws/whitecircle/halo:vllm-*`` (ENTRYPOINT ``vllm serve``);
    ``max_model_len`` overrides the family's served window."""
    inkling = family == "inkling"
    max_model_len = str(max_model_len or (32768 if inkling else 16384))
    args = [
        model_path,
        "--served-model-name",
        served_model_name,
        "--host",
        host,
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(tp_size),
        "--return-tokens-as-token-ids",
        "--enable-prefix-caching",
        "--logprobs-mode",
        "processed_logprobs",
        "--moe-backend",
        "triton",
        "--enable-auto-tool-choice",
        "--max-model-len",
        max_model_len,
        "--max-num-batched-tokens",
        max_model_len,
        "--max-num-seqs",
        "64",
    ]
    if not inkling:
        args.extend(["--weight-transfer-config", '{"backend":"nccl"}'])
        args.extend(
            [
                "--gpu-memory-utilization",
                "0.90",
                "--config-format",
                "hf",
                "--load-format",
                "hf",
                "--tokenizer-mode",
                "hf",
                "--tool-call-parser",
                "mistral",
            ]
        )
    else:
        args.extend(
            [
                "--gpu-memory-utilization",
                "0.92",
                "--quantization",
                "inkling2",
                "--tool-call-parser",
                "inkling",
                "--reasoning-parser",
                "inkling",
                "--enable-lora",
                "--max-loras",
                "2",
                "--max-cpu-loras",
                "4",
                "--max-lora-rank",
                "16",
                "--lora-target-modules",
                "qkvr",
                "wo_ud",
            ]
        )
    return args


def build_games_vllm_command(model: str, revision: str | None, *, host: str, port: int) -> list[str]:
    """``vllm serve`` for scoring ``model`` on the games domain: one GPU, the games window, served as ``policy``."""
    args = build_vllm_serve_args(
        family="ministral",
        model_path=model,
        served_model_name=GAMES_SERVED_NAME,
        host=host,
        port=port,
        tp_size=1,
        max_model_len=GAMES_MAX_MODEL_LEN,
    )
    return ["vllm", "serve", *args, *(["--revision", revision] if revision else [])]


def vllm_server_env(family: str) -> dict[str, str]:
    """The vLLM settings every rollout server of ``family`` runs with."""
    env = {"VLLM_SERVER_DEV_MODE": "1", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0"}
    if family == "inkling":
        env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
    else:
        env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    return env


def build_vllm_docker_command(
    *,
    container_name: str,
    vllm_image: str,
    family: str,
    model_path: str,
    served_model_name: str,
    gpu_slice: Sequence[int],
    bind_host: str,
    port: int,
    scratch_dir: str,
    use_efa: bool,
    env_file: str | None = None,
    docker_runtime: str | None = None,
    detached: bool = True,
    max_model_len: int | None = None,
) -> list[str]:
    """Build ``docker run`` for one vLLM rollout container with Halo's required GPU visibility and NCCL/EFA flags.

    Always passes ``--gpus all`` and selects GPUs via ``CUDA_VISIBLE_DEVICES`` so cross-container P2P and
    ``single_group`` NCCL weight sync never fail with ``invalid device ordinal``.
    """
    cmd = ["docker", "run"]
    if detached:
        cmd.append("-d")
    cmd.extend(["--rm", "--name", container_name])
    if docker_runtime:
        cmd.extend(["--runtime", docker_runtime])
    cmd.extend(
        [
            "--gpus",
            "all",
            "--network",
            "host",
            "--ipc=host",
            "--ulimit",
            "memlock=-1",
            "--ulimit",
            "stack=67108864",
            "--shm-size=128g",
        ]
    )
    if use_efa:
        cmd.extend(["--device", "/dev/infiniband:/dev/infiniband"])
    if env_file:
        cmd.extend(["--env-file", env_file])

    env = {
        "CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in gpu_slice),
        "HF_HOME": f"{scratch_dir}/hf",
        "HF_DATASETS_CACHE": f"{scratch_dir}/hf/datasets",
        "TMPDIR": f"{scratch_dir}/tmp",
        **vllm_server_env(family),
        **(EFA_NCCL_ENV if use_efa else {**LOCAL_NCCL_ENV, "NCCL_P2P_LEVEL": "NVL"}),
    }
    for key, value in env.items():
        cmd.extend(["-e", f"{key}={value}"])

    cmd.extend(["-v", f"{scratch_dir}:{scratch_dir}"])
    cmd.append(vllm_image)
    cmd.extend(
        build_vllm_serve_args(
            family=family,
            model_path=model_path,
            served_model_name=served_model_name,
            host=bind_host,
            port=port,
            tp_size=len(gpu_slice),
            max_model_len=max_model_len,
        )
    )
    return cmd


def build_trainer_docker_command(
    *,
    container_name: str,
    trainer_image: str,
    repo_dir: str,
    scratch_dir: str,
    inner_shell_cmd: str,
    gpu_ids: Sequence[int] | None,
    use_efa: bool,
    env_file: str | None = None,
    docker_runtime: str | None = None,
    aws_dir: str | None = None,
    detached: bool = True,
) -> list[str]:
    """Build ``docker run`` for Halo's trainer/prepare/eval container on an EC2 GPU host."""
    cmd = ["docker", "run"]
    if detached:
        cmd.append("-d")
    cmd.extend(["--rm", "--name", container_name])
    if docker_runtime:
        cmd.extend(["--runtime", docker_runtime])
    if gpu_ids is not None:
        cmd.extend(
            [
                "--gpus",
                "all",
                "--network",
                "host",
                "--ipc=host",
                "--ulimit",
                "memlock=-1",
                "--ulimit",
                "stack=67108864",
                "--shm-size=128g",
                "--cap-add=SYS_PTRACE",
            ]
        )
        if use_efa:
            cmd.extend(["--device", "/dev/infiniband:/dev/infiniband"])
    else:
        cmd.extend(["--network", "host"])
    if env_file:
        cmd.extend(["--env-file", env_file])

    env: dict[str, str] = {
        "PYTHONPATH": "/workspace",
        "PYTHONUNBUFFERED": "1",
        "HF_HOME": f"{scratch_dir}/hf",
        "HF_DATASETS_CACHE": f"{scratch_dir}/hf/datasets",
        "TMPDIR": f"{scratch_dir}/tmp",
        "HALO_DATA_ROOT": scratch_dir,
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "DIST_NCCL_TIMEOUT_MINUTES": "35",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    if gpu_ids is not None:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpu_ids)
        env.update(EFA_NCCL_ENV if use_efa else LOCAL_NCCL_ENV)
    for key, value in env.items():
        cmd.extend(["-e", f"{key}={value}"])

    cmd.extend(["-v", f"{repo_dir}:/workspace", "-v", f"{scratch_dir}:{scratch_dir}", "-w", "/workspace"])
    if aws_dir:
        cmd.extend(["-v", f"{aws_dir}:/root/.aws"])
    cmd.extend([trainer_image, "bash", "-lc", inner_shell_cmd])
    return cmd


def build_prepare_argv(
    *,
    family: str,
    mode: str,
    run_dir: str,
    context_mode: str,
    ntrain: int,
    total_episodes: int,
    data_dir: str,
    adapter_dir: str,
    dataset_cache_dir: str,
    rollout_server_urls: Sequence[str],
    rollout_group_port: int,
    rollout_group_host: str | None,
    max_steps: int | None = None,
    eval_steps: int | None = None,
    report_to: str | None = None,
    model_revision: str | None = None,
    steps_per_round: int = 1,
    offload_checkpoints: bool = True,
    zero3: bool = True,
    lora: bool = True,
    save_steps: int | None = None,
    attn_implementation: str | None = None,
    max_turns: int | None = None,
    num_generations: int | None = None,
    domain: str = "log_rca",
) -> list[str]:
    """Build ``python -u -m examples.grpo.environmental.log_rca.job --prepare-only ...`` argv."""
    argv = [
        "python",
        "-u",
        "-m",
        "examples.grpo.environmental.log_rca.job",
        "--prepare-only",
        family,
        mode,
        run_dir,
        "--context-mode",
        context_mode,
        "--ntrain",
        str(ntrain),
        "--total-episodes",
        str(total_episodes),
        "--data-dir",
        data_dir,
        "--adapter-dir",
        adapter_dir,
        "--dataset-cache-dir",
        dataset_cache_dir,
        "--rollout-group-port",
        str(rollout_group_port),
    ]
    if rollout_group_host:
        argv.extend(["--rollout-group-host", rollout_group_host])
    if domain != "log_rca":
        argv.extend(["--domain", domain])
    if max_steps is not None:
        argv.extend(["--max-steps", str(max_steps)])
    if max_turns is not None:
        argv.extend(["--max-turns", str(max_turns)])
    if num_generations is not None:
        argv.extend(["--num-generations", str(num_generations)])
    if eval_steps is not None and eval_steps > 0:
        argv.extend(["--eval-steps", str(eval_steps)])
    if report_to:
        argv.extend(["--report-to", report_to])
    if model_revision:
        argv.extend(["--model-revision", model_revision])
    if steps_per_round != 1:
        argv.extend(["--steps-per-round", str(steps_per_round)])
    if not offload_checkpoints:
        argv.append("--no-offload")
    if not zero3:
        argv.append("--zero2")
    if not lora:
        argv.append("--full-finetune")
    if save_steps is not None:
        argv.extend(["--save-steps", str(save_steps)])
    if attn_implementation:
        argv.extend(["--attn-implementation", attn_implementation])
    for url in rollout_server_urls:
        argv.extend(["--rollout-server-url", url])
    return argv


def pip_install_command(packages: Sequence[str]) -> str:
    # --no-deps: resolving the packages' own requirements would let pip upgrade what the image pins.
    return "pip install -q --no-deps " + " ".join(shlex.quote(package) for package in packages)


def build_training_inner_script(
    *,
    run_dir: str,
    ntrain: int,
    s3_uri: str | None = None,
    s3_sync_interval_s: int = DEFAULT_S3_SYNC_INTERVAL_S,
    pip_packages: Sequence[str] = (),
    resume_from_checkpoint: str | None = None,
) -> str:
    """Build the shell script executed inside the detached Halo trainer container.

    Captures 10s ``nvidia-smi`` telemetry, optionally syncs checkpoints/TensorBoard logs to S3 periodically and on exit
    (protecting runs from Capacity Block auto-termination), installs any ``pip_packages`` and runs ``torchrun``,
    resuming from ``resume_from_checkpoint`` when given.
    """
    q_run = shlex.quote(run_dir)
    lines = [
        "set -euo pipefail",
        f"mkdir -p {q_run}",
        (
            "nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total "
            f"--format=csv -l 10 > {q_run}/gpu_util.log 2>/dev/null &"
        ),
        "GPU_MON_PID=$!",
        "S3_SYNC_PID=",
    ]
    if s3_uri:
        target = s3_uri.rstrip("/") + "/" + Path(run_dir).name
        q_target = shlex.quote(target)
        lines.extend(
            [
                (
                    f"(while true; do sleep {int(s3_sync_interval_s)}; "
                    f"aws s3 sync {q_run} {q_target} --only-show-errors || true; done) &"
                ),
                "S3_SYNC_PID=$!",
                (
                    "cleanup() { kill $GPU_MON_PID 2>/dev/null || true; "
                    '[ -n "$S3_SYNC_PID" ] && kill $S3_SYNC_PID 2>/dev/null || true; '
                    f"aws s3 sync {q_run} {q_target} --only-show-errors || true; }}"
                ),
            ]
        )
    else:
        lines.append("cleanup() { kill $GPU_MON_PID 2>/dev/null || true; }")
    lines.append("trap cleanup EXIT")
    if pip_packages:
        lines.append(pip_install_command(pip_packages))
    lines.append(
        "torchrun --standalone "
        f"--nproc-per-node={ntrain} "
        "-m examples.grpo.environmental.log_rca.train "
        f"{q_run}/recipe.yaml "
        + (f"--resume_from_checkpoint={shlex.quote(resume_from_checkpoint)} " if resume_from_checkpoint else "")
        + f"2>&1 | tee {q_run}/train.log"
    )
    return "\n".join(lines)


def build_launch_plan(
    *,
    cluster: ClusterState,
    topology: str,
    family: str,
    mode: str,
    context_mode: str,
    run_id: str,
    scratch_dir: str,
    gpu_arch: str = "hopper",
    allow_unsupported_arch: bool = False,
    node_index: int = 0,
    train_gpus: int | None = None,
    serve_gpus: int | None = None,
    vllm_tp: int | None = None,
    total_episodes: int | None = None,
    num_generations: int | None = None,
    max_steps: int | None = None,
    max_turns: int | None = None,
    eval_steps: int | None = None,
    report_to: str | None = None,
    group_port: int = DEFAULT_GROUP_PORT,
    vllm_port_base: int = DEFAULT_VLLM_PORT_BASE,
    s3_uri: str | None = None,
    s3_sync_interval_s: int = DEFAULT_S3_SYNC_INTERVAL_S,
    env_file: str | None = None,
    aws_dir: str | None = None,
    docker_runtime: str | None = None,
    model_revision: str | None = None,
    skip_efa_check: bool = False,
    steps_per_round: int = 1,
    offload_checkpoints: bool = True,
    zero3: bool = True,
    lora: bool = True,
    save_steps: int | None = None,
    attn_implementation: str | None = None,
    domain: str = "log_rca",
    resume_from_checkpoint: str | None = None,
) -> dict[str, Any]:
    """Compute a complete, deterministic launch plan (nodes, GPU slices, URLs, and container commands)."""
    if topology not in ("two-node", "single-node"):
        raise ValueError(f"Unsupported topology {topology!r}; expected 'two-node' or 'single-node'")
    if context_mode not in CONTEXT_MODES:
        raise ValueError(f"Unsupported context_mode {context_mode!r}; expected one of {CONTEXT_MODES}")
    if domain not in DOMAINS:
        raise ValueError(f"Unsupported domain {domain!r}; expected one of {DOMAINS}")
    if domain == "games" and context_mode != "clm":
        raise ValueError(f"The games domain runs only the clm arm, got context_mode={context_mode!r}")
    pip_packages = GAMES_PIP_PACKAGES if domain == "games" else ()
    trainer_image, vllm_image = resolve_images(family, gpu_arch, allow_unsupported_arch=allow_unsupported_arch)
    repo_dir = resolve_remote_repo_dir(cluster.remote_repo_dir, cluster.ssh_user)

    smoke = mode == "smoke"
    resolved_num_generations = num_generations if num_generations is not None else (4 if smoke else 8)
    if resolved_num_generations < 2:
        raise ValueError(f"num_generations must be >= 2 for GRPO advantage grouping, got {resolved_num_generations}")
    if topology == "two-node":
        if len(cluster.nodes) < 2:
            raise ValueError(f"two-node topology requires at least 2 nodes in cluster, found {len(cluster.nodes)}")
        trainer_node = cluster.nodes[0]
        server_node = cluster.nodes[1]
        gpus_train_node = GPUS_PER_NODE_BY_INSTANCE.get(trainer_node.instance_type, 8)
        gpus_serve_node = GPUS_PER_NODE_BY_INSTANCE.get(server_node.instance_type, 8)
        resolved_ntrain = train_gpus if train_gpus is not None else gpus_train_node
        resolved_nserve = serve_gpus if serve_gpus is not None else gpus_serve_node
        resolved_tp = vllm_tp if vllm_tp is not None else 2
        train_gpu_ids = list(range(resolved_ntrain))
        serve_gpu_ids = list(range(resolved_nserve))
        use_efa = True
        server_bind_host = "0.0.0.0"
        server_url_host = server_node.private_ip
        rollout_group_host = trainer_node.private_ip
    else:
        if not 0 <= node_index < len(cluster.nodes):
            raise ValueError(f"node_index {node_index} out of range for {len(cluster.nodes)} cluster nodes")
        trainer_node = cluster.nodes[node_index]
        server_node = trainer_node
        gpus_on_node = GPUS_PER_NODE_BY_INSTANCE.get(trainer_node.instance_type, 8)
        resolved_ntrain = train_gpus if train_gpus is not None else gpus_on_node // 2
        resolved_nserve = serve_gpus if serve_gpus is not None else (gpus_on_node - resolved_ntrain)
        if resolved_ntrain + resolved_nserve > gpus_on_node:
            raise ValueError(
                f"train_gpus ({resolved_ntrain}) + serve_gpus ({resolved_nserve}) exceeds "
                f"{gpus_on_node} GPUs on {trainer_node.instance_type}"
            )
        resolved_tp = vllm_tp if vllm_tp is not None else (2 if resolved_nserve >= 2 else 1)
        train_gpu_ids = list(range(resolved_ntrain))
        serve_gpu_ids = list(range(resolved_ntrain, resolved_ntrain + resolved_nserve))
        use_efa = False
        server_bind_host = "127.0.0.1"
        server_url_host = "127.0.0.1"
        rollout_group_host = None

    gpu_slices = slice_gpu_groups(serve_gpu_ids, resolved_tp)
    resolved_total_episodes = (
        total_episodes
        if total_episodes is not None
        else (
            max(8, resolved_ntrain * resolved_num_generations)
            if smoke
            else max(32, resolved_ntrain * resolved_num_generations)
        )
    )
    server_urls = [f"http://{server_url_host}:{vllm_port_base + idx}" for idx in range(len(gpu_slices))]

    run_dir = f"{scratch_dir}/runs/{run_id}"
    data_dir = f"{scratch_dir}/work_data/{run_id}"
    adapter_dir = f"{scratch_dir}/adapters/{run_id}"
    dataset_cache_dir = f"{scratch_dir}/runs/_dataset_cache"

    resolved_attn = attn_implementation
    if resolved_attn is None and family == "ministral" and gpu_arch == "hopper":
        # Environmental GRPO defaults to mem-efficient SDPA on SM90; pin FA3 for 16k H100 training.
        resolved_attn = "flash_attention_3"
    prepare_argv = build_prepare_argv(
        family=family,
        mode=mode,
        run_dir=run_dir,
        context_mode=context_mode,
        ntrain=resolved_ntrain,
        total_episodes=resolved_total_episodes,
        data_dir=data_dir,
        adapter_dir=adapter_dir,
        dataset_cache_dir=dataset_cache_dir,
        rollout_server_urls=server_urls,
        rollout_group_port=group_port,
        rollout_group_host=rollout_group_host,
        max_steps=max_steps,
        max_turns=max_turns,
        num_generations=num_generations,
        eval_steps=eval_steps,
        report_to=report_to,
        model_revision=model_revision,
        steps_per_round=steps_per_round,
        offload_checkpoints=offload_checkpoints,
        zero3=zero3,
        lora=lora,
        save_steps=save_steps,
        attn_implementation=resolved_attn,
        domain=domain,
    )
    prepare_inner = " ".join(shlex.quote(arg) for arg in prepare_argv)
    if pip_packages:
        prepare_inner = f"{pip_install_command(pip_packages)} && {prepare_inner}"
    prepare_cmd = build_trainer_docker_command(
        container_name=f"{CONTAINER_PREFIX}-prep-{run_id}",
        trainer_image=trainer_image,
        repo_dir=repo_dir,
        scratch_dir=scratch_dir,
        inner_shell_cmd=prepare_inner,
        gpu_ids=None,
        use_efa=False,
        env_file=env_file,
        aws_dir=aws_dir,
        docker_runtime=docker_runtime,
        detached=False,
    )

    vllm_specs = []
    for idx, gpu_slice in enumerate(gpu_slices):
        port = vllm_port_base + idx
        vllm_specs.append(
            {
                "container_name": f"{CONTAINER_PREFIX}-vllm-{run_id}-{idx}",
                "gpu_slice": gpu_slice,
                "port": port,
                "url": server_urls[idx],
                "bind_host": server_bind_host,
                "vllm_image": vllm_image,
                "use_efa": use_efa,
                "max_model_len": GAMES_MAX_MODEL_LEN if domain == "games" else None,
            }
        )

    train_inner = build_training_inner_script(
        run_dir=run_dir,
        ntrain=resolved_ntrain,
        s3_uri=s3_uri,
        s3_sync_interval_s=s3_sync_interval_s,
        pip_packages=pip_packages,
        resume_from_checkpoint=resume_from_checkpoint,
    )
    train_cmd = build_trainer_docker_command(
        container_name=f"{CONTAINER_PREFIX}-train-{run_id}",
        trainer_image=trainer_image,
        repo_dir=repo_dir,
        scratch_dir=scratch_dir,
        inner_shell_cmd=train_inner,
        gpu_ids=train_gpu_ids,
        use_efa=use_efa,
        env_file=env_file,
        aws_dir=aws_dir,
        docker_runtime=docker_runtime,
        detached=True,
    )

    efa_check_cmd = None
    if use_efa and not skip_efa_check and family != "inkling":
        efa_inner = (
            "python scripts/profiling/weight_sync_transport.py "
            f"--server_url {shlex.quote(server_urls[0])} --backend vllm --expect efa"
        )
        efa_check_cmd = build_trainer_docker_command(
            container_name=f"{CONTAINER_PREFIX}-efacheck-{run_id}",
            trainer_image=trainer_image,
            repo_dir=repo_dir,
            scratch_dir=scratch_dir,
            inner_shell_cmd=efa_inner,
            gpu_ids=[train_gpu_ids[0]],
            use_efa=True,
            env_file=env_file,
            aws_dir=aws_dir,
            docker_runtime=docker_runtime,
            detached=False,
        )

    return {
        "run_id": run_id,
        "topology": topology,
        "family": family,
        "mode": mode,
        "context_mode": context_mode,
        "trainer_image": trainer_image,
        "vllm_image": vllm_image,
        "trainer_node": asdict(trainer_node),
        "server_node": asdict(server_node),
        "train_gpu_ids": train_gpu_ids,
        "serve_gpu_slices": gpu_slices,
        "ntrain": resolved_ntrain,
        "nserve": resolved_nserve,
        "total_episodes": resolved_total_episodes,
        "use_efa": use_efa,
        "scratch_dir": scratch_dir,
        "run_dir": run_dir,
        "server_urls": server_urls,
        "rollout_group_port": group_port,
        "rollout_group_host": rollout_group_host,
        "prepare_cmd": prepare_cmd,
        "vllm_specs": vllm_specs,
        "efa_check_cmd": efa_check_cmd,
        "train_cmd": train_cmd,
        "s3_uri": s3_uri,
    }


def _run_local(cmd: Sequence[str], *, capture: bool = False) -> subprocess.CompletedProcess[str]:
    logger.debug("Running local command: %s", " ".join(shlex.quote(c) for c in cmd))
    return subprocess.run(cmd, check=True, text=True, capture_output=capture)


def _ssh_base(node: ClusterNode, ssh_user: str, ssh_key: str | None) -> list[str]:
    cmd = [
        "ssh",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=30",
    ]
    if ssh_key:
        cmd.extend(["-i", ssh_key])
    cmd.append(f"{ssh_user}@{node.ssh_host}")
    return cmd


def _run_ssh(
    node: ClusterNode,
    remote_cmd: str,
    *,
    ssh_user: str,
    ssh_key: str | None,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    cmd = _ssh_base(node, ssh_user, ssh_key) + ["bash", "-lc", shlex.quote(remote_cmd)]
    logger.info("[%s] %s", node.name, remote_cmd.splitlines()[0][:120])
    return _run_local(cmd, capture=capture)


def _load_cluster(path: Path) -> ClusterState:
    if not path.is_file():
        raise FileNotFoundError(
            f"Cluster inventory not found at {path}. Run `provision` or `discover` first, or pass --cluster-file."
        )
    return ClusterState.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _describe_reservation(reservation_id: str, region: str | None) -> dict[str, Any]:
    cmd = [
        "aws",
        "ec2",
        "describe-capacity-reservations",
        "--capacity-reservation-ids",
        reservation_id,
        "--output",
        "json",
    ]
    if region:
        cmd.extend(["--region", region])
    payload = json.loads(_run_local(cmd, capture=True).stdout)
    reservations = payload.get("CapacityReservations") or []
    if not reservations:
        raise RuntimeError(f"Capacity reservation {reservation_id!r} not found")
    return reservations[0]


def _describe_reservation_instances(
    reservation_id: str,
    region: str | None,
    *,
    instance_ids: Sequence[str] | None = None,
) -> list[ClusterNode]:
    cmd = ["aws", "ec2", "describe-instances", "--output", "json"]
    if region:
        cmd.extend(["--region", region])
    if instance_ids:
        cmd.extend(["--instance-ids", *instance_ids])
    else:
        cmd.extend(
            [
                "--filters",
                f"Name=capacity-reservation-id,Values={reservation_id}",
                "Name=instance-state-name,Values=pending,running",
            ]
        )
    payload = json.loads(_run_local(cmd, capture=True).stdout)
    instances = [inst for res in payload.get("Reservations", []) for inst in res.get("Instances", [])]
    instances.sort(key=lambda inst: (inst.get("LaunchTime", ""), inst.get("InstanceId", "")))
    return [
        ClusterNode(
            name=f"node-{idx}",
            instance_id=inst["InstanceId"],
            private_ip=inst.get("PrivateIpAddress") or "",
            public_ip=inst.get("PublicIpAddress") or "",
            instance_type=inst.get("InstanceType") or "",
            availability_zone=(inst.get("Placement") or {}).get("AvailabilityZone") or "",
        )
        for idx, inst in enumerate(instances)
    ]


def _resolve_latest_dlami(region: str | None) -> str:
    cmd = [
        "aws",
        "ssm",
        "get-parameter",
        "--name",
        DEFAULT_DLAMI_SSM_PARAM,
        "--query",
        "Parameter.Value",
        "--output",
        "text",
    ]
    if region:
        cmd.extend(["--region", region])
    return _run_local(cmd, capture=True).stdout.strip()


def _resolve_node_scratch(node: ClusterNode, cluster: ClusterState, explicit_scratch: str | None) -> str:
    if explicit_scratch:
        return explicit_scratch
    if cluster.scratch_dir:
        return cluster.scratch_dir
    out = _run_ssh(
        node,
        SCRATCH_RESOLVE_SHELL,
        ssh_user=cluster.ssh_user,
        ssh_key=cluster.ssh_key,
        capture=True,
    ).stdout.strip()
    if not out:
        raise RuntimeError(
            f"No local scratch mount >20 GB found on {node.name}. Mount NVMe RAID-0 (e.g. /opt/dlami/nvme) "
            f"or pass --scratch-dir."
        )
    return out


def _snapshot_model_on_node(
    node: ClusterNode,
    cluster: ClusterState,
    *,
    trainer_image: str,
    family: str,
    model_revision: str,
    scratch_dir: str,
    env_file: str | None,
    aws_dir: str | None,
    docker_runtime: str | None,
) -> str:
    """Ensure ``model_revision`` is snapshotted in ``scratch_dir/hf`` on ``node`` and return its path."""
    repo_id = MODELS[family]
    ignore = '["consolidated*.safetensors"]' if family == "ministral" else "None"
    py = (
        "from huggingface_hub import snapshot_download; "
        f"print(snapshot_download({repo_id!r}, revision={model_revision!r}, ignore_patterns={ignore}, max_workers=8))"
    )
    repo_dir = resolve_remote_repo_dir(cluster.remote_repo_dir, cluster.ssh_user)
    cmd = build_trainer_docker_command(
        container_name=f"{CONTAINER_PREFIX}-snap-{uuid4().hex[:8]}",
        trainer_image=trainer_image,
        repo_dir=repo_dir,
        scratch_dir=scratch_dir,
        inner_shell_cmd=f"python -c {shlex.quote(py)}",
        gpu_ids=None,
        use_efa=False,
        env_file=env_file,
        aws_dir=aws_dir,
        docker_runtime=docker_runtime,
        detached=False,
    )
    out = _run_ssh(
        node,
        " ".join(shlex.quote(c) for c in cmd),
        ssh_user=cluster.ssh_user,
        ssh_key=cluster.ssh_key,
        capture=True,
    ).stdout.strip()
    return out.splitlines()[-1].strip()


def cmd_inspect(args: argparse.Namespace) -> None:
    res = _describe_reservation(args.reservation_id, args.region)
    nodes = _describe_reservation_instances(args.reservation_id, args.region)
    summary = {
        "CapacityReservationId": res.get("CapacityReservationId"),
        "State": res.get("State"),
        "InstanceType": res.get("InstanceType"),
        "AvailabilityZone": res.get("AvailabilityZone"),
        "TotalInstanceCount": res.get("TotalInstanceCount"),
        "AvailableInstanceCount": res.get("AvailableInstanceCount"),
        "StartDate": res.get("StartDate"),
        "EndDate": res.get("EndDate"),
        "RunningReservationInstances": [asdict(n) for n in nodes],
    }
    print(json.dumps(summary, indent=2, default=str))


def cmd_discover(args: argparse.Namespace) -> None:
    """Write ``cluster.json`` from already-running EC2 instances in the Capacity Block (e.g. launched via Console)."""
    nodes = _describe_reservation_instances(args.reservation_id, args.region, instance_ids=args.instance_ids)
    if not nodes:
        raise RuntimeError(f"No running instances found for capacity reservation {args.reservation_id!r}")
    cluster = ClusterState(
        reservation_id=args.reservation_id,
        region=args.region or "",
        ssh_user=args.ssh_user,
        ssh_key=args.ssh_key,
        remote_repo_dir=resolve_remote_repo_dir(args.remote_repo_dir, args.ssh_user),
        scratch_dir=args.scratch_dir,
        nodes=nodes,
    )
    args.cluster_file.write_text(json.dumps(cluster.to_dict(), indent=2) + "\n", encoding="utf-8")
    logger.info("Discovered %d instances and wrote %s", len(nodes), args.cluster_file)
    print(json.dumps(cluster.to_dict(), indent=2))


def cmd_provision(args: argparse.Namespace) -> None:
    if args.dry_run:
        instance_type = args.instance_type or "p5.48xlarge"
        availability_zone = args.availability_zone or "<reservation-az>"
        ami_id = args.ami_id or "<latest-ubuntu-24.04-dlami>"
        count = args.count or 2
    else:
        res = _describe_reservation(args.reservation_id, args.region)
        instance_type = args.instance_type or res["InstanceType"]
        availability_zone = args.availability_zone or res["AvailabilityZone"]
        count = args.count or int(res.get("AvailableInstanceCount") or res.get("TotalInstanceCount") or 2)
        if count <= 0:
            raise RuntimeError(
                f"Capacity reservation {args.reservation_id} has AvailableInstanceCount=0 "
                f"(State={res.get('State')}). Run `inspect` or `discover` for existing instances."
            )
        ami_id = args.ami_id or _resolve_latest_dlami(args.region)

    efa_cards = resolve_efa_card_count(instance_type, args.efa_network_cards)
    run_cmd = build_provision_command(
        reservation_id=args.reservation_id,
        region=args.region,
        instance_type=instance_type,
        availability_zone=availability_zone,
        count=count,
        ami_id=ami_id,
        key_name=args.key_name,
        subnet_id=args.subnet_id,
        security_group_id=args.security_group_id,
        efa_network_cards=efa_cards,
        root_volume_gb=args.root_volume_gb,
        associate_public_ip=args.associate_public_ip,
        iam_instance_profile=args.iam_instance_profile,
    )
    if args.dry_run:
        print("# Dry run — would execute:")
        print(" ".join(shlex.quote(c) for c in run_cmd))
        return

    launched = json.loads(_run_local(run_cmd, capture=True).stdout)
    instance_ids = [inst["InstanceId"] for inst in launched["Instances"]]
    logger.info("Launched %d Capacity Block instances: %s", len(instance_ids), ", ".join(instance_ids))
    wait_cmd = ["aws", "ec2", "wait", "instance-status-ok", "--instance-ids", *instance_ids]
    if args.region:
        wait_cmd.extend(["--region", args.region])
    logger.info("Waiting for EC2 instance-status-ok...")
    _run_local(wait_cmd)

    nodes = _describe_reservation_instances(args.reservation_id, args.region, instance_ids=instance_ids)
    cluster = ClusterState(
        reservation_id=args.reservation_id,
        region=args.region or "",
        ssh_user=args.ssh_user,
        ssh_key=args.ssh_key,
        remote_repo_dir=resolve_remote_repo_dir(args.remote_repo_dir, args.ssh_user),
        scratch_dir=args.scratch_dir,
        nodes=nodes,
    )
    args.cluster_file.write_text(json.dumps(cluster.to_dict(), indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote cluster inventory to %s", args.cluster_file)
    print(json.dumps(cluster.to_dict(), indent=2))


def cmd_bootstrap(args: argparse.Namespace) -> None:
    cluster = _load_cluster(args.cluster_file)
    trainer_image, vllm_image = resolve_images(
        args.family, args.gpu_arch, allow_unsupported_arch=args.allow_unsupported_arch
    )
    repo_dir = resolve_remote_repo_dir(cluster.remote_repo_dir, cluster.ssh_user)
    local_repo = Path(__file__).resolve().parents[4]
    images = [trainer_image, vllm_image]

    if args.dry_run:
        plan = {
            "nodes": [asdict(n) for n in cluster.nodes],
            "local_repo": str(local_repo),
            "remote_repo_dir": repo_dir,
            "images_to_pull": images,
            "prefetch_model": args.prefetch_model,
            "env_file": str(args.env_file) if args.env_file else None,
        }
        print(json.dumps(plan, indent=2))
        return

    ssh_opts = "-o StrictHostKeyChecking=accept-new"
    if cluster.ssh_key:
        ssh_opts += f" -i {shlex.quote(cluster.ssh_key)}"

    for node in cluster.nodes:
        _run_ssh(
            node,
            f"mkdir -p {shlex.quote(repo_dir)}",
            ssh_user=cluster.ssh_user,
            ssh_key=cluster.ssh_key,
        )
        _run_local(
            [
                "rsync",
                "-az",
                "--delete",
                "--exclude",
                ".git",
                "--exclude",
                "__pycache__",
                "--exclude",
                "*.pyc",
                "--exclude",
                ".env",
                "-e",
                f"ssh {ssh_opts}",
                f"{local_repo}/",
                f"{cluster.ssh_user}@{node.ssh_host}:{repo_dir}/",
            ]
        )
        if args.env_file:
            _run_local(
                [
                    "rsync",
                    "-az",
                    "-e",
                    f"ssh {ssh_opts}",
                    str(args.env_file),
                    f"{cluster.ssh_user}@{node.ssh_host}:{repo_dir}/.env",
                ]
            )
        scratch = _resolve_node_scratch(node, cluster, args.scratch_dir)
        q_scratch = shlex.quote(scratch)
        setup_script = "\n".join(
            [
                "set -euo pipefail",
                "echo '=== Host GPU & Driver ==='",
                "nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv",
                f"echo '=== Scratch volume: {scratch} ==='",
                f"df -h {q_scratch}",
                f"mkdir -p {q_scratch}/hf {q_scratch}/hf/datasets {q_scratch}/tmp "
                f"{q_scratch}/runs {q_scratch}/work_data {q_scratch}/adapters",
                "echo '=== EFA devices ==='",
                "ls -la /dev/infiniband || true",
                "command -v fi_info >/dev/null && fi_info -p efa -t FI_EP_RDM | head -n 20 || true",
                "echo '=== NVLink health preflight ==='",
                f"cd {shlex.quote(repo_dir)} && python3 scripts/profiling/nvlink_health.py",
                "echo '=== Pulling ECR Public Halo images ==='",
                *[f"docker pull {shlex.quote(img)}" for img in images],
            ]
        )
        _run_ssh(node, setup_script, ssh_user=cluster.ssh_user, ssh_key=cluster.ssh_key)

    if args.prefetch_model:
        first_scratch = _resolve_node_scratch(cluster.nodes[0], cluster, args.scratch_dir)
        remote_env = f"{repo_dir}/.env" if args.env_file else None
        rev_py = f"from huggingface_hub import HfApi; print(HfApi().model_info({MODELS[args.family]!r}).sha)"
        rev_cmd = build_trainer_docker_command(
            container_name=f"{CONTAINER_PREFIX}-rev-{uuid4().hex[:8]}",
            trainer_image=trainer_image,
            repo_dir=repo_dir,
            scratch_dir=first_scratch,
            inner_shell_cmd=f"python -c {shlex.quote(rev_py)}",
            gpu_ids=None,
            use_efa=False,
            env_file=remote_env,
            aws_dir=args.aws_dir,
            docker_runtime=args.docker_runtime,
            detached=False,
        )
        rev = (
            _run_ssh(
                cluster.nodes[0],
                " ".join(shlex.quote(c) for c in rev_cmd),
                ssh_user=cluster.ssh_user,
                ssh_key=cluster.ssh_key,
                capture=True,
            )
            .stdout.strip()
            .splitlines()[-1]
        )
        for node in cluster.nodes:
            node_scratch = _resolve_node_scratch(node, cluster, args.scratch_dir)
            snap_path = _snapshot_model_on_node(
                node,
                cluster,
                trainer_image=trainer_image,
                family=args.family,
                model_revision=rev,
                scratch_dir=node_scratch,
                env_file=remote_env,
                aws_dir=args.aws_dir,
                docker_runtime=args.docker_runtime,
            )
            logger.info("[%s] Prefetched %s@%s -> %s", node.name, MODELS[args.family], rev[:12], snap_path)


def cmd_launch(args: argparse.Namespace) -> None:
    cluster = _load_cluster(args.cluster_file)
    run_id = args.run_id or f"{args.mode}-{args.family}-{args.context_mode}-{uuid4().hex[:8]}"
    remote_env_file = args.remote_env_file
    if args.dry_run:
        scratch_dir = args.scratch_dir or cluster.scratch_dir or "/opt/dlami/nvme"
    else:
        target_node = cluster.nodes[0] if args.topology == "two-node" else cluster.nodes[args.node_index]
        scratch_dir = _resolve_node_scratch(target_node, cluster, args.scratch_dir)

    plan = build_launch_plan(
        cluster=cluster,
        topology=args.topology,
        family=args.family,
        mode=args.mode,
        context_mode=args.context_mode,
        run_id=run_id,
        scratch_dir=scratch_dir,
        gpu_arch=args.gpu_arch,
        allow_unsupported_arch=args.allow_unsupported_arch,
        node_index=args.node_index,
        train_gpus=args.train_gpus,
        serve_gpus=args.serve_gpus,
        vllm_tp=args.vllm_tp,
        total_episodes=args.total_episodes,
        num_generations=args.num_generations,
        max_steps=args.max_steps,
        max_turns=args.max_turns,
        eval_steps=args.eval_steps,
        report_to=args.report_to,
        group_port=args.group_port,
        vllm_port_base=args.vllm_port_base,
        s3_uri=args.s3_uri,
        s3_sync_interval_s=args.s3_sync_interval,
        env_file=remote_env_file,
        aws_dir=args.aws_dir,
        docker_runtime=args.docker_runtime,
        model_revision=args.model_revision,
        skip_efa_check=args.skip_efa_check,
        steps_per_round=args.steps_per_round,
        offload_checkpoints=args.offload_checkpoints,
        zero3=args.zero3,
        lora=args.lora,
        save_steps=args.save_steps,
        attn_implementation=args.attn_implementation,
        domain=args.domain,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )
    if args.dry_run:
        placeholder_model = f"{scratch_dir}/hf/hub/models--{MODELS[args.family].replace('/', '--')}/snapshots/<rev>"
        rendered_vllm = [
            " ".join(
                shlex.quote(c)
                for c in build_vllm_docker_command(
                    container_name=spec["container_name"],
                    vllm_image=spec["vllm_image"],
                    family=args.family,
                    model_path=placeholder_model,
                    served_model_name=placeholder_model,
                    gpu_slice=spec["gpu_slice"],
                    bind_host=spec["bind_host"],
                    port=spec["port"],
                    scratch_dir=scratch_dir,
                    use_efa=spec["use_efa"],
                    env_file=remote_env_file,
                    docker_runtime=args.docker_runtime,
                    max_model_len=spec["max_model_len"],
                )
            )
            for spec in plan["vllm_specs"]
        ]
        plan["vllm_docker_commands_preview"] = rendered_vllm
        plan["prepare_cmd_str"] = " ".join(shlex.quote(c) for c in plan["prepare_cmd"])
        plan["train_cmd_str"] = " ".join(shlex.quote(c) for c in plan["train_cmd"])
        if plan["efa_check_cmd"]:
            plan["efa_check_cmd_str"] = " ".join(shlex.quote(c) for c in plan["efa_check_cmd"])
        print(json.dumps(plan, indent=2))
        return

    trainer_node = ClusterNode(**plan["trainer_node"])
    server_node = ClusterNode(**plan["server_node"])
    server_scratch = (
        scratch_dir
        if server_node.instance_id == trainer_node.instance_id
        else _resolve_node_scratch(server_node, cluster, args.scratch_dir)
    )

    _run_ssh(
        trainer_node,
        " ".join(shlex.quote(c) for c in plan["prepare_cmd"]),
        ssh_user=cluster.ssh_user,
        ssh_key=cluster.ssh_key,
    )
    sources_raw = _run_ssh(
        trainer_node,
        f"cat {shlex.quote(plan['run_dir'] + '/sources.json')}",
        ssh_user=cluster.ssh_user,
        ssh_key=cluster.ssh_key,
        capture=True,
    ).stdout
    sources = json.loads(sources_raw)
    trainer_model_path = sources["model_path"]
    model_rev = sources["model_revision"]

    if server_node.instance_id != trainer_node.instance_id:
        server_model_path = _snapshot_model_on_node(
            server_node,
            cluster,
            trainer_image=plan["trainer_image"],
            family=args.family,
            model_revision=model_rev,
            scratch_dir=server_scratch,
            env_file=remote_env_file,
            aws_dir=args.aws_dir,
            docker_runtime=args.docker_runtime,
        )
    else:
        server_model_path = trainer_model_path

    for spec in plan["vllm_specs"]:
        vllm_cmd = build_vllm_docker_command(
            container_name=spec["container_name"],
            vllm_image=spec["vllm_image"],
            family=args.family,
            model_path=server_model_path,
            served_model_name=trainer_model_path,
            gpu_slice=spec["gpu_slice"],
            bind_host=spec["bind_host"],
            port=spec["port"],
            scratch_dir=server_scratch,
            use_efa=spec["use_efa"],
            env_file=remote_env_file,
            docker_runtime=args.docker_runtime,
            detached=True,
            max_model_len=spec["max_model_len"],
        )
        _run_ssh(
            server_node,
            " ".join(shlex.quote(c) for c in vllm_cmd),
            ssh_user=cluster.ssh_user,
            ssh_key=cluster.ssh_key,
        )

    health_checks = "\n".join(
        [
            "set -euo pipefail",
            f"DEADLINE=$(( $(date +%s) + {int(args.server_ready_timeout)} ))",
            *[
                f"until curl -sf {shlex.quote(url + '/health')} >/dev/null; do "
                f'[ $(date +%s) -ge "$DEADLINE" ] && {{ echo "Timed out waiting for {url}" >&2; exit 1; }}; '
                "sleep 3; done; "
                f'echo "Ready: {url}"'
                for url in plan["server_urls"]
            ],
        ]
    )
    _run_ssh(trainer_node, health_checks, ssh_user=cluster.ssh_user, ssh_key=cluster.ssh_key)

    if plan["efa_check_cmd"]:
        _run_ssh(
            trainer_node,
            " ".join(shlex.quote(c) for c in plan["efa_check_cmd"]),
            ssh_user=cluster.ssh_user,
            ssh_key=cluster.ssh_key,
        )

    _run_ssh(
        trainer_node,
        " ".join(shlex.quote(c) for c in plan["train_cmd"]),
        ssh_user=cluster.ssh_user,
        ssh_key=cluster.ssh_key,
    )
    logger.info("Launched run %s on %s (logs: %s/train.log)", run_id, trainer_node.name, plan["run_dir"])
    print(
        json.dumps(
            {
                "run_id": run_id,
                "trainer_node": trainer_node.name,
                "server_node": server_node.name,
                "run_dir": plan["run_dir"],
                "server_urls": plan["server_urls"],
                "tail_log": f"ssh {cluster.ssh_user}@{trainer_node.ssh_host} 'tail -f {plan['run_dir']}/train.log'",
                "tensorboard": (
                    f"ssh -L 6006:127.0.0.1:6006 {cluster.ssh_user}@{trainer_node.ssh_host} "
                    f"'tensorboard --logdir {plan['run_dir']}/training --port 6006'"
                ),
            },
            indent=2,
        )
    )


def cmd_eval(args: argparse.Namespace) -> None:
    cluster = _load_cluster(args.cluster_file)
    trainer_image, vllm_image = resolve_images(
        args.family, args.gpu_arch, allow_unsupported_arch=args.allow_unsupported_arch
    )
    repo_dir = resolve_remote_repo_dir(cluster.remote_repo_dir, cluster.ssh_user)
    node = cluster.nodes[args.node_index]
    scratch_dir = (
        args.scratch_dir or cluster.scratch_dir or "/opt/dlami/nvme"
        if args.dry_run
        else _resolve_node_scratch(node, cluster, args.scratch_dir)
    )
    tag = "ckpt" if args.checkpoint else "base"
    run_id = args.run_id or f"eval-{args.family}-{tag}-{args.context_mode}-{uuid4().hex[:8]}"
    run_dir = f"{scratch_dir}/runs/{run_id}"
    work_dir = f"{scratch_dir}/work_eval/{run_id}"
    dataset_cache_dir = f"{scratch_dir}/runs/_dataset_cache"
    gpu_slice = list(range(args.vllm_tp))

    prep_argv = [
        "python",
        "-u",
        "-m",
        "examples.grpo.environmental.log_rca.evaluate",
        args.family,
        run_dir,
        "--context-mode",
        args.context_mode,
        "--num-examples",
        str(args.num_examples),
        "--num-samples",
        str(args.num_samples),
        "--max-workers",
        str(args.max_workers),
        "--work-dir",
        work_dir,
        "--dataset-cache-dir",
        dataset_cache_dir,
        "--prepare-only",
    ]
    if args.checkpoint:
        prep_argv.extend(["--checkpoint", args.checkpoint])

    prep_cmd = build_trainer_docker_command(
        container_name=f"{CONTAINER_PREFIX}-evalprep-{run_id}",
        trainer_image=trainer_image,
        repo_dir=repo_dir,
        scratch_dir=scratch_dir,
        inner_shell_cmd=" ".join(shlex.quote(a) for a in prep_argv),
        gpu_ids=None,
        use_efa=False,
        env_file=args.remote_env_file,
        aws_dir=args.aws_dir,
        docker_runtime=args.docker_runtime,
        detached=False,
    )
    eval_argv = [
        "python",
        "-u",
        "-m",
        "examples.grpo.environmental.log_rca.evaluate",
        args.family,
        run_dir,
        "--context-mode",
        args.context_mode,
        "--num-examples",
        str(args.num_examples),
        "--num-samples",
        str(args.num_samples),
        "--max-workers",
        str(args.max_workers),
        "--base-url",
        f"http://127.0.0.1:{args.port}/v1",
    ]
    eval_inner = " ".join(shlex.quote(a) for a in eval_argv) + f" 2>&1 | tee {shlex.quote(run_dir)}/eval.log"
    eval_cmd = build_trainer_docker_command(
        container_name=f"{CONTAINER_PREFIX}-eval-{run_id}",
        trainer_image=trainer_image,
        repo_dir=repo_dir,
        scratch_dir=scratch_dir,
        inner_shell_cmd=eval_inner,
        gpu_ids=None,
        use_efa=False,
        env_file=args.remote_env_file,
        aws_dir=args.aws_dir,
        docker_runtime=args.docker_runtime,
        detached=False,
    )

    if args.dry_run:
        vllm_preview = build_vllm_docker_command(
            container_name=f"{CONTAINER_PREFIX}-evalvllm-{run_id}",
            vllm_image=vllm_image,
            family=args.family,
            model_path="<served_path_from_sources.json>",
            served_model_name="<served_path_from_sources.json>",
            gpu_slice=gpu_slice,
            bind_host="127.0.0.1",
            port=args.port,
            scratch_dir=scratch_dir,
            use_efa=False,
            env_file=args.remote_env_file,
            docker_runtime=args.docker_runtime,
        )
        print(
            json.dumps(
                {
                    "run_id": run_id,
                    "node": asdict(node),
                    "run_dir": run_dir,
                    "prepare_cmd": " ".join(shlex.quote(c) for c in prep_cmd),
                    "vllm_cmd_preview": " ".join(shlex.quote(c) for c in vllm_preview),
                    "eval_cmd": " ".join(shlex.quote(c) for c in eval_cmd),
                },
                indent=2,
            )
        )
        return

    _run_ssh(node, " ".join(shlex.quote(c) for c in prep_cmd), ssh_user=cluster.ssh_user, ssh_key=cluster.ssh_key)
    sources = json.loads(
        _run_ssh(
            node,
            f"cat {shlex.quote(run_dir + '/sources.json')}",
            ssh_user=cluster.ssh_user,
            ssh_key=cluster.ssh_key,
            capture=True,
        ).stdout
    )
    served_path = sources["served_path"]
    vllm_name = f"{CONTAINER_PREFIX}-evalvllm-{run_id}"
    vllm_cmd = build_vllm_docker_command(
        container_name=vllm_name,
        vllm_image=vllm_image,
        family=args.family,
        model_path=served_path,
        served_model_name=served_path,
        gpu_slice=gpu_slice,
        bind_host="127.0.0.1",
        port=args.port,
        scratch_dir=scratch_dir,
        use_efa=False,
        env_file=args.remote_env_file,
        docker_runtime=args.docker_runtime,
        detached=True,
    )
    try:
        _run_ssh(node, " ".join(shlex.quote(c) for c in vllm_cmd), ssh_user=cluster.ssh_user, ssh_key=cluster.ssh_key)
        _run_ssh(node, " ".join(shlex.quote(c) for c in eval_cmd), ssh_user=cluster.ssh_user, ssh_key=cluster.ssh_key)
    finally:
        _run_ssh(
            node,
            f"docker rm -f {shlex.quote(vllm_name)} >/dev/null 2>&1 || true",
            ssh_user=cluster.ssh_user,
            ssh_key=cluster.ssh_key,
        )
    if args.s3_uri:
        target = args.s3_uri.rstrip("/") + "/" + run_id
        _run_ssh(
            node,
            f"aws s3 sync {shlex.quote(run_dir)} {shlex.quote(target)}",
            ssh_user=cluster.ssh_user,
            ssh_key=cluster.ssh_key,
        )


def cmd_sync_s3(args: argparse.Namespace) -> None:
    cluster = _load_cluster(args.cluster_file)
    targets = [cluster.nodes[args.node_index]] if args.node_index is not None else cluster.nodes
    for node in targets:
        scratch = (
            args.scratch_dir or cluster.scratch_dir or "/opt/dlami/nvme"
            if args.dry_run
            else _resolve_node_scratch(node, cluster, args.scratch_dir)
        )
        src = f"{scratch}/runs"
        dst = args.s3_uri.rstrip("/") + f"/{node.name}"
        sync_cmd = f"aws s3 sync {shlex.quote(src)} {shlex.quote(dst)}"
        if args.dry_run:
            print(f"[{node.name}] {sync_cmd}")
        else:
            _run_ssh(node, sync_cmd, ssh_user=cluster.ssh_user, ssh_key=cluster.ssh_key)


def cmd_stop(args: argparse.Namespace) -> None:
    cluster = _load_cluster(args.cluster_file)
    targets = [cluster.nodes[args.node_index]] if args.node_index is not None else cluster.nodes
    filters = f"--filter name={shlex.quote(CONTAINER_PREFIX)}"
    if args.run_id:
        filters += f" --filter name={shlex.quote(args.run_id)}"
    stop_cmd = (
        f'ids=$(docker ps -q {filters}); [ -n "$ids" ] && docker stop -t 15 $ids || echo "No matching containers"'
    )
    for node in targets:
        if args.dry_run:
            print(f"[{node.name}] {stop_cmd}")
        else:
            _run_ssh(node, stop_cmd, ssh_user=cluster.ssh_user, ssh_key=cluster.ssh_key)
    if args.s3_uri:
        cmd_sync_s3(args)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manage AWS EC2 Capacity Block nodes and Track 1 log/RCA Halo GRPO runs."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Inspect Capacity Block reservation and running instances.")
    p_inspect.add_argument("--reservation-id", default=DEFAULT_CAPACITY_RESERVATION_ID)
    p_inspect.add_argument("--region", default=None)
    p_inspect.set_defaults(func=cmd_inspect)

    p_disc = sub.add_parser("discover", help="Write cluster.json from already-running Capacity Block instances.")
    p_disc.add_argument("--reservation-id", default=DEFAULT_CAPACITY_RESERVATION_ID)
    p_disc.add_argument("--region", default=None)
    p_disc.add_argument("--instance-ids", nargs="+", default=None, help="Optional explicit EC2 instance IDs.")
    p_disc.add_argument("--ssh-user", default=DEFAULT_SSH_USER)
    p_disc.add_argument("--ssh-key", default=None, help="Local path to the private .pem key for SSH/rsync.")
    p_disc.add_argument("--remote-repo-dir", default=None)
    p_disc.add_argument("--scratch-dir", default=None)
    p_disc.add_argument("--cluster-file", type=Path, default=DEFAULT_CLUSTER_FILE)
    p_disc.set_defaults(func=cmd_discover)

    p_prov = sub.add_parser("provision", help="Launch EC2 instances into the Capacity Block and save cluster.json.")
    p_prov.add_argument("--reservation-id", default=DEFAULT_CAPACITY_RESERVATION_ID)
    p_prov.add_argument("--region", default=None)
    p_prov.add_argument("--subnet-id", required=True, help="Subnet ID in the Capacity Block's Availability Zone.")
    p_prov.add_argument(
        "--security-group-id",
        required=True,
        help="Security group allowing SSH plus intra-SG all-traffic (EFA/NCCL/vLLM/c10d).",
    )
    p_prov.add_argument("--key-name", required=True, help="EC2 SSH key pair name.")
    p_prov.add_argument("--ssh-key", default=None, help="Local path to the private .pem key for SSH/rsync.")
    p_prov.add_argument("--ssh-user", default=DEFAULT_SSH_USER)
    p_prov.add_argument(
        "--ami-id", default=None, help="Optional AMI override (defaults to latest Ubuntu 24.04 DLAMI)."
    )
    p_prov.add_argument("--instance-type", default=None, help="Optional override (auto-read from reservation).")
    p_prov.add_argument("--availability-zone", default=None, help="Optional override (auto-read from reservation).")
    p_prov.add_argument("--count", type=int, default=None, help="Instance count (defaults to reservation available).")
    p_prov.add_argument("--efa-network-cards", type=int, default=None, help="EFA cards (default: 32 on p5.48xlarge).")
    p_prov.add_argument("--root-volume-gb", type=int, default=DEFAULT_ROOT_VOLUME_GB)
    p_prov.add_argument("--associate-public-ip", action="store_true")
    p_prov.add_argument("--iam-instance-profile", default=None, help="Optional IAM instance profile for S3 sync.")
    p_prov.add_argument("--remote-repo-dir", default=None)
    p_prov.add_argument("--scratch-dir", default=None)
    p_prov.add_argument("--cluster-file", type=Path, default=DEFAULT_CLUSTER_FILE)
    p_prov.add_argument("--dry-run", action="store_true")
    p_prov.set_defaults(func=cmd_provision)

    p_boot = sub.add_parser("bootstrap", help="Sync repo, verify NVLink/EFA/scratch, and pull Halo Docker images.")
    p_boot.add_argument("--cluster-file", type=Path, default=DEFAULT_CLUSTER_FILE)
    p_boot.add_argument("--family", choices=tuple(MODELS), default="ministral")
    p_boot.add_argument("--gpu-arch", choices=("hopper", "blackwell"), default="hopper")
    p_boot.add_argument("--allow-unsupported-arch", action="store_true")
    p_boot.add_argument("--env-file", type=Path, default=None, help="Local .env file to copy to nodes.")
    p_boot.add_argument("--aws-dir", default=None, help="Optional remote ~/.aws directory to mount in containers.")
    p_boot.add_argument("--scratch-dir", default=None)
    p_boot.add_argument("--docker-runtime", default=None)
    p_boot.add_argument("--prefetch-model", action="store_true", help="Pre-download HF model snapshot on all nodes.")
    p_boot.add_argument("--dry-run", action="store_true")
    p_boot.set_defaults(func=cmd_bootstrap)

    p_launch = sub.add_parser("launch", help="Launch two-node (16x H100 EFA) or single-node (8x H100) GRPO run.")
    p_launch.add_argument("--cluster-file", type=Path, default=DEFAULT_CLUSTER_FILE)
    p_launch.add_argument("--topology", choices=("two-node", "single-node"), default="two-node")
    p_launch.add_argument("--node-index", type=int, default=0, help="Target node index for single-node topology.")
    p_launch.add_argument("--family", choices=tuple(MODELS), default="ministral")
    p_launch.add_argument("--mode", choices=("smoke", "train"), default="train")
    p_launch.add_argument("--context-mode", choices=CONTEXT_MODES, default="rewrite_context")
    p_launch.add_argument(
        "--domain", choices=DOMAINS, default="log_rca", help="Task domain; games plays TextArena puzzles (clm only)."
    )
    p_launch.add_argument("--gpu-arch", choices=("hopper", "blackwell"), default="hopper")
    p_launch.add_argument("--allow-unsupported-arch", action="store_true")
    p_launch.add_argument("--run-id", default=None)
    p_launch.add_argument("--train-gpus", type=int, default=None)
    p_launch.add_argument("--serve-gpus", type=int, default=None)
    p_launch.add_argument("--vllm-tp", type=int, default=None, help="TP per vLLM server (default: 2).")
    p_launch.add_argument("--total-episodes", type=int, default=None, help="Total episodes/step across trainer ranks.")
    p_launch.add_argument(
        "--num-generations", type=int, default=None, help="Rollouts per prompt group (default: 8 train, 4 smoke)."
    )
    p_launch.add_argument("--max-steps", type=int, default=None)
    p_launch.add_argument("--max-turns", type=int, default=None, help="Max assistant turns/episode (default: 50).")
    p_launch.add_argument("--eval-steps", type=int, default=None)
    p_launch.add_argument("--report-to", choices=("tensorboard", "wandb", "none"), default=None)
    p_launch.add_argument("--group-port", type=int, default=DEFAULT_GROUP_PORT)
    p_launch.add_argument("--vllm-port-base", type=int, default=DEFAULT_VLLM_PORT_BASE)
    p_launch.add_argument("--scratch-dir", default=None)
    p_launch.add_argument("--remote-env-file", default=None, help="Absolute path to .env on remote host.")
    p_launch.add_argument("--aws-dir", default=None, help="Optional remote ~/.aws directory to mount in containers.")
    p_launch.add_argument("--docker-runtime", default=None)
    p_launch.add_argument("--model-revision", default=None)
    p_launch.add_argument("--s3-uri", default=None, help="Optional s3://bucket/prefix for periodic + exit sync.")
    p_launch.add_argument("--s3-sync-interval", type=int, default=DEFAULT_S3_SYNC_INTERVAL_S)
    p_launch.add_argument("--server-ready-timeout", type=int, default=780)
    p_launch.add_argument("--skip-efa-check", action="store_true")
    p_launch.add_argument("--steps-per-round", type=int, default=1, help="Optimizer steps each rollout round feeds.")
    p_launch.add_argument(
        "--no-offload", dest="offload_checkpoints", action="store_false", help="Keep layer checkpoints in HBM."
    )
    p_launch.add_argument("--zero2", dest="zero3", action="store_false", help="FSDP2 ZeRO-2 instead of ZeRO-3.")
    p_launch.add_argument(
        "--full-finetune", dest="lora", action="store_false", help="Train every Ministral weight instead of LoRA."
    )
    p_launch.add_argument("--save-steps", type=int, default=None)
    p_launch.add_argument(
        "--resume-from-checkpoint", default=None, help="Trainer-container path of a checkpoint to resume from."
    )
    p_launch.add_argument(
        "--attn-implementation",
        default=None,
        help="Optional attention backend override (defaults to flash_attention_3 for ministral on Hopper).",
    )
    p_launch.add_argument("--dry-run", action="store_true")
    p_launch.set_defaults(func=cmd_launch)

    p_eval = sub.add_parser("eval", help="Run standalone held-out OOD dev-set evaluation on one AWS node.")
    p_eval.add_argument("--cluster-file", type=Path, default=DEFAULT_CLUSTER_FILE)
    p_eval.add_argument("--node-index", type=int, default=0)
    p_eval.add_argument("--family", choices=tuple(MODELS), default="ministral")
    p_eval.add_argument("--gpu-arch", choices=("hopper", "blackwell"), default="hopper")
    p_eval.add_argument("--allow-unsupported-arch", action="store_true")
    p_eval.add_argument("--checkpoint", default=None, help="Remote path to checkpoint directory on the node.")
    p_eval.add_argument("--context-mode", choices=CONTEXT_MODES, default="rewrite_context")
    p_eval.add_argument("--num-examples", type=int, default=0)
    p_eval.add_argument("--num-samples", type=int, default=1)
    p_eval.add_argument("--max-workers", type=int, default=32)
    p_eval.add_argument("--vllm-tp", type=int, default=2)
    p_eval.add_argument("--port", type=int, default=DEFAULT_VLLM_PORT_BASE)
    p_eval.add_argument("--run-id", default=None)
    p_eval.add_argument("--scratch-dir", default=None)
    p_eval.add_argument("--remote-env-file", default=None)
    p_eval.add_argument("--aws-dir", default=None)
    p_eval.add_argument("--docker-runtime", default=None)
    p_eval.add_argument("--s3-uri", default=None)
    p_eval.add_argument("--dry-run", action="store_true")
    p_eval.set_defaults(func=cmd_eval)

    p_sync = sub.add_parser("sync-s3", help="Sync scratch runs (checkpoints + TensorBoard logs) to S3.")
    p_sync.add_argument("--cluster-file", type=Path, default=DEFAULT_CLUSTER_FILE)
    p_sync.add_argument("--s3-uri", required=True)
    p_sync.add_argument("--node-index", type=int, default=None)
    p_sync.add_argument("--scratch-dir", default=None)
    p_sync.add_argument("--dry-run", action="store_true")
    p_sync.set_defaults(func=cmd_sync_s3)

    p_stop = sub.add_parser("stop", help="Stop halo-log-rca Docker containers on cluster node(s).")
    p_stop.add_argument("--cluster-file", type=Path, default=DEFAULT_CLUSTER_FILE)
    p_stop.add_argument("--node-index", type=int, default=None)
    p_stop.add_argument("--run-id", default=None)
    p_stop.add_argument("--s3-uri", default=None, help="Optional S3 sync after stopping containers.")
    p_stop.add_argument("--scratch-dir", default=None)
    p_stop.add_argument("--dry-run", action="store_true")
    p_stop.set_defaults(func=cmd_stop)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
