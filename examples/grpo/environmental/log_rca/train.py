"""Register the Track 1 log/RCA CLM environment before handing off to Halo's GRPO entry point."""

from examples.grpo.environmental.log_rca.environment import create_environment
from halo.environments.registry import register_environment
from scripts.training.grpo.environmental import main, with_distributed_teardown

if __name__ == "__main__":
    register_environment("log_rca_clm", create_environment)
    with_distributed_teardown(main)()
