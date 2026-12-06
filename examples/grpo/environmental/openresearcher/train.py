"""Register the custom task before handing the run to Halo's environmental GRPO entry point."""

from examples.grpo.environmental.openresearcher.environment import create_environment
from halo.environments.registry import register_environment
from scripts.training.grpo.environmental import main, with_distributed_teardown

if __name__ == "__main__":
    register_environment("openresearcher_clm", create_environment)
    with_distributed_teardown(main)()
