"""Register the Track 1 clm environments, log/RCA and TextArena games, then hand off to Halo's GRPO entry point."""

from examples.grpo.environmental.log_rca import games
from examples.grpo.environmental.log_rca.environment import create_environment
from halo.environments.registry import register_environment
from scripts.training.grpo.environmental import main, with_distributed_teardown

if __name__ == "__main__":
    register_environment("log_rca_clm", create_environment)
    register_environment("textarena_games", games.create_environment)
    with_distributed_teardown(main)()
