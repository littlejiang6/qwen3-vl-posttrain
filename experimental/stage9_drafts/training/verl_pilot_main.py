"""Use the pinned main_ppo worker/data setup with our adapted recipe controller."""
import hydra
import ray
from pathlib import Path
from verl.trainer import main_ppo


class PilotTaskRunner(main_ppo.TaskRunner):
    def run(self, config):
        from training.verl_pilot_trainer import PilotTrainer
        # This assignment is confined to this independent Ray TaskRunner process.
        main_ppo.RayPPOTrainer = PilotTrainer
        return super().run(config)


@hydra.main(config_path=str(Path(main_ppo.__file__).parent / "config"), config_name="stage7_dapo", version_base=None)
def main(config):
    main_ppo.run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(PilotTaskRunner))


if __name__ == "__main__":
    main()
