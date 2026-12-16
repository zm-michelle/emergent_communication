import csv
import json
import signal
import time
from collections import deque
from pathlib import Path
 
import numpy as np
import torch
 
from src.agents.base import LearningAgent
from src.agents.mappo import MAPPO
from src.training.buffer import RolloutBuffer
from src.training.config import TrainConfig
from src.training.vec_env import VecRescueEnv



class _StopFlag: 
    def __init__(self):
        self.stop = False
        signal.signal(signal.SIGINT, self._handle)
        signal.signal(signal.SIGTERM, self._handle)
 
    def _handle(self, signum, frame):
        if self.stop:   
            raise KeyboardInterrupt
        print(f"\n[signal {signum}] stopping after this update")
        self.stop = True
 
 
class CsvLogger:
    def __init__(self, path, append):

        self.path = Path(path)
        self.fields = None

        if append and self.path.exists():

            with open(self.path) as f:
                self.fields = next(csv.reader(f), None)
        else:
            self.path.write_text("")
 
    def write(self, row):

        if self.fields is None:

            self.fields = list(row)

            with open(self.path, "a", newline="") as f:
                csv.writer(f).writerow(self.fields)

        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore").writerow(row)
 

def scheduled_find_bonus(cfg, env_steps):
    """find_bonus at the start until find_until."""
    trained = env_steps / cfg.total_steps

    return cfg.find_bonus * float(np.clip(1.0 - trained / cfg.find_until, 0.0, 1.0))


def train(cfg):

    if cfg.find_bonus > 0 and not 0.0 < cfg.find_until <= 1.0:
        raise ValueError("find_bonus needs 0 < find_until <= 1")

    if cfg.find_credit not in ("team", "own"):
        raise ValueError("find_credit must be 'team' or 'own'")

    torch.set_num_threads(cfg.torch_threads)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
 
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "checkpoint.pt"
    progress_path = run_dir / "progress.json"
 
    steps_per_update = cfg.rollout_steps * cfg.num_envs
    n_updates = max(1, cfg.total_steps // steps_per_update)
    stopper = _StopFlag()
 
    if cfg.init_from and not Path(cfg.init_from).exists():
        raise FileNotFoundError(f"--init-from {cfg.init_from} does not exist")


    with VecRescueEnv(cfg.env_kwargs(), cfg.num_envs, cfg.num_workers, seed=cfg.seed) as vec:
        
        agent = MAPPO(cfg, vec.observation_space, vec.action_space, vec.state_space)
        
        if not isinstance(agent, LearningAgent): # was
            raise TypeError(f"{type(agent).__name__} is not a LearningAgent")
  
        start_update, env_steps = 0, 0
        resumed = cfg.resume and ckpt_path.exists() and progress_path.exists()

        if resumed:
            env_steps = json.loads(progress_path.read_text())["env_steps"]

        if resumed:
            agent.load(ckpt_path)
            progress = json.loads(progress_path.read_text())
            start_update, env_steps = progress["update"], progress["env_steps"]

            print(f"resumed {run_dir} at update {start_update}/{n_updates} ({env_steps} env steps)")

            # new seed for the maps, so a resumed run doesn't replay the maps it started with
            obs, state = vec.reset(seed=cfg.seed + 10_000 * start_update)
        else:
            cfg.save(run_dir / "config.json")

            if cfg.init_from:
                agent.load_weights(cfg.init_from, actor_only=cfg.init_actor_only)
                print(f"starting from {cfg.init_from}")

            obs, state = vec.reset()

        logger = CsvLogger(run_dir / "metrics.csv", append=resumed)
 
        buffer = RolloutBuffer(cfg.rollout_steps, cfg.num_envs, cfg.n_agents,
                            vec.observation_space, vec.state_space)
        
        recent = deque(maxlen=50)   # last 50 finished episodes 

        print(f"{n_updates} updates x {steps_per_update} env steps "
              f"({cfg.num_envs} envs, {cfg.num_workers} workers, state_mode={cfg.state_mode})")
 
        def save(update):
            agent.save(ckpt_path)
            progress_path.write_text(json.dumps({"update": update, "env_steps": env_steps}))
 
        update = start_update
        train_aids_on = True

        for update in range(start_update, n_updates):
            t0 = time.perf_counter()

            if train_aids_on and env_steps >= cfg.aids_until * cfg.total_steps:
                train_aids_on = False
                vec.set_env_attr("reward_mode", "shared")
                vec.set_env_attr("shaping_weight", 0.0)
                print(f"aids off at {env_steps} env steps: shared reward, no shaping")

            find_bonus = scheduled_find_bonus(cfg, env_steps)
            vec.set_env_attr("find_bonus", find_bonus)

            buffer.reset()
            #
            # collect experience
            for _ in range(cfg.rollout_steps):
                actions, old_policy_outputs = agent.act_batch(obs, state)
                hidden = old_policy_outputs.pop("hidden", None) 
                next_obs, next_state, rewards, term, trunc, infos = vec.step(actions, hidden)

                agent.on_step_end(term, trunc)
                buffer.add(obs, state, actions, rewards, term, trunc, infos, **old_policy_outputs)
                obs, state = next_obs, next_state

            buffer.finish(state)
            t_collect = time.perf_counter() - t0
 
            stats = agent.update(buffer)
            env_steps += steps_per_update
            recent.extend(buffer.episodes)
 
            
            dt = time.perf_counter() - t0
            row = {
                "update": update + 1,
                "env_steps": env_steps,
                "episodes": len(buffer.episodes),
                "team_reward": _mean(e["team_reward"] for e in recent),
                "tasks_completed": _mean(sum(e["completed"].values()) for e in recent),
                "tasks_expired": _mean(sum(e["expired"].values()) for e in recent),
                "coalition_share": _coalition_share(recent),
                "aids_on": int(train_aids_on),
                "find_bonus": find_bonus,
                **stats,
                "steps_per_sec": steps_per_update / dt,
                "collect_frac": t_collect / dt,
            }

            logger.write(row)

            print(
                f"update {update + 1:>5}/{n_updates} | steps {env_steps:>9} | "
                f"reward {row['team_reward']:8.2f} | done {row['tasks_completed']:5.2f} "
                f"expired {row['tasks_expired']:5.2f} | coal {row['coalition_share']:.2f} | entropy {stats['entropy']:.3f} "
                f"kl {stats['approx_kl']:.4f} | ev {stats['explained_variance']:5.2f} | "
                f"{row['steps_per_sec']:6.0f} steps/s"
            )
 
            #  checkpoint 
            if (update + 1) % cfg.save_every == 0 or stopper.stop:
                save(update + 1)

            if stopper.stop:
                print(f"saved checkpoint at update {update + 1}; rerun the same command to continue")
                return
            
        save(n_updates)
        print(f"done. checkpoint: {ckpt_path}")
 
 
def _mean(values):
    values = list(values)
    return float(np.mean(values)) if values else float("nan")
 
 
def _coalition_share(episodes):

    by_size = [e["progress_by_size"] for e in episodes]
    total = sum(sum(p.values()) for p in by_size)

    if total == 0:
        return float("nan")
    
    return sum(v for p in by_size for size, v in p.items() if size >= 2) / total


def main(argv=None):
    train(TrainConfig.from_args(argv))
 
 
if __name__ == "__main__":
    main()