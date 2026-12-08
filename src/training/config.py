import argparse
import json
from dataclasses import asdict, dataclass, fields


@dataclass
class TrainConfig:
    # main configs
    size: int = 20
    view: int = 7
    max_steps: int = 200
    n_agents: int = 6
    reward_mode: str = "shared"        
    
    policy: str = "recurrent"        

    state_mode: str = "grid"        
    #tasks
    work_required: int = 20
    task_lifetime: int = 80
    min_task_size: int = 1            
    max_task_size: int = 3
    combo_table: str = "standard"
    min_coalition: int = 1             
    lower_level_prob: float = 0.0      
    lowest_level: int = 1

    # rewards
    shaping_weight: float = 0.0
    aids_until: float = 1.0
    team_weight: float = 0.5

    # map
    crowd_sigma: float = 5.0
    
    # hpc 
    num_envs: int = 8
    num_workers: int = 0               
    torch_threads: int = 1        

    #training    
    total_steps: int = 1_000_000      
    rollout_steps: int = 128          
    epochs: int = 5                   
    num_minibatches: int = 4

    # hyperparams
    lr: float = 5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2                 
    value_clip: float = 0.2           
    entropy_coef: float = 0.01
    value_coef: float = 1.0
    max_grad_norm: float = 10.0
    hidden: int = 128
    
    pool_method: str = "mean"          
    chunk_length: int = 16            
    value_norm: bool = True
    seed: int = 0
    run_dir: str = "runs/"
    save_every: int = 20             
    device: str = "cpu"
    init_from: str = ""
    init_actor_only: bool = False
    resume: bool = True                
 
    def env_kwargs(self):
        return dict(
            size=self.size, 
            view=self.view, 
            max_steps=self.max_steps, 
            render_mode=None,
            n_agents=self.n_agents, reward_mode=self.reward_mode, team_weight=self.team_weight,
            state_mode=self.state_mode, work_required=self.work_required,
            task_lifetime=self.task_lifetime, max_task_size=self.max_task_size,
            crowd_sigma=self.crowd_sigma, min_task_size=self.min_task_size,
            min_coalition=self.min_coalition, lower_level_prob=self.lower_level_prob,
            lowest_level=self.lowest_level, combo_table=self.combo_table,
            shaping_weight=self.shaping_weight,
            hidden_dim=self.hidden if self.policy == "comm" else 1,
        )
 
    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)
 
    @classmethod
    def from_args(cls, argv=None):

        p = argparse.ArgumentParser(description="Train MAPPO on RescueEnv")

        for f in fields(cls):
            flag = "--" + f.name.replace("_", "-")

            if f.type is bool or f.type == "bool":
                p.add_argument(flag, type=str_to_bool, default=f.default, metavar="BOOL")

            else:
                p.add_argument(flag, type=type(f.default), default=f.default)

        return cls(**vars(p.parse_args(argv)))
 
 
def str_to_bool(s):

    if s.lower() in ("1", "true", "yes", "y"):
        return True
    
    if s.lower() in ("0", "false", "no", "n"):
        return False
    
    raise argparse.ArgumentTypeError(f"expected true/false, got {s!r}")