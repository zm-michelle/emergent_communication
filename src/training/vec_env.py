import multiprocessing as mp
import os
import traceback

import numpy as np
from src.environment.env import RescueEnv

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")

def buffer_specs(env, num_envs):
    """
    Defines names, shapes, and data types of arrays 
    to exchange information between processes
    """
    n_agents = len(env.possible_agents)
    obs_space = env.observation_space(env.possible_agents[0])

    specs = [
        ("obs:" + key, (num_envs, n_agents) + box.shape, box.dtype.str )
        for key, box in obs_space.spaces.items()
    ]

    specs += [
        ( "state", (num_envs, ) + env.state_space.shape, env.state_space.dtype.str ),
        ( "rewards", (num_envs, n_agents), "<f4"), # float32 
        ( "terminated", (num_envs, ), "|b1"), # bool
        ( "truncated", (num_envs, ), "|b1"), #bool
        ( "actions", (num_envs, n_agents), "<i8"), # int64
        ( "hidden", (num_envs, n_agents, env.hidden_dim), "<f4"), # float32, comm messages
    ]

    return specs

def allocate(specs, ctx):
    """
    Args:
        ctx: python multiprocessing context
    """
    raw = {}

    for name, shape, dtype in specs:
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        # create shared-mem array for step data
        raw[name] = ctx.RawArray("B", nbytes) if ctx is not None else bytearray(nbytes)
    
    return raw

def views(specs, raw):

    return {
        name: np.frombuffer(raw[name], dtype=np.dtype(dtype)).reshape(shape)
        for name, shape, dtype in specs
    }


class EnvRunner:
    def __init__(
            self,
            env_kwargs,
            seed,
            index,
            buffers
        ):

        self.env = RescueEnv(**env_kwargs, seed=seed)
        self.agents = list(self.env.possible_agents)
        self.i = index
        self.buffers = buffers
        self.obs_keys = [n[4:] for n in buffers if n.startswith("obs:")]

    def reset(self, seed=None):
        obs, _ = self.env.reset(seed=seed)
        self.write_obs(obs)

    def step(self):

        env, buffers, i = self.env, self.buffers, self.i
        actions = buffers["actions"][i]
        # give the env each robot's message
        env.set_hidden_states(buffers["hidden"][i])

        obs, reward, termination, _truncated, _ = env.step(
            {
                agent: int(actions[i]) for i, agent in enumerate(self.agents)
            }
        )

        buffers["rewards"][i] = [reward[a] for a in self.agents ]
        buffers["terminated"][i] = terminated = all(termination.values())
        buffers["truncated"][i] = truncated = all(_truncated.values())

        if not (terminated or truncated):

            self.write_obs(obs)
            return {}
        
        stats = env.episode_stats

        info = {
            "final_obs": {key: np.stack([obs[agent][key] for agent in self.agents]) for key in self.obs_keys},
            "final_state": env.state(),
            "episode": {
                "team_reward": stats["team_reward"],
                "length": env.steps,
                "completed": dict(stats["completed"]),
                "expired": dict(stats["expired"]),
                "map_seed": env.world.map_seed,
                "coalitions": dict(stats["coalitions"]),
                "progress_by_size": dict(stats["progress_by_size"]),
            },
        }
        self.reset()

        return info

    def write_obs(self, obs):

        buffer, i = self.buffers, self.i

        for key in self.obs_keys:
            buffer_rows = buffer["obs:" + key][i]

            for robot_index, agent in enumerate(self.agents):
                buffer_rows[robot_index] = obs[agent][key]
                buffer["state"][i] = self.env.state()

def worker(remote, parent_remote, env_kwargs, seeds, env_ids, specs, raw):

    parent_remote.close()

    try:
        buffers = views(specs, raw)
        env_runners = [EnvRunner(env_kwargs, seed, i, buffers) for seed, i in zip(seeds, env_ids)]

        remote.send(("ok", None))
        
        # wait to receive command from parent
        while True:
           
            command, data = remote.recv()

            if command == "step":
                remote.send(("ok", [r.step() for r in env_runners]))
            elif command == "reset":
                for runner, seed in zip(env_runners, data):
                    runner.reset(seed)
               
                remote.send(("ok", None))
            elif command == "set":

                name, value = data

                for runner in env_runners:
                    setattr(runner.env, name, value)

                remote.send(("ok", None))
            
            elif command == "close":
                break
    
    except KeyboardInterrupt:
        pass
    
    except Exception:
        # Send full traceback to main process
        try:
            remote.send(("error", traceback.format_exc()))
        except (BrokenPipeError, EOFError):
            pass


    finally:
        remote.close()


class VecRescueEnv:
    def __init__(
            self, 
            env_kwargs,
            num_envs,
            num_workers=None,
            seed=None,
            start_method="spawn",
        ):

        env_kwargs = dict(env_kwargs)
        env_kwargs.pop("seed", None)
        env_kwargs["render_mode"] = None # never open windows inside worjers

        if num_workers is None:
            num_workers = os.cpu_count() or 1

        self.num_envs = num_envs
        self.num_workers = min(num_workers, num_envs)
        self.closed = False

        seeds = [ None if seed is None else seed + i for i in range(num_envs)]

        # We can't set this as global vars since our envs kwargs can vary a lot
        probe = RescueEnv(**env_kwargs, seed=0) 
        self.agents = list(probe.possible_agents)
        self.n_agents = len(self.agents)
        self.observation_space = probe.observation_space(self.agents[0])
        
        self.action_space = probe.action_space(self.agents[0])
        self.state_space = probe.state_space

        specs = buffer_specs(probe, num_envs)
        del probe

        # NOTE: .sh script will catch no GPU so this is just for local runs
        if self.num_workers == 0:

            self.buffers = views(specs, allocate(specs, None))
            self.runners = [EnvRunner(env_kwargs, seed, i, self.buffers) for i, seed in enumerate(seeds)]
            return
        
        for var in THREAD_VARS:
            os.environ.setdefault(var, "1")
 
        ctx = mp.get_context(start_method)
        raw = allocate(specs, ctx)
        self.buffers = views(specs, raw)

        self.worker_env_ids = [
            ids.tolist()
            for ids in np.array_split(np.arange(num_envs), self.num_workers)
        ]
        self.remotes, self.procs = [], []

        for env_id in self.worker_env_ids:

            parent, child = ctx.Pipe()
            
            p = ctx.Process(
                target=worker,
                args=(child, parent, env_kwargs, [seeds[i] for i in env_id], env_id, specs, raw),
                daemon=True
            )
            p.start()
            child.close()
            self.remotes.append(parent)
            self.procs.append(p)

        for w in range(self.num_workers):
            self.receive(w)

    def reset(self, seed=None):
        seeds = [None if seed is None else seed + i for i in range(self.num_envs)]
        
        if self.num_workers == 0:
            for runner, seed in zip(self.runners, seeds):
                runner.reset(seed)
        else:
            self.check_open()
            
            for remote, env_id in zip(self.remotes, self.worker_env_ids):
                remote.send(("reset", [seeds[i] for i in env_id]))
            
            for worker in range(self.num_workers):
                self.receive(worker)

        return self.obs_copy(), self.buffers["state"].copy()
 
    def step(self, actions, hidden=None):
        
        actions = np.asarray(actions)

        if actions.shape != (self.num_envs, self.n_agents):
            raise ValueError(
                f"actions must have shape ({self.num_envs}, {self.n_agents}), got {actions.shape}"
            )
        
        if actions.min() < 0 or actions.max() >= self.action_space.n:
            raise ValueError(f"actions must be in 0..{self.action_space.n - 1}")
        
        self.buffers["actions"][:] = actions
        self.buffers["hidden"][:] = 0.0 if hidden is None else hidden
 
        if self.num_workers == 0:
            infos = [r.step() for r in self.runners]
        else:
            self.check_open()

            for remote in self.remotes:        
                remote.send(("step", None))

            infos = []

            for worker in range(self.num_workers):   
                infos.extend(self.receive(worker))
 
        b = self.buffers

        return (
            self.obs_copy(),
            b["state"].copy(),
            b["rewards"].copy(),
            b["terminated"].copy(),
            b["truncated"].copy(),
            infos,
        )
 
    def set_env_attr(self, name, value):

        if self.num_workers == 0:
            for r in self.runners:
                setattr(r.env, name, value)

            return

        self.check_open()

        for remote in self.remotes:
            remote.send(("set", (name, value)))
            
        for worker in range(self.num_workers):
            self.receive(worker)

    def close(self):

        if self.closed:
            return
        
        self.closed = True

        if self.num_workers == 0:
            return
        
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass

        for p in self.procs:

            p.join(timeout=5)

            if p.is_alive():
                p.terminate()

        for remote in self.remotes:

            remote.close()
 
    def __enter__(self):
        return self
 
    def __exit__(self, *exc):
        self.close()
 
    def __del__(self):

        try:
            self.close()
        except Exception:
            pass
 
    def obs_copy(self):
        return {name[4:]: arr.copy() for name, arr in self.buffers.items() if name.startswith("obs:")}
 
    def check_open(self):

        if self.closed:
            raise RuntimeError("VecRescueEnv is closed")
 
    def receive(self, worker_idx):
        
        try:
            status, payload = self.remotes[worker_idx].recv()
        except EOFError:
            self.close()
            raise RuntimeError(f"env worker {worker_idx} died unexpectedly") from None
        
        if status == "error":
            self.close()
            raise RuntimeError(f"env worker {worker_idx} crashed:\n{payload}")
        
        return payload