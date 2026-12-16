
import argparse
import csv
import json
import shutil
import subprocess
from dataclasses import fields
from pathlib import Path
import numpy as np
from src.environment.env import N_MOVES, N_SPECIAL, RescueEnv
from src.training.config import TrainConfig
from src.agents.mappo import load_actor
import torch
from torch.distributions import Categorical
from src.environment.tasks import TaskStatus
from src.environment.world import task_count
from src.environment.render import compose_frame
import matplotlib.pyplot as plt

TASK_FIELDS = ("id", "row", "column", "size", "type", "level", "progress", "work_required", "age", "lifetime")


VIDEO_FPS = 8
VIDEO_CELL_PX = 24
HOLD_FINAL_SECONDS = 1.5


def write_mp4(frames, path, fps=VIDEO_FPS):
    # Made with generative AI
    ffmpeg = shutil.which("ffmpeg")

    height, width = frames[0].shape[:2]
    command = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ]
    held = list(frames) + [frames[-1]] * int(HOLD_FINAL_SECONDS * fps)
    subprocess.run(command, input=b"".join(np.ascontiguousarray(f).tobytes() for f in held), check=True)


def random_policy(rng, p_move=0.7):

    if rng.random() < p_move:
        return int(rng.integers(N_MOVES))
    
    return N_MOVES + int(rng.integers(N_SPECIAL))


def load_run(path):

    path = Path(path)
    run_dir = path.parent if path.suffix == ".pt" else path
    saved = json.loads((run_dir / "config.json").read_text())
    configs = {f.name for f in fields(TrainConfig)}

    cfg = TrainConfig(**{k: v for k, v in saved.items() if k in configs})
    cfg.device = "cpu"

    return cfg, run_dir, run_dir / "checkpoint.pt"


def task_values(task):
    return (task.id, task.y1, task.x1, task.n, task.task_type.value, task.level,
            task.progress, task.work_required, task.time_elapsed, task.lifetime)


def record_world(env, trace):

    world = env.world
    step = len(trace["positions"])

    tasks = np.full((world.target_n_tasks, len(TASK_FIELDS)), -1, dtype=np.int64)
    
    for slot, task in enumerate(sorted(world.tasks.values(), key=lambda task: task.id)):
        tasks[slot] = task_values(task)

    for task_id, _, status in world.last_events:
        trace["task_ends"].append((step, task_id, status is TaskStatus.COMPLETED))

    robots = range(env.n_agents)

    trace["positions"].append([world.robot_positions[i] for i in robots])
    trace["robot_task"].append([world.task_id_map[world.robot_positions[i]] for i in robots])
    trace["messages"].append(env.hidden_states.copy())
    trace["receivers"].append(env._nearby_robots())
    trace["tasks"].append(tasks)


def play_episode(env, seed, actor=None, deterministic=False, frames=None, trace=None, title=""):

    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    agents = list(env.possible_agents)
    # batch_size = n agents
    h = actor.initial_state(len(agents)) if actor is not None else None

    if frames is not None:
        frames.append(compose_frame(env, title))

    if trace is not None:
        trace["terrain"] = env.world.terrain.copy()
        record_world(env, trace)

    while env.agents:

        if actor is None:
            chosen = np.array([random_policy(rng) for _ in agents])
        else:
            batch = {k: np.stack([obs[agent][k] for agent in agents]) for k in obs[agents[0]]}

            with torch.no_grad():
                logits, h, encoded_input = actor(batch, h)
                dist = Categorical(logits=logits)
                chosen = (dist.probs.argmax(-1) if deterministic else dist.sample()).numpy()
            
                if actor.policy == "comm":
                    env.set_hidden_states(h.numpy())

            if trace is not None:
                trace["hidden"].append(h.numpy().astype(np.float32))
                trace["encoded_input"].append(encoded_input.numpy().astype(np.float32))
                trace["probabilities"].append(dist.probs.numpy().astype(np.float32))

        obs, rewards, _, _, infos = env.step(dict(zip(agents, chosen.tolist())))

        if frames is not None:
            frames.append(compose_frame(env, title))

        if trace is not None:
            trace["actions"].append(chosen)
            trace["rewards"].append([rewards[a] for a in agents])
            trace["team_rewards"].append(infos[agents[0]]["team_reward"])
            record_world(env, trace)

    stats = env.episode_stats
    progress = stats["progress_by_size"]
    total_progress = sum(progress.values())

    return {
        "seed": seed,
        "team_reward": float(stats["team_reward"]),
        "tasks_completed": sum(stats["completed"].values()),
        "tasks_expired": sum(stats["expired"].values()),
        # fraction of task work done in an episode that was done by robots
        "coalition_share": (
            sum(v for size, v in progress.items() if size >= 2) / total_progress
            if total_progress else float("nan")
        ),
        "length": env.steps,
    }


def summarize(episodes):

    summary = {}

    for k in ("team_reward", "tasks_completed", "tasks_expired", "coalition_share"):

        values = [episode[k] for episode in episodes if not np.isnan(episode[k])]

        summary[k] = {
            "mean": float(np.mean(values)) if values else float("nan"),
            "std": float(np.std(values)) if values else float("nan"),
        }
    
    return summary


def new_trace():
    keys = ("positions", "robot_task", "messages", "receivers", "tasks", "task_ends",
            "hidden", "encoded_input", "probabilities", "actions", "rewards", "team_rewards")
    
    return {key: [] for key in keys}


def write_csv(path, header, rows):

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def save_test_folder(out_dir, cfg, seeds, traces, episodes, random_episodes, deterministic):

    def stacked(key, dtype):
        return np.stack([np.asarray(trace[key], dtype=dtype) for trace in traces], axis=1)

    arrays = {
        "terrain.npy": np.stack([trace["terrain"] for trace in traces]),
        "robots/positions.npy": stacked("positions", np.int16),
        "robots/actions.npy": stacked("actions", np.int8),
        "robots/rewards.npy": stacked("rewards", np.float32),
        "robots/team_rewards.npy": stacked("team_rewards", np.float32),
        "robots/robot_task.npy": stacked("robot_task", np.int32),
        "network/hidden.npy": stacked("hidden", np.float16),
        "network/encoded_input.npy": stacked("encoded_input", np.float16),
        "network/probabilities.npy": stacked("probabilities", np.float16),
    }

    if cfg.policy == "comm":
        arrays["comm/messages.npy"] = stacked("messages", np.float16)
        arrays["comm/receivers.npy"] = stacked("receivers", bool)

    for name, array in arrays.items():
        path = out_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, array)

    episode_columns = ("seed", "tasks_completed", "tasks_expired", "team_reward", "coalition_share", "length")
    
    write_csv(out_dir / "episodes.csv", episode_columns,
              [[episode[c] for c in episode_columns] for episode in episodes])

    if random_episodes:
        write_csv(out_dir / "random_episodes.csv", episode_columns,
                  [[episode[c] for c in episode_columns] for episode in random_episodes])

    write_csv(
        out_dir / "tasks.csv", ("step", "episode") + TASK_FIELDS, 
        [
            (step, episode, *task)
            for episode, trace in enumerate(traces)
            for step, tasks in enumerate(trace["tasks"])
            for task in tasks
            if task[0] >= 0
        ]
    )

    write_csv(out_dir / "task_ends.csv", ("step", "episode", "task_id", "completed"), [
        (step, episode, task_id, int(completed))
        for episode, trace in enumerate(traces)
        for step, task_id, completed in trace["task_ends"]
    ])

    meta = {
            "run": str(out_dir.parent),
            "policy": cfg.policy,
            "deterministic": deterministic,
            "seeds": [int(seed) for seed in seeds],
            "steps": cfg.max_steps,
            "robots": cfg.n_agents,
            "arrays": {
                name: {"shape": list(array.shape), "dtype": str(array.dtype)}
                for name, array in arrays.items()
        },
        "summary": summarize(episodes),
    }

    if random_episodes:
        meta["random_summary"] = summarize(random_episodes)

    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))


def test(args):

    cfg, run_dir, checkpoint = load_run(args.checkpoint)

    if args.agents:
        # keep the number of tasks the model trained with
        cfg.n_tasks = cfg.n_tasks or task_count(cfg.n_agents)
        cfg.n_agents = args.agents

    torch.manual_seed(cfg.seed)

    render_mode = {"none": None, "human": "human", "mp4": "rgb_array"}[args.render]
    env = RescueEnv(**{**cfg.env_kwargs(), "render_mode": render_mode, "cell_px": VIDEO_CELL_PX})
    actor = load_actor(checkpoint, cfg, N_MOVES + N_SPECIAL)

    # Run on held out map
    seeds = [np.random.randint(10**5, 10**10) + i for i in range(args.episodes)]
    frames = [] if args.render == "mp4" else None
    print(f"testing {run_dir} ({cfg.policy}, {cfg.size}x{cfg.size}, {cfg.n_agents} robots, "
          f"level {cfg.min_coalition}) on {len(seeds)} held-out maps")

    trained, traces = [], []

    for episode, seed in enumerate(seeds):

        traces.append(new_trace())
        episode_frames = frames if episode == 0 else None

        title = f"{run_dir.parent.parent.name} / {run_dir.parent.name} / {run_dir.name}"
        env.window_title = title
        trained.append(play_episode(env, seed, actor, args.deterministic, episode_frames, traces[-1], title))
        
        cur_episode = trained[-1]
        print("map seed: ", seed)
        print(f"tasks_completed: {cur_episode['tasks_completed']:3d}")
        print(f"tasks_expired: {cur_episode['tasks_expired']:3d}")
        print(f"reward: {cur_episode['team_reward']:.1f}")
 

    random_episodes = []

    if args.random_baseline:
        baseline_env = RescueEnv(**cfg.env_kwargs())
        random_episodes = [play_episode(baseline_env, seed) for seed in seeds]
        baseline_env.close()

    for name, episodes in (("trained", trained), ("random", random_episodes)):
        if episodes:
            summary = summarize(episodes)
            print(f"{name}: tasks_completed {summary['tasks_completed']['mean']:.2f} ± {summary['tasks_completed']['std']:.2f}  "
                  f"tasks_expired {summary['tasks_expired']['mean']:.2f}  reward {summary['team_reward']['mean']:.1f}")

    test_dir = run_dir / (f"test_{cfg.n_agents}robots" if args.agents else "test")
    save_test_folder(test_dir, cfg, seeds, traces, trained, random_episodes,
                     args.deterministic)
    print(f"saved {test_dir}/: {len(seeds)} episodes x {cfg.max_steps} steps, {cfg.n_agents} robots")

    if frames:
        video = test_dir / "episode_0.mp4"
        write_mp4(frames, video)
        print(f"saved {video}")

    env.close()



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=40)
    p.add_argument("--agents", type=int, default=None, help="random demo: 15 if not set; with --checkpoint: play with this many robots")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--view", type=int, default=7, help="use odd number")

    p.add_argument("--team-weight", type=float, default=0.5)
    p.add_argument("--work-required", type=int, default=20)
    p.add_argument("--task-lifetime", type=int, default=80)
    p.add_argument("--max-task-size", type=int, default=5)
    p.add_argument("--crowd-sigma", type=float, default=5.0)

    p.add_argument("--render", default="none", choices=["none", "human", "mp4"])
    p.add_argument("--video-path", default="demo.mp4")

    p.add_argument("--checkpoint", default=None)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--deterministic", action="store_true", help="always take the most likely action")
    p.add_argument("--random-baseline", action="store_true", help="Play random baseline model [OLD VERSION]")
    p.add_argument("--include_heatmap", action="store_true", help="Include nav heatmap")
 

    args = p.parse_args()

    if args.checkpoint:
        test(args)
        return

    n_agents = args.agents or 15

    render_mode = {"none": None, "human": "human", "mp4": "rgb_array"}[args.render]

    env = RescueEnv(
        size=args.size,
        view=args.view,
        max_steps=args.steps,
        render_mode=render_mode,
        cell_px=VIDEO_CELL_PX,
        n_agents=n_agents,
        seed=args.seed,
        reward_mode="shared",
        team_weight=args.team_weight,
        work_required=args.work_required,
        task_lifetime=args.task_lifetime,
        max_task_size=args.max_task_size,
        crowd_sigma=args.crowd_sigma,
    )
    demo_title = f"random robots / {args.size}x{n_agents}"
    env.window_title = demo_title
    env.collect_navigation_metrics = True
    rng = np.random.default_rng(args.seed)
    env.reset(seed=args.seed)

    frames = [compose_frame(env, demo_title)] if args.render == "mp4" else []
    total = 0.0

    for _ in range(args.steps):

        actions = {a: random_policy(rng) for a in env.agents}
        _, rewards, _, _, _ = env.step(actions)
        total += next(iter(rewards.values()), 0.0)

        if args.render == "mp4":
            frames.append(compose_frame(env, demo_title))
 
    print(f"team reward over {args.steps} steps: {total:.1f}")
    print("\n--- Navigation Metrics ---")

    for metric, value in env.navigation_summary().items():
        print(f"{metric}: {value:.2f}")
    
    if args.include_heatmap: 
        plt.figure(figsize=(8, 6))
        plt.imshow(env.navigation_metrics.heatmap, cmap="hot")
        plt.colorbar(label="Robot occupancy count")
        plt.title("Robot Movement Heatmap")
        plt.xlabel("Grid Column")
        plt.ylabel("Grid Row")
        plt.tight_layout()
        plt.savefig("navigation_heatmap.png", dpi=300)
        plt.close()

        print("Heatmap saved to navigation_heatmap.png")

    if args.render == "mp4":
        write_mp4(frames, args.video_path)
        print(f"saved {args.video_path}")

    env.close()

if __name__ == "__main__":
    main()