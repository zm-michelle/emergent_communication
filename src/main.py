
import argparse
import numpy as np
from src.environment.env import N_MOVES, N_SPECIAL, RescueEnv

def random_policy(rng, p_move=0.7):
    """Move randomly most of the time, otherwise do a random special action."""
    if rng.random() < p_move:
        return int(rng.integers(N_MOVES))
    return N_MOVES + int(rng.integers(N_SPECIAL))



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=40)
    p.add_argument("--agents", type=int, default=15)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--view", type=int, default=7, help="odd number, agent sits in the center")
    p.add_argument("--gif", type=str, default=None, help="save frames to this GIF instead of a window")
    p.add_argument("--reward-mode", default="shared", choices=["shared", "individual", "mixed"])
    p.add_argument("--team-weight", type=float, default=0.5)
    p.add_argument("--work-required", type=int, default=20)
    p.add_argument("--task-lifetime", type=int, default=80)
    p.add_argument("--max-task-size", type=int, default=5)
    p.add_argument("--crowd-sigma", type=float, default=5.0)

    p.add_argument("--render", default="none", choices=["none", "human", "gif"],
                   help="none = no drawing (fastest), human = live window, gif = save a file")
    p.add_argument("--gif-path", default="demo.gif")
    args = p.parse_args()

    render_mode = {"none": None, "human": "human", "gif": "rgb_array"}[args.render]

    env = RescueEnv(
        size=args.size,
        view=args.view,
        max_steps=args.steps,
        render_mode=render_mode,
        n_agents=args.agents,
        seed=args.seed,
        reward_mode=args.reward_mode,
        team_weight=args.team_weight,
        work_required=args.work_required,
        task_lifetime=args.task_lifetime,
        max_task_size=args.max_task_size,
        crowd_sigma=args.crowd_sigma,
    )
    rng = np.random.default_rng(args.seed)
    env.reset(seed=args.seed)

    frames = [env.render()] if args.gif else []
    total = 0.0
    for _ in range(args.steps):
        actions = {a: random_policy(rng) for a in env.agents}
        _, rewards, _, _, _ = env.step(actions)
        total += next(iter(rewards.values()), 0.0)
        if args.render == "gif":
            frames.append(env.render())
 
    print(f"team reward over {args.steps} steps: {total:.1f}")
    print("\n--- Navigation Metrics ---")
    for metric, value in env.navigation_summary().items():
        print(f"{metric}: {value:.2f}")
    import matplotlib.pyplot as plt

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

    if args.render == "gif":
        from PIL import Image
        imgs = [Image.fromarray(f) for f in frames]
        imgs[0].save(args.gif_path, save_all=True, append_images=imgs[1:], duration=100, loop=0)
        print(f"saved {args.gif_path}")
    env.close()

if __name__ == "__main__":
    main()