"""
Convert one task's raw Table30v2 data → training format.
Run with: python scripts/convert_task.py <task_name>
"""

import json
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import sys


def parse_state(rec: dict) -> list:
    """Extract 14-dim state vector from record."""
    joints = rec.get("joint_positions", rec.get("joints", [0.0] * 6))
    ee = rec.get("end_effector_pose", rec.get("ee_pose", [0.0] * 7))
    gripper = [rec.get("gripper_width", rec.get("gripper", 0.0))]
    state = (list(joints) + list(ee) + list(gripper))[:14]
    while len(state) < 14:
        state.append(0.0)
    return state


def compute_action(state_t: list, state_t1: list) -> list:
    """Compute 8-dim delta action from consecutive states."""
    delta_ee = [state_t1[i] - state_t[i] for i in range(6, 13)]
    delta_grip = [state_t1[13] - state_t[13]]
    return delta_ee + delta_grip


def convert_task(
    raw_dir: str,
    task_name: str,
    task_id: int,
    task_instruction: str,
    output_dir: str,
    max_episodes: int = 80,
):
    raw_path = Path(raw_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    episode_dirs = sorted([
        d for d in (raw_path / "data").glob("episode_*") 
        if d.is_dir()
    ][:max_episodes])

    if not episode_dirs:
        print(f"WARNING: No episodes found in {raw_dir}")
        task_desc_file = raw_path / "task_desc.json"
        if task_desc_file.exists():
            with open(task_desc_file) as f:
                task_info = json.load(f)
            task_instruction = task_info.get("prompt", task_name)
        return 0

    all_samples = []
    skipped = 0

    for ep_dir in tqdm(episode_dirs, desc=f"Converting {task_name}"):
        # Try different state file names
        state_file = None
        for fname in ["states/states.jsonl", "states/left_states.jsonl", "states/right_states.jsonl"]:
            sf = ep_dir / fname
            if sf.exists():
                state_file = sf
                break
        
        if state_file is None:
            skipped += 1
            continue

        frames = []
        with open(state_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        frames.append(json.loads(line))
                    except:
                        pass

        if len(frames) < 5:
            skipped += 1
            continue

        states = [parse_state(r) for r in frames]

        for t in range(len(states) - 1):
            action = compute_action(states[t], states[t + 1])
            all_samples.append({
                "task_id": task_id,
                "task_name": task_name,
                "instruction": task_instruction,
                "episode_id": ep_dir.name,
                "timestep": t,
                "state": states[t],
                "action": action,
                "next_state": states[t + 1],
            })

    out_file = out_path / f"{task_name}.jsonl"
    with open(out_file, "w") as f:
        for s in all_samples:
            f.write(json.dumps(s) + "\n")

    meta = {
        "task_name": task_name,
        "task_id": task_id,
        "instruction": task_instruction,
        "num_episodes": len(episode_dirs) - skipped,
        "num_samples": len(all_samples),
        "skipped_episodes": skipped,
    }
    with open(out_path / f"{task_name}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  {task_name}: {len(all_samples)} samples from {len(episode_dirs)-skipped} episodes")
    return len(all_samples)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default=None)
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--raw-dir", default=None)
    parser.add_argument("--output-dir", default="/teamspace/studios/this_studio/robot_world_model/data/converted")
    parser.add_argument("--max-episodes", type=int, default=80)
    args = parser.parse_args()

    if args.task is None:
        task_list_file = "/teamspace/studios/this_studio/robot_world_model/configs/task_list.json"
        if Path(task_list_file).exists():
            with open(task_list_file) as f:
                tasks = json.load(f)
            args.task = tasks[args.task_id]
        else:
            print("No task specified")
            sys.exit(1)

    if args.raw_dir is None:
        args.raw_dir = f"/teamspace/studios/this_studio/robot_world_model/task_data_tmp/{args.task}"

    task_list_file = "/teamspace/studios/this_studio/robot_world_model/configs/task_list.json"
    if Path(task_list_file).exists():
        with open(task_list_file) as f:
            tasks = json.load(f)
        task_idx = tasks.index(args.task) if args.task in tasks else args.task_id
    else:
        task_idx = args.task_id

    print(f"Converting task {args.task} (id={task_idx})...")
    convert_task(
        raw_dir=args.raw_dir,
        task_name=args.task,
        task_id=task_idx,
        task_instruction=f"Execute task: {args.task}",
        output_dir=args.output_dir,
        max_episodes=args.max_episodes,
    )