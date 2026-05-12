"""
Download ONE task at a time from Table30v2.
Handles both regular folders and tar.split files.
Run with: python scripts/download_task.py <task_name>
"""

import sys
import os
import shutil
import subprocess
from huggingface_hub import snapshot_download, hf_hub_download
from pathlib import Path

TASK_DATA_DIR = Path("/teamspace/studios/this_studio/robot_world_model/task_data_tmp")


def download_with_tar_splits(task_name: str) -> str:
    """Handle tasks stored as split tar files."""
    out_dir = TASK_DATA_DIR / task_name
    if out_dir.exists():
        print(f"Already exists: {task_name}")
        return str(out_dir)

    TASK_DATA_DIR.mkdir(exist_ok=True)
    out_dir.mkdir(exist_ok=True)

    print(f"Downloading tar splits for: {task_name}")

    try:
        part = 0
        while True:
            try:
                filename = f"{task_name}.tar.part-{part:04d}"
                filepath = hf_hub_download(
                    repo_id="RoboChallenge/Table30v2",
                    filename=filename,
                    repo_type="dataset",
                    local_dir=str(out_dir)
                )
                print(f"  Downloaded: {filename}")
                part += 1
            except Exception:
                break

        if part == 0:
            print(f"No tar splits found for {task_name}")
            return None

        print(f"Merging {part} tar parts...")
        
        with open(out_dir / f"{task_name}.tar", 'wb') as outfile:
            for i in range(part):
                part_file = out_dir / f"{task_name}.tar.part-{i:04d}"
                with open(part_file, 'rb') as infile:
                    while True:
                        chunk = infile.read(1024 * 1024)  # 1MB chunks
                        if not chunk:
                            break
                        outfile.write(chunk)
                part_file.unlink()
                print(f"  Merged part {i+1}/{part}")

        print(f"Extracting tar...")
        subprocess.run(['tar', '-xf', str(out_dir / f"{task_name}.tar"), '-C', str(out_dir)], check=True)
        (out_dir / f"{task_name}.tar").unlink()

        inner_dir = out_dir / task_name
        if inner_dir.exists():
            for item in inner_dir.iterdir():
                item.rename(out_dir / item.name)
            inner_dir.rmdir()

        total = sum(f.stat().st_size for f in out_dir.rglob('*') if f.is_file())
        print(f"Downloaded: {total/1e9:.2f} GB")

    except Exception as e:
        print(f"Error: {e}")
        return None


def download_task(task_name: str, max_episodes: int = 80):
    """
    Download a single task from Table30v2.
    Handles both regular task folders and split tar files.
    """
    out_dir = TASK_DATA_DIR / task_name
    if out_dir.exists():
        print(f"Already exists: {task_name} — skipping download")
        return str(out_dir)

    print(f"Downloading: {task_name} (max {max_episodes} episodes)")
    TASK_DATA_DIR.mkdir(exist_ok=True)

    try:
        snapshot_download(
            repo_id="RoboChallenge/Table30v2",
            repo_type="dataset",
            local_dir=str(out_dir),
            allow_patterns=[
                f"*{task_name}*/data/episode_*",
                f"*{task_name}*/task_desc.json",
                f"*{task_name}*/task_info.json",
                f"*{task_name}*/meta/*",
            ],
        )
    except Exception as e:
        print(f"Try tar.split method: {e}")
        return download_with_tar_splits(task_name)

    total = sum(f.stat().st_size for f in out_dir.rglob('*') if f.is_file())
    if total == 0:
        print("No files downloaded, trying tar.split method")
        return download_with_tar_splits(task_name)

    print(f"Downloaded: {total/1e9:.2f} GB")
    return str(out_dir)


def delete_task_data(task_name: str):
    """Call this AFTER training is done for this task."""
    task_dir = TASK_DATA_DIR / task_name
    if task_dir.exists():
        shutil.rmtree(task_dir)
        print(f"Deleted raw data: {task_name}")


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "turn_on_the_light_switch"
    download_task(task)