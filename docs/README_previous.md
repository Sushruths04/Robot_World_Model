<p align="center"><img src="../docs/banner.svg" alt="Robot World Model" width="100%"></p>

<p align="center"><img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"> <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"></p>

## At a glance

```mermaid
flowchart LR
n0["Robot video and actions"] --> n1["Encode frames"]
n1["Encode frames"] --> n2["World model predicts next steps"]
n2["World model predicts next steps"] --> n3["Predicted rollout"]
classDef s fill:#eef2ff,stroke:#6366f1,stroke-width:2px,color:#111827
class n0,n1,n2,n3 s
```

**A world model for robot manipulation, trained on RoboChallenge Table30v2 tasks.**

## Contents

| Path | What |
|---|---|
| `robot_world_model/pipeline/` | training pipeline |
| `robot_world_model/checkpoints_v2/` | trained checkpoints |
| `robot_world_model/configs/` | task list, normalisation and results |

## Run

```bash
cd robot_world_model/pipeline
bash run.sh
```

---

The earlier, longer notes are kept in [docs/README_original.md](../docs/README_original.md).
