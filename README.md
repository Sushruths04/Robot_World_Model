<img src="docs/media/header.webp" width="100%" alt="Robot World Model. Can a robot predict what happens next?">

**Before you reach for a cup, you already know roughly what will happen.** This project tries to give a robot that same guess: from what it sees and does now, predict the next moment.

## How it works

<img src="docs/media/how-it-works.webp" width="100%" alt="1. Collect: Recordings of real robot tasks from Table30v2. 2. Learn motion: A model predicts the next robot state. 3. Learn images: A second model compresses camera pictures. 4. Predict: Together they guess what comes next.">

## Where it stands

| Part | Status |
|---|---|
| Predicting motion | Trained |
| Compressing camera images | Trained |
| Both together | Partly trained. The run stopped at a time limit. Predicted gripper position is about 3 cm off on validation data. |
| Adapters for single tasks | 7 of 30 trained, such as hanging a cup and packing items |

Numbers: [training results](robot_world_model/configs/training_results.json) · [status report](COMPLETE_PIPELINE_STATUS.md)

## Run it

```bash
git clone https://github.com/Sushruths04/Robot_World_Model.git
cd Robot_World_Model/robot_world_model/pipeline
bash run.sh
```

Data: RoboChallenge Table30v2, downloaded by the scripts. Expect 1 to 3 GB per task.

<sub><a href="docs/README_previous.md">Earlier version of this page</a></sub>
