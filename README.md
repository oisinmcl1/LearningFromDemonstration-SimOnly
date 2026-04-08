# Supervised Learning Control System for Robotic Pick-and-Place (Simulation & Training)

**CT413 Final Year Project — University of Galway, 4BCT**

> **Note:** This repository currently contains the simulation environments, data generation, and model training components of the project. The physical hardware implementation (Dobot MG400 & Raspberry Pi integration) is not included in this initial release, but the full project will be released in the future.

A neural network trained on synthetic data controls a robotic arm to perform pick-and-place tasks. The system learns optimal gripper behaviour from 10,000 state-action pairs generated via rule-based logic, then executes in simulation (CoppeliaSim).

---

## How It Works

The core idea is simple: instead of using reinforcement learning (which needs thousands of trials and high compute), we encode domain knowledge about optimal pick-and-place behaviour into a rule-based decision function, generate a large synthetic dataset from it, and train a neural network to generalise that behaviour.

**State representation** — an 8D vector captures everything the model needs:

```
[object_x, object_y, gripper_x, gripper_y, gripper_z, gripper_open, goal_x, goal_y]
```

**Action space** — 8 discrete actions: move left/right/forward/backward, move up/down, gripper open/close.

At each timestep, the model reads the current state, predicts the best action, and the simulated robot executes it. This loops until the object reaches the goal.

---

## Architecture

```text
interface.py  (model inference + action loop, robot-agnostic)
    └── sim_robot.py     (SimRobot — CoppeliaSim IRB 140 via ZMQ)
```

`interface.py` orchestrates the main action loop. It is designed to be robot-agnostic, currently interfacing with `sim_robot.py` to control the IRB 140 robot within CoppeliaSim. 

---

## Features

- **Single-object pick-and-place** — navigate to object, grasp, transport to goal, release.
- **Multi-object sequencing** — greedy nearest-first selection, same trained model, no retraining needed.
- **Voice control** — natural language commands via Google Speech API + Gemini LLM for intent parsing (e.g. "pick up the red block and put it on the blue marker", "sort the blocks by colour").
- **Sim-ready** — fully validated in CoppeliaSim using custom `.ttt` scenes.

---

## Results

| Mode | Success Rate | Mean Steps | Details |
|------|-------------|------------|---------|
| Sim — single object | 100% (5/5) | 12.8 | Fixed positions |
| Sim — multi-object | 100% (5/5) | 25.0 | 3 objects, nearest-first |

---

## Project Structure

```text
├── generate_dataset.py         # Synthetic training data generator (10k samples)
├── train_model.py              # PyTorch NN training with early stopping
├── interface.py                # Main inference loop 
├── sim_robot.py                # CoppeliaSim IRB 140 controller
├── voice_controller.py         # Voice/LLM command interface
├── coppelia_setup.py           # CoppeliaSim exploration/calibration script
│
├── trained_model.pth           # Saved PyTorch model weights
├── model_config.json           # Model architecture config (hidden sizes, dropout)
├── scaler.save                 # Fitted StandardScaler for inference
├── state_action_dataset.csv    # Generated training dataset
│
├── irb140_pick_place.ttt       # CoppeliaSim scene (single object)
├── irb140_pick_place_multi.ttt # CoppeliaSim scene (multi-object)
└── requirements.txt            # Python dependencies
```

---

## Neural Network

| Parameter | Value |
|-----------|-------|
| Architecture | 8 → 128 → 64 → 8 |
| Activation | ReLU (hidden), Softmax (output via cross-entropy) |
| Optimizer | Adam, lr=0.001 |
| Loss | Cross-entropy with inverse-frequency class weights |
| Dropout | 0.2 |
| Early stopping | Patience 20 epochs |
| Train/test split | 80/20, stratified |

Input features are scaled with `StandardScaler` on non-binary columns only (positions). Binary features (`gripper_z`, `gripper_open`) are left as-is.

---

## Dataset Generation

The synthetic dataset uses a three-part sampling strategy to ensure balanced coverage:

- **40% targeted** — states engineered to produce each of the 8 actions equally.
- **40% random** — uniformly random states for natural variation.
- **20% edge cases** — boundary conditions, threshold distances, overlapping positions.

Each state is labelled by a deterministic decision function that implements the optimal pick-and-place logic across four cases: searching for object, grasping, carrying to goal, and releasing.

---

## Getting Started

### Prerequisites

- Python 3.10+
- CoppeliaSim (for simulation) with ZMQ Remote API enabled.

### Installation

Install the required Python packages:

```bash
pip install -r requirements.txt
```

*(This includes `torch`, `numpy`, `pandas`, `scikit-learn`, `joblib`, and `coppeliasim-zmqremoteapi-client`)*

### Generate Dataset & Train

If you want to train the model from scratch instead of using the provided `trained_model.pth`:

```bash
python generate_dataset.py    # produces state_action_dataset.csv
python train_model.py         # produces trained_model.pth, scaler.save, model_config.json
```

### Run in Simulation

1. Open **CoppeliaSim**.
2. Load either `irb140_pick_place.ttt` (single object) or `irb140_pick_place_multi.ttt` (multi-object).
3. Start the simulation play button in CoppeliaSim.
4. Run the inference script:

```bash
python interface.py
```

### Voice Control

To use the LLM-powered voice commands (requires relevant API keys to be configured depending on your setup):

```bash
python voice_controller.py
```

---

## Key Design Decisions

- **Supervised over reinforcement learning** — the pick-and-place task has an obvious optimal strategy, so encoding it as training data is more data-efficient than RL.
- **Discrete action space** — simplifies the learning problem from continuous motor commands to 8 categorical choices. Slightly slower execution but more reliable and predictable.
- **Auto-lift after grasp** — when the model closes the gripper, `interface.py` automatically lifts the arm. This prevents the model from seeing "closed + down" (which is typically mapped to "open gripper"), avoiding premature release.
- **Calibration-based IK in simulation** — the IRB 140 in CoppeliaSim uses a joint sweep at startup to build a lookup table mapping (r, z) → (j2, j3), rather than complex analytical IK. This ensures stable and predictable kinematics in the simulation boundary.

---

## Author

**Oisin Mc Laughlin** — 22441106, 4BCT, University of Galway

Supervised by **Karl Mason**
