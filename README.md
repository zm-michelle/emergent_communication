# Emergent Communication in Multi-Robot Systems

CSCI-B 490: Robotics Algorithms  
Indiana University Bloomington | Fall 2026

## Overview

This project investigates whether communication improves coordination between robots completing cooperative tasks in a simulated grid environment. We use Multi-Agent Proximal Policy Optimization (MAPPO) to compare three different policies:

- **Reactive:** Selects actions based on current observations.
- **Recurrent:** Maintains a hidden state to retain information from previous steps.
- **Communication:** Exchanges hidden states with nearby robots to improve coordination.

The project also includes a random-policy navigation baseline to evaluate robot movement, task encounters, and map coverage.

## Software Version

Fall 2026 Final Project Submission

The project uses the following software and libraries:

- Python 3
- PyTorch
- NumPy
- PettingZoo
- Gymnasium
- Matplotlib
- Pillow
- FFmpeg (optional for video export)

Pretrained model evaluation has been tested on macOS.

## Installation

Clone the repository:

```bash
git clone https://github.com/zm-michelle/emergent_communication.git
cd emergent_communication
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Install PyTorch:

```bash
python -m pip install torch
```

## Running the Program

The repository contains pretrained models in the `saved_models` directory.

Run the following commands from the root directory of the project.

### Communication Policy

```bash
python -m src.main --checkpoint saved_models/20x20_L2/comm_s1 --episodes 2 --render human
```

### Recurrent Policy

```bash
python -m src.main --checkpoint saved_models/20x20_L2/recurrent_s1 --episodes 2 --render human
```

### Reactive Policy

```bash
python -m src.main --checkpoint saved_models/20x20_L2/reactive_s1 --episodes 2 --render human
```

The simulation displays robot movement and cooperative task completion. The terminal outputs the number of completed tasks, expired tasks, and total rewards.

## Configuration

Each saved model contains a `config.json` file that stores its training and environment settings.

The commands above evaluate models on a 20 x 20 map with level-2 cooperative tasks. Other pretrained models can be evaluated by changing the checkpoint directory.

| Argument | Description |
| --- | --- |
| `--checkpoint` | Path to the saved model |
| `--episodes` | Number of evaluation episodes |
| `--render human` | Displays the simulation live |
| `--render none` | Runs without visualization |
| `--render mp4` | Exports the simulation as a video |
| `--deterministic` | Selects the most likely action |

Video export requires FFmpeg.

## Random-Policy Navigation Baseline

The random-policy baseline evaluates robot navigation without using a trained model.

```bash
python -m src.main --size 40 --agents 15 --steps 200 --seed 0 --render none --include_heatmap
```

The program calculates navigation metrics and generates a heatmap showing robot movement throughout the environment.

The map size, number of robots, episode length, and random seed can be modified using the command-line arguments.

## Training

Training new models requires more computing resources than evaluating pretrained models.

To view the available training options, run:

```bash
python -m src.training.train --help
```

## Repository Structure

| Directory or File | Description |
| --- | --- |
| `src/environment/` | Simulation environment, robot movement, tasks, and navigation metrics |
| `src/models/` | Neural network architectures |
| `src/agents/` | MAPPO implementation |
| `src/training/` | Model training and configuration |
| `src/main.py` | Main simulation and evaluation program |
| `saved_models/` | Pretrained models and configurations |
| `navigation_results/` | Navigation baseline results |
| `requirements.txt` | Required Python dependencies |

## Contact Information

For questions regarding this project, contact the project contributors through GitHub:

- gcshelto@iu.edu
- mbenites@iu.edu
- cynlwu@iu.edu

## Licensing

No formal software license has been assigned to this project. Contact the project authors before redistributing or reusing the source code.

## Acknowledgements

This project was developed as part of CSCI-B 490: Robotics Algorithms at Indiana University Bloomington.

We acknowledge the open-source libraries used throughout the development of this project, including PyTorch, NumPy, PettingZoo, Gymnasium, and Matplotlib.
