
# Dynamic Maze Solver Using Reinforcement Learning

## Project Overview

This project investigates the effectiveness of Reinforcement
Learning and traditional pathfinding algorithms in dynamic
maze environments.

The intelligent agent learns to navigate randomly generated
mazes while avoiding static walls and moving obstacles.

## Algorithms Implemented

- Q-Learning
- SARSA
- Deep Q-Network (DQN)
- A* Pathfinding

## Features

- Random maze generation
- Dynamic moving obstacles
- Custom reinforcement learning environment
- Epsilon-greedy exploration
- Experience replay
- DQN target network
- Animated maze visualization
- Seen and unseen maze evaluation
- Algorithm performance comparison
- CSV result export

## System Architecture

```mermaid
flowchart TD
    A[Maze Environment] --> B[State Observation]
    B --> C[Q-Learning]
    B --> D[SARSA]
    B --> E[DQN]
    B --> F[A*]
    C --> G[Action Selection]
    D --> G
    E --> G
    F --> G
    G --> H[Reward and Next State]
    H --> A
    H --> I[Performance Evaluation]
```

## Environment Configuration

| Parameter | Value |
|---|---|
| Maze Size | 7 x 7 |
| Moving Obstacles | 3 |
| Observation Channels | 4 |
| Input Features | 196 |
| Available Actions | 5 |
| Training Episodes | 2000 |
| Maximum Episode Steps | 100 |

## Reward Function

| Action | Reward |
|---|---:|
| Reach Goal | +100 |
| Hit Wall | -10 |
| Hit Obstacle | -10 |
| Valid Movement | -1 |
| Wait | -1 |

## DQN Architecture

- Input Layer: 196 features
- Hidden Layer 1: 128 neurons, ReLU
- Hidden Layer 2: 128 neurons, ReLU
- Output Layer: 5 Q-values
- Optimizer: Adam
- Loss Function: Smooth L1 Loss
- Replay Buffer: 20,000
- Batch Size: 64

## Technologies Used

- Python
- NumPy
- PyTorch
- Pandas
- Matplotlib
- Reinforcement Learning
- Deep Learning

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Dynamic-Maze-Reinforcement-Learning.git
```

Navigate to the project directory:

```bash
cd Dynamic-Maze-Reinforcement-Learning
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

```bash
python dynamic_maze.py
```

## Evaluation Metrics

- Success rate
- Average navigation steps
- Cumulative reward
- Number of collisions
- Training time
- Execution time
- Generalization to unseen maze layouts

## Experimental Results

Experimental results are generated after training
and evaluating the algorithms.

## Research Question

How effectively can reinforcement learning algorithms
adapt to dynamic obstacles and unseen maze environments
compared with traditional A* pathfinding?

## Limitations

- Large state spaces for tabular reinforcement learning
- DQN requires extensive training
- Fixed maze size during each DQN training run
- Moving obstacles cannot enter the agent's occupied cell
- Optimal navigation is not guaranteed

## Future Improvements

- Double DQN
- Dueling DQN
- CNN-DQN
- Prioritized Experience Replay
- Multi-Agent Reinforcement Learning
- Interactive Streamlit Dashboard
- Statistical Significance Testing

## Author

Krupal Patel

Artificial Intelligence and Machine Learning Project
