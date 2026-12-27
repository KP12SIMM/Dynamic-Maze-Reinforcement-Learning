import random
import heapq
import time
from collections import defaultdict, deque

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import torch
import torch.nn as nn
import torch.optim as optim

# ==========================================
# CONFIGURATION
# ==========================================

SIZE = 7
EPISODES = 2000
MAX_STEPS = 100
TRAIN_MAZES = 10
TEST_MAZES = 30
OBSTACLES = 3
WALL_DENSITY = 0.20

ALPHA = 0.1
GAMMA = 0.99

EPSILON = 1.0
EPSILON_DECAY = 0.997
MIN_EPSILON = 0.05

BATCH_SIZE = 64
MEMORY_SIZE = 20000
TARGET_UPDATE = 100

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)

# Up, Down, Left, Right, Wait
ACTIONS = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (0, 0)
]

N_ACTIONS = len(ACTIONS)


class DynamicMaze:

    def __init__(self, size=SIZE,
                 obstacles=OBSTACLES, seed=42):

        self.size = size
        self.n_obstacles = obstacles
        self.rng = random.Random(seed)

        self.start = (0, 0)
        self.goal = (size - 1, size - 1)

        self.maze = self.generate_maze()
        self.reset()

    def valid(self, position):

        r, c = position

        return (
            0 <= r < self.size
            and 0 <= c < self.size
            and self.maze[r, c] == 0
        )

    def generate_maze(self):

        while True:

            maze = np.zeros(
                (self.size, self.size),
                dtype=np.int8
            )

            for r in range(self.size):
                for c in range(self.size):

                    if self.rng.random() < WALL_DENSITY:
                        maze[r, c] = 1

            maze[self.start] = 0
            maze[self.goal] = 0

            if self.is_solvable(maze):
                return maze

    def is_solvable(self, maze):

        queue = deque([self.start])
        visited = {self.start}

        while queue:

            r, c = queue.popleft()

            if (r, c) == self.goal:
                return True

            for dr, dc in ACTIONS[:4]:

                nr, nc = r + dr, c + dc

                if (
                    0 <= nr < self.size
                    and 0 <= nc < self.size
                    and maze[nr, nc] == 0
                    and (nr, nc) not in visited
                ):
                    visited.add((nr, nc))
                    queue.append((nr, nc))

        return False

    def reset(self):

        self.agent = self.start
        self.steps = 0
        self.collisions = 0

        free_cells = [
            (r, c)
            for r in range(self.size)
            for c in range(self.size)
            if self.maze[r, c] == 0
            and (r, c) not in [self.start, self.goal]
        ]

        self.obstacles = set(
            self.rng.sample(
                free_cells,
                min(self.n_obstacles, len(free_cells))
            )
        )

        return self.get_state()

    def move_obstacles(self):

        occupied = set(self.obstacles)

        for obstacle in sorted(self.obstacles):

            occupied.remove(obstacle)

            r, c = obstacle
            choices = [obstacle]

            for dr, dc in ACTIONS[:4]:

                candidate = (r + dr, c + dc)

                if (
                    self.valid(candidate)
                    and candidate not in occupied
                    and candidate != self.agent
                    and candidate != self.goal
                ):
                    choices.append(candidate)

            occupied.add(self.rng.choice(choices))

        self.obstacles = occupied

    def get_state(self):

        # Four observation channels:
        # 1. Walls
        # 2. Moving obstacles
        # 3. Agent position
        # 4. Goal position

        state = np.zeros(
            (4, self.size, self.size),
            dtype=np.float32
        )

        state[0] = self.maze

        for r, c in self.obstacles:
            state[1, r, c] = 1

        state[2, self.agent[0], self.agent[1]] = 1
        state[3, self.goal[0], self.goal[1]] = 1

        return state.flatten()

    def step(self, action):

        self.steps += 1

        r, c = self.agent
        dr, dc = ACTIONS[action]

        candidate = (r + dr, c + dc)

        reward = -1

        if not self.valid(candidate):

            reward = -10
            self.collisions += 1

        elif candidate in self.obstacles:

            reward = -10
            self.collisions += 1

        else:

            self.agent = candidate

        success = self.agent == self.goal

        if success:
            reward = 100
        else:
            self.move_obstacles()

        done = success or self.steps >= MAX_STEPS

        return self.get_state(), reward, done

    def snapshot(self):

        grid = self.maze.copy()

        for r, c in self.obstacles:
            grid[r, c] = 2

        grid[self.goal] = 3
        grid[self.agent] = 4

        return grid


class QLearningAgent:

    def __init__(self):

        self.q_table = defaultdict(
            lambda: np.zeros(N_ACTIONS)
        )

        self.epsilon = EPSILON

    def state_key(self, state):

        return state.astype(np.uint8).tobytes()

    def choose_action(self, state, training=True):

        key = self.state_key(state)

        if training and random.random() < self.epsilon:
            return random.randrange(N_ACTIONS)

        values = self.q_table.get(
            key, np.zeros(N_ACTIONS)
        )

        best_actions = np.flatnonzero(
            values == np.max(values)
        )

        return int(random.choice(best_actions))

    def learn(self, state, action,
              reward, next_state, done):

        key = self.state_key(state)
        next_key = self.state_key(next_state)

        current_q = self.q_table[key][action]

        if done:
            target = reward
        else:
            target = (
                reward
                + GAMMA * np.max(self.q_table[next_key])
            )

        self.q_table[key][action] += ALPHA * (
            target - current_q
        )

    def decay_epsilon(self):

        self.epsilon = max(
            MIN_EPSILON,
            self.epsilon * EPSILON_DECAY
        )


class SARSAAgent(QLearningAgent):

    def learn(self, state, action,
              reward, next_state, done,
              next_action=None):

        key = self.state_key(state)
        next_key = self.state_key(next_state)

        current_q = self.q_table[key][action]

        if done:

            target = reward

        else:

            target = (
                reward
                + GAMMA
                * self.q_table[next_key][next_action]
            )

        self.q_table[key][action] += ALPHA * (
            target - current_q
        )


class DQNNetwork(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, N_ACTIONS)
        )

    def forward(self, x):

        return self.network(x)


class DQNAgent:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        input_size = 4 * SIZE * SIZE

        self.model = DQNNetwork(
            input_size
        ).to(self.device)

        self.target_model = DQNNetwork(
            input_size
        ).to(self.device)

        self.target_model.load_state_dict(
            self.model.state_dict()
        )

        self.target_model.eval()

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=0.001
        )

        self.loss_function = nn.SmoothL1Loss()

        self.memory = deque(maxlen=MEMORY_SIZE)

        self.epsilon = EPSILON
        self.training_steps = 0

    def choose_action(self, state, training=True):

        if training and random.random() < self.epsilon:

            return random.randrange(N_ACTIONS)

        state_tensor = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        with torch.no_grad():

            q_values = self.model(state_tensor)

        return int(torch.argmax(q_values).item())

    def learn(self, state, action,
              reward, next_state, done):

        self.memory.append(
            (state, action, reward, next_state, done)
        )

        if len(self.memory) < BATCH_SIZE:
            return

        batch = random.sample(
            self.memory, BATCH_SIZE
        )

        states, actions, rewards, next_states, dones = (
            zip(*batch)
        )

        states = torch.as_tensor(
            np.array(states),
            dtype=torch.float32,
            device=self.device
        )

        next_states = torch.as_tensor(
            np.array(next_states),
            dtype=torch.float32,
            device=self.device
        )

        actions = torch.tensor(
            actions,
            dtype=torch.long,
            device=self.device
        ).unsqueeze(1)

        rewards = torch.tensor(
            rewards,
            dtype=torch.float32,
            device=self.device
        )

        dones = torch.tensor(
            dones,
            dtype=torch.float32,
            device=self.device
        )

        # Current Q-values
        current_q = self.model(states).gather(
            1, actions
        ).squeeze(1)

        # Target Q-values
        with torch.no_grad():

            next_q = self.target_model(
                next_states
            ).max(1).values

            target_q = (
                rewards
                + GAMMA * next_q * (1 - dones)
            )

        loss = self.loss_function(
            current_q, target_q
        )

        self.optimizer.zero_grad()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), 10
        )

        self.optimizer.step()

        self.training_steps += 1

        if self.training_steps % TARGET_UPDATE == 0:

            self.target_model.load_state_dict(
                self.model.state_dict()
            )

    def decay_epsilon(self):

        self.epsilon = max(
            MIN_EPSILON,
            self.epsilon * EPSILON_DECAY
        )

    def save(self, filename="dqn_model.pth"):

        torch.save(
            self.model.state_dict(),
            filename
        )


class AStarAgent:

    def heuristic(self, position, goal):

        return (
            abs(position[0] - goal[0])
            + abs(position[1] - goal[1])
        )

    def find_path(self, env):

        start = env.agent
        goal = env.goal

        open_list = []

        heapq.heappush(
            open_list,
            (self.heuristic(start, goal), 0, start)
        )

        came_from = {}
        g_score = {start: 0}

        while open_list:

            _, cost, current = heapq.heappop(
                open_list
            )

            if cost > g_score.get(current, float("inf")):
                continue

            if current == goal:

                path = [current]

                while current in came_from:

                    current = came_from[current]
                    path.append(current)

                return path[::-1]

            for dr, dc in ACTIONS[:4]:

                neighbor = (
                    current[0] + dr,
                    current[1] + dc
                )

                if not env.valid(neighbor):
                    continue

                if neighbor in env.obstacles:
                    continue

                tentative_g = cost + 1

                if tentative_g < g_score.get(
                    neighbor, float("inf")
                ):

                    came_from[neighbor] = current

                    g_score[neighbor] = tentative_g

                    f_score = (
                        tentative_g
                        + self.heuristic(neighbor, goal)
                    )

                    heapq.heappush(
                        open_list,
                        (f_score, tentative_g, neighbor)
                    )

        return []

    def choose_action(self, env):

        path = self.find_path(env)

        if len(path) < 2:

            # Wait if no available route
            return 4

        current = path[0]
        next_position = path[1]

        movement = (
            next_position[0] - current[0],
            next_position[1] - current[1]
        )

        return ACTIONS.index(movement)


def train_agent(agent, name, training_seeds):

    rewards_history = []
    steps_history = []
    success_history = []

    start_time = time.perf_counter()

    print(f"\nTraining {name}...")

    for episode in range(EPISODES):

        maze_seed = training_seeds[
            episode % len(training_seeds)
        ]

        env = DynamicMaze(seed=maze_seed)

        # Vary obstacle trajectories between episodes
        env.rng.seed(SEED + episode + 10000)

        state = env.reset()

        total_reward = 0
        done = False

        action = agent.choose_action(state)

        while not done:

            next_state, reward, done = env.step(
                action
            )

            if isinstance(agent, SARSAAgent):

                next_action = (
                    None if done
                    else agent.choose_action(next_state)
                )

                agent.learn(
                    state,
                    action,
                    reward,
                    next_state,
                    done,
                    next_action
                )

            else:

                agent.learn(
                    state,
                    action,
                    reward,
                    next_state,
                    done
                )

                next_action = (
                    None if done
                    else agent.choose_action(next_state)
                )

            state = next_state
            action = next_action

            total_reward += reward

        agent.decay_epsilon()

        rewards_history.append(total_reward)
        steps_history.append(env.steps)

        success_history.append(
            int(env.agent == env.goal)
        )

        if (episode + 1) % 100 == 0:

            average_reward = np.mean(
                rewards_history[-100:]
            )

            success_rate = np.mean(
                success_history[-100:]
            ) * 100

            print(
                f"{name} | "
                f"Episode {episode + 1}/{EPISODES} | "
                f"Reward: {average_reward:.2f} | "
                f"Success: {success_rate:.1f}% | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

    training_time = time.perf_counter() - start_time

    print(
        f"{name} training completed "
        f"in {training_time:.2f} seconds."
    )

    return {
        "rewards": rewards_history,
        "steps": steps_history,
        "success": success_history,
        "training_time": training_time
    }


def evaluate_agent(agent, name, test_seeds,
                   split="Unseen"):

    results = []

    print(f"\nTesting {name} on {split} mazes...")

    for trial, seed in enumerate(test_seeds):

        env = DynamicMaze(seed=seed)

        env.rng.seed(50000 + trial)

        state = env.reset()

        done = False
        total_reward = 0

        start_time = time.perf_counter()

        while not done:

            if isinstance(agent, AStarAgent):

                action = agent.choose_action(env)

            else:

                action = agent.choose_action(
                    state,
                    training=False
                )

            state, reward, done = env.step(action)

            total_reward += reward

        execution_time = (
            time.perf_counter() - start_time
        )

        success = int(env.agent == env.goal)

        results.append({
            "Algorithm": name,
            "Split": split,
            "Trial": trial + 1,
            "Maze_Seed": seed,
            "Success": success,
            "Steps": env.steps,
            "Reward": total_reward,
            "Collisions": env.collisions,
            "Execution_Time": execution_time
        })

    return results


def summarize_results(df):

    summary = df.groupby(
        ["Algorithm", "Split"]
    ).agg(

        Success_Rate=("Success", "mean"),

        Average_Steps=("Steps", "mean"),

        Average_Reward=("Reward", "mean"),

        Average_Collisions=("Collisions", "mean"),

        Average_Time=("Execution_Time", "mean")

    ).reset_index()

    summary["Success_Rate"] *= 100

    successful_steps = df[
        df["Success"] == 1
    ].groupby(
        ["Algorithm", "Split"]
    )["Steps"].mean().reset_index(
        name="Successful_Path_Length"
    )

    summary = summary.merge(
        successful_steps,
        on=["Algorithm", "Split"],
        how="left"
    )

    print("\n========== PERFORMANCE SUMMARY ==========")

    print(summary.round(3).to_string(index=False))

    summary.to_csv(
        "maze_summary.csv",
        index=False
    )
    return summary


def moving_average(values, window=50):

    window = min(window, len(values))

    return np.convolve(
        values,
        np.ones(window) / window,
        mode="valid"
    )


def plot_training(histories):

    metrics = [
        ("rewards", "Average Training Reward"),
        ("steps", "Average Episode Steps"),
        ("success", "Training Success Rate (%)")
    ]

    for metric, title in metrics:

        plt.figure(figsize=(10, 5))

        for name, history in histories.items():

            values = moving_average(
                history[metric]
            )

            if metric == "success":
                values = values * 100

            episodes = np.arange(
                len(history[metric]) - len(values) + 1,
                len(history[metric]) + 1
            )

            plt.plot(
                episodes,
                values,
                label=name
            )

        plt.title(title)
        plt.xlabel("Training Episode")
        plt.ylabel(title)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            f"training_{metric}.png",
            dpi=150
        )


def plot_comparison(summary):

    metrics = [
        ("Success_Rate", "Success Rate (%)"),
        ("Average_Steps", "Average Episode Steps"),
        ("Average_Reward", "Average Reward"),
        ("Average_Collisions", "Average Collisions"),
        ("Successful_Path_Length", "Successful Path Length"),
        ("Average_Time", "Execution Time (Seconds)")
    ]

    for metric, title in metrics:

        comparison = summary.pivot(
            index="Algorithm",
            columns="Split",
            values=metric
        )

        ax = comparison.plot(
            kind="bar",
            figsize=(9, 5),
            rot=0
        )

        ax.set_title(title)
        ax.set_ylabel(title)
        ax.set_xlabel("Algorithm")

        ax.grid(
            axis="y",
            alpha=0.3
        )

        plt.tight_layout()

        plt.savefig(
            f"comparison_{metric}.png",
            dpi=150
        )


def animate_agent(agent, name, seed=999):

    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    env = DynamicMaze(seed=seed)

    state = env.reset()

    frames = [env.snapshot()]
    rewards = [0]
    collisions = [0]

    done = False
    total_reward = 0

    while not done:

        if isinstance(agent, AStarAgent):

            action = agent.choose_action(env)

        else:

            action = agent.choose_action(
                state,
                training=False
            )

        state, reward, done = env.step(action)

        total_reward += reward

        frames.append(env.snapshot())
        rewards.append(total_reward)
        collisions.append(env.collisions)

    colors = [
        "white",       # Free cell
        "#263238",     # Wall
        "#ef4444",     # Moving obstacle
        "#22c55e",     # Goal
        "#2563eb"      # Agent
    ]

    cmap = ListedColormap(colors)

    fig, ax = plt.subplots(figsize=(7, 7))

    image = ax.imshow(
        frames[0],
        cmap=cmap,
        vmin=0,
        vmax=4
    )

    ax.set_xticks(
        np.arange(-0.5, SIZE, 1),
        minor=True
    )

    ax.set_yticks(
        np.arange(-0.5, SIZE, 1),
        minor=True
    )

    ax.grid(
        which="minor",
        color="gray",
        linewidth=1
    )

    ax.tick_params(
        which="both",
        bottom=False,
        left=False,
        labelbottom=False,
        labelleft=False
    )

    legend = [
        Patch(color=colors[1], label="Wall"),
        Patch(color=colors[2], label="Obstacle"),
        Patch(color=colors[3], label="Goal"),
        Patch(color=colors[4], label="Agent")
    ]

    ax.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=4
    )

    title = ax.set_title(name)

    def update(frame):

        image.set_data(frames[frame])

        message = (
            f"{name} | Step: {frame}\n"
            f"Reward: {rewards[frame]} | "
            f"Collisions: {collisions[frame]}"
        )

        if frame == len(frames) - 1:

            if env.agent == env.goal:
                message += "\nGoal Reached!"
            else:
                message += "\nGoal Not Reached"

        title.set_text(message)

        return image, title

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=300,
        repeat=False
    )

    plt.tight_layout()

    return animation


def main():

    print("=" * 60)
    print("DYNAMIC INTELLIGENT MAZE SOLVER")
    print("Q-Learning | SARSA | DQN | A*")
    print("=" * 60)

    # Generate separate maze layouts
    training_seeds = list(
        range(100, 100 + TRAIN_MAZES)
    )

    # Ensure unseen wall layouts differ from training layouts
    known_layouts = {
        DynamicMaze(seed=s).maze.tobytes()
        for s in training_seeds
    }

    unseen_seeds = []
    candidate_seed = 1000

    while len(unseen_seeds) < TEST_MAZES:

        layout = DynamicMaze(
            seed=candidate_seed
        ).maze.tobytes()

        if layout not in known_layouts:

            unseen_seeds.append(candidate_seed)
            known_layouts.add(layout)

        candidate_seed += 1

    seen_seeds = [
        training_seeds[i % len(training_seeds)]
        for i in range(TEST_MAZES)
    ]

    # Initialize algorithms
    q_agent = QLearningAgent()
    sarsa_agent = SARSAAgent()
    dqn_agent = DQNAgent()
    astar_agent = AStarAgent()

    agents = {
        "Q-Learning": q_agent,
        "SARSA": sarsa_agent,
        "DQN": dqn_agent,
        "A*": astar_agent
    }

    histories = {}

    # Train reinforcement learning agents
    for name, agent in agents.items():

        if name == "A*":
            continue

        random.seed(SEED)

        histories[name] = train_agent(
            agent,
            name,
            training_seeds
        )

    # Save trained DQN model
    dqn_agent.save()

    # Save training times
    training_times = pd.DataFrame([
        {
            "Algorithm": name,
            "Training_Time": history["training_time"]
        }
        for name, history in histories.items()
    ])

    training_times.to_csv(
        "training_times.csv",
        index=False
    )

    # Evaluate all algorithms
    all_results = []

    for name, agent in agents.items():

        random.seed(SEED)

        seen_results = evaluate_agent(
            agent,
            name,
            seen_seeds,
            split="Seen"
        )

        random.seed(SEED)

        unseen_results = evaluate_agent(
            agent,
            name,
            unseen_seeds,
            split="Unseen"
        )

        all_results.extend(seen_results)
        all_results.extend(unseen_results)

    # Convert results to DataFrame
    df = pd.DataFrame(all_results)

    # Save experimental results
    df.to_csv(
        "maze_results.csv",
        index=False
    )

    # Generate performance summary
    summary = summarize_results(df)

    # Generate graphs
    plot_training(histories)
    plot_comparison(summary)

    print("\nResults saved successfully.")

    # Animate each algorithm on the same unseen maze
    animations = []

    for name, agent in agents.items():

        animation = animate_agent(
            agent,
            name,
            seed=unseen_seeds[0]
        )

        animations.append(animation)

    plt.show()


if __name__ == "__main__":

    main()


EPISODES = 100
TRAIN_MAZES = 5
TEST_MAZES = 5
