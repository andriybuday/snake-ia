import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque, namedtuple
from typing import Tuple

# Environment constants
GRID_SIZE = 10
ACTIONS = ["turn_left", "go_straight", "turn_right"]
DIRECTIONS = [(0, -1), (1, 0), (0, 1), (-1, 0)]  # Up, Right, Down, Left

# Hyperparameters
GAMMA = 0.97
LR = 1e-3
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 5000
BATCH_SIZE = 128
TARGET_UPDATE = 500
MEMORY_SIZE = 10000
EPISODES = 500
MAX_STEPS = 200

# Transition tuple for replay memory
Transition = namedtuple("Transition", ("state", "action", "reward", "next_state", "done"))

# Snake environment
class SnakeEnv:
    def __init__(self):
        self.grid_size = GRID_SIZE
        self.reset()

    def reset(self):
        self.snake = [(5, 5)]
        self.direction = 1  # Start moving right
        self.food = self._place_food()
        self.done = False
        self.steps = 0
        return self._get_state()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        if action == 0:  # Turn left
            self.direction = (self.direction - 1) % 4
        elif action == 2:  # Turn right
            self.direction = (self.direction + 1) % 4

        # Move snake
        head = self.snake[0]
        dx, dy = DIRECTIONS[self.direction]
        new_head = (head[0] + dx, head[1] + dy)

        # Check for collisions
        if (
            new_head[0] < 0 or new_head[0] >= self.grid_size or
            new_head[1] < 0 or new_head[1] >= self.grid_size or
            new_head in self.snake
        ):
            self.done = True
            return self._get_state(), -10.0, True

        # Move snake
        self.snake.insert(0, new_head)
        reward = -0.01
        if new_head == self.food:
            reward = 1.0
            self.food = self._place_food()
        else:
            self.snake.pop()

        self.steps += 1
        if self.steps >= MAX_STEPS:
            self.done = True

        return self._get_state(), reward, self.done

    def render(self):
        grid = [["." for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        for x, y in self.snake:
            grid[x][y] = "O"
        grid[self.snake[0][0]][self.snake[0][1]] = "X"
        grid[self.food[0]][self.food[1]] = "*"
        print("\n".join("".join(row) for row in grid))
        print()

    def _place_food(self):
        while True:
            food = (random.randint(0, self.grid_size - 1), random.randint(0, self.grid_size - 1))
            if food not in self.snake:
                return food

    def _get_state(self):
        head = self.snake[0]
        dx_food = np.sign(self.food[0] - head[0])
        dy_food = np.sign(self.food[1] - head[1])
        danger_ahead = self._is_danger(DIRECTIONS[self.direction])
        danger_left = self._is_danger(DIRECTIONS[(self.direction - 1) % 4])
        danger_right = self._is_danger(DIRECTIONS[(self.direction + 1) % 4])
        return np.array([
            int(danger_ahead), int(danger_left), int(danger_right),
            dx_food, dy_food
        ], dtype=np.float32)

    def _is_danger(self, direction):
        head = self.snake[0]
        new_head = (head[0] + direction[0], head[1] + direction[1])
        return (
            new_head[0] < 0 or new_head[0] >= self.grid_size or
            new_head[1] < 0 or new_head[1] >= self.grid_size or
            new_head in self.snake
        )

# Deep Q-Network
class DQN(nn.Module):
    def __init__(self, input_size, output_size):
        super(DQN, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_size)
        )

    def forward(self, x):
        return self.fc(x)

# Replay memory
class ReplayMemory:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def push(self, *args):
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

# Training loop
def train():
    env = SnakeEnv()
    policy_net = DQN(5, 3)
    target_net = DQN(5, 3)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=LR)
    memory = ReplayMemory(MEMORY_SIZE)

    steps_done = 0
    epsilon = EPS_START
    best_score = -float("inf")
    scores = []

    for episode in range(EPISODES):
        state = env.reset()
        total_reward = 0

        for t in range(MAX_STEPS):
            # Epsilon-greedy action selection
            if random.random() < epsilon:
                action = random.randint(0, 2)
            else:
                with torch.no_grad():
                    action = policy_net(torch.tensor(state, dtype=torch.float32)).argmax().item()

            next_state, reward, done = env.step(action)
            memory.push(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward

            if done:
                break

            # Optimize the model
            if len(memory) >= BATCH_SIZE:
                transitions = memory.sample(BATCH_SIZE)
                batch = Transition(*zip(*transitions))

                state_batch = torch.tensor(batch.state, dtype=torch.float32)
                action_batch = torch.tensor(batch.action, dtype=torch.int64).unsqueeze(1)
                reward_batch = torch.tensor(batch.reward, dtype=torch.float32)
                next_state_batch = torch.tensor(batch.next_state, dtype=torch.float32)
                done_batch = torch.tensor(batch.done, dtype=torch.float32)

                q_values = policy_net(state_batch).gather(1, action_batch).squeeze()
                next_q_values = target_net(next_state_batch).max(1)[0]
                target_q_values = reward_batch + GAMMA * next_q_values * (1 - done_batch)

                loss = nn.MSELoss()(q_values, target_q_values)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # Update target network
            if steps_done % TARGET_UPDATE == 0:
                target_net.load_state_dict(policy_net.state_dict())

            steps_done += 1

        # Decay epsilon
        epsilon = max(EPS_END, EPS_START - steps_done / EPS_DECAY)
        scores.append(total_reward)

        # Track best model
        if total_reward > best_score:
            best_score = total_reward
            torch.save(policy_net.state_dict(), "snake_dqn.pth")

        # Print progress
        if episode % 10 == 0:
            avg_score = np.mean(scores[-50:])
            print(f"Episode {episode}, Score: {total_reward}, Avg Score: {avg_score:.2f}, Epsilon: {epsilon:.2f}")

# Play with the trained model
def play():
    env = SnakeEnv()
    policy_net = DQN(5, 3)
    policy_net.load_state_dict(torch.load("snake_dqn.pth"))
    policy_net.eval()

    state = env.reset()
    total_reward = 0
    while True:
        env.render()
        with torch.no_grad():
            action = policy_net(torch.tensor(state, dtype=torch.float32)).argmax().item()
        state, reward, done = env.step(action)
        total_reward += reward
        if done:
            print(f"Game Over! Total Reward: {total_reward}")
            break

if __name__ == "__main__":
    train()
    play()