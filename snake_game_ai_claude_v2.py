import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque, namedtuple
import time
from typing import List, Tuple

# Set seeds for reproducibility
SEED = 42
for seed_fn in [random.seed, np.random.seed, torch.manual_seed]:
    seed_fn(SEED)

# Environment constants
GRID_SIZE = 10
DIRECTIONS = [(0, 1), (1, 0), (0, -1), (-1, 0)]  # Right, Down, Left, Up

# Training hyperparameters
EPISODES = 500
MAX_STEPS = 200
MEMORY_SIZE = 50000
BATCH_SIZE = 128
GAMMA = 0.97
N_STEP = 3
LR = 1e-3
TARGET_UPDATE = 1000

# Exploration settings
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 5000

# PER parameters
PER_ALPHA = 0.6
PER_BETA_START = 0.4
PER_BETA_FRAMES = EPISODES * MAX_STEPS

Experience = namedtuple('Experience', ('state', 'action', 'reward', 'next_state', 'done'))

class PrioritizedReplay:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.memory = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.n_step_buffer = deque(maxlen=N_STEP)
        
    def get_n_step_info(self) -> Tuple[float, np.ndarray, bool]:
        reward = 0
        for idx, exp in enumerate(self.n_step_buffer):
            reward += GAMMA**idx * exp.reward
            if exp.done:
                return reward, exp.next_state, True
        last_exp = self.n_step_buffer[-1]
        return reward, last_exp.next_state, False
    
    def push(self, state: np.ndarray, action: int, reward: float, 
             next_state: np.ndarray, done: bool) -> None:
        self.n_step_buffer.append(Experience(state, action, reward, next_state, done))
        
        if len(self.n_step_buffer) < N_STEP and not done:
            return
            
        reward, next_state, done = self.get_n_step_info()
        state, action = self.n_step_buffer[0].state, self.n_step_buffer[0].action
        
        max_priority = self.priorities.max() if self.memory else 1.0
        
        if len(self.memory) < self.capacity:
            self.memory.append(Experience(state, action, reward, next_state, done))
        else:
            self.memory[self.position] = Experience(state, action, reward, next_state, done)
        
        self.priorities[self.position] = max_priority
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int, beta: float) -> Tuple[List[Experience], np.ndarray, np.ndarray]:
        if len(self.memory) < batch_size:
            return None, None, None
            
        priorities = self.priorities[:len(self.memory)]
        probs = priorities ** PER_ALPHA
        probs /= probs.sum()
        
        indices = np.random.choice(len(self.memory), batch_size, p=probs)
        samples = [self.memory[idx] for idx in indices]
        
        total = len(self.memory)
        weights = (total * probs[indices]) ** (-beta)
        weights /= weights.max()
        
        return samples, indices, weights
    
    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        self.priorities[indices] = priorities
    
    def __len__(self) -> int:
        return len(self.memory)

class DuelingDQN(nn.Module):
    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        self.feature_layer = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        
        self.value_stream = nn.Linear(64, 1)
        self.advantage_stream = nn.Linear(64, output_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        features = self.feature_layer(x)
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        
        # Ensure proper broadcasting for both single samples and batches
        if x.dim() == 2:
            return values + (advantages - advantages.mean(dim=1, keepdim=True))
        else:
            return values + (advantages - advantages.mean())

class SnakeEnv:
    def __init__(self):
        self.reset()
    
    def reset(self) -> np.ndarray:
        self.snake = [(GRID_SIZE//2, GRID_SIZE//2)]
        self.direction = 0  # Start moving right
        self.food = self._place_food()
        self.steps_without_food = 0
        self.prev_distance = self._get_food_distance()
        return self._get_state()
    
    def _get_food_distance(self) -> float:
        head_x, head_y = self.snake[0]
        food_x, food_y = self.food
        return abs(head_x - food_x) + abs(head_y - food_y)
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        # Update direction (0=left, 1=straight, 2=right)
        self.direction = (self.direction + (action - 1)) % 4
        
        # Move snake
        head_x, head_y = self.snake[0]
        dx, dy = DIRECTIONS[self.direction]
        new_head = (head_x + dx, head_y + dy)
        
        # Check collision
        if self._is_collision(new_head):
            return self._get_state(), -10.0, True
        
        self.snake.insert(0, new_head)
        reward = -0.01  # Time penalty
        
        # Distance-based reward
        current_distance = self._get_food_distance()
        reward += 0.01 * (self.prev_distance - current_distance)
        self.prev_distance = current_distance
        
        # Food reward
        if new_head == self.food:
            reward += 1.0
            self.food = self._place_food()
            self.steps_without_food = 0
        else:
            self.snake.pop()
            self.steps_without_food += 1
        
        # Check starvation
        if self.steps_without_food >= 100 + 2 * len(self.snake):
            return self._get_state(), reward, True
        
        return self._get_state(), reward, False
    
    def _is_collision(self, pos: Tuple[int, int]) -> bool:
        x, y = pos
        return (x < 0 or x >= GRID_SIZE or 
                y < 0 or y >= GRID_SIZE or 
                pos in self.snake)
    
    def _place_food(self) -> Tuple[int, int]:
        while True:
            food = (random.randint(0, GRID_SIZE-1), 
                   random.randint(0, GRID_SIZE-1))
            if food not in self.snake:
                return food
    
    def _get_state(self) -> np.ndarray:
        head_x, head_y = self.snake[0]
        
        # One-hot direction
        direction_state = [0] * 4
        direction_state[self.direction] = 1
        
        # Danger flags
        danger_straight = self._is_collision(
            (head_x + DIRECTIONS[self.direction][0],
             head_y + DIRECTIONS[self.direction][1]))
        danger_right = self._is_collision(
            (head_x + DIRECTIONS[(self.direction + 1) % 4][0],
             head_y + DIRECTIONS[(self.direction + 1) % 4][1]))
        danger_left = self._is_collision(
            (head_x + DIRECTIONS[(self.direction - 1) % 4][0],
             head_y + DIRECTIONS[(self.direction - 1) % 4][1]))
        
        # Normalized food direction
        food_x, food_y = self.food
        food_dx = (food_x - head_x) / GRID_SIZE
        food_dy = (food_y - head_y) / GRID_SIZE
        
        return np.array(direction_state + [danger_straight, danger_right, danger_left,
                                         food_dx, food_dy])
    
    def render(self):
        os.system('clear')  # Use 'cls' on Windows
        grid = [['.'] * GRID_SIZE for _ in range(GRID_SIZE)]
        for x, y in self.snake[1:]:
            grid[x][y] = 'O'
        x, y = self.snake[0]
        grid[x][y] = 'X'
        fx, fy = self.food
        grid[fx][fy] = '*'
        print('\n'.join(''.join(row) for row in grid))
        print(f'Length: {len(self.snake)}  Steps without food: {self.steps_without_food}')
        time.sleep(0.1)

def train():
    env = SnakeEnv()
    state_size = len(env.reset())
    n_actions = 3
    
    policy_net = DuelingDQN(state_size, n_actions)
    target_net = DuelingDQN(state_size, n_actions)
    target_net.load_state_dict(policy_net.state_dict())
    
    optimizer = optim.Adam(policy_net.parameters(), lr=LR)
    memory = PrioritizedReplay(MEMORY_SIZE)
    
    scores = []
    losses = []
    epsilon = EPS_START
    steps_done = 0
    best_score = float('-inf')
    
    for episode in range(EPISODES):
        state = env.reset()
        total_reward = 0
        episode_loss = 0
        
        for t in range(MAX_STEPS):
            # Epsilon-greedy action selection
            if random.random() < epsilon:
                action = random.randint(0, 2)
            else:
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(state)
                    q_values = policy_net(state_tensor)
                    action = q_values.squeeze(0).argmax().item()
            
            next_state, reward, done = env.step(action)
            total_reward += reward
            
            memory.push(state, action, reward, next_state, done)
            state = next_state
            
            if len(memory) >= BATCH_SIZE:
                beta = min(1.0, PER_BETA_START + steps_done * 
                          (1.0 - PER_BETA_START) / PER_BETA_FRAMES)
                
                experiences, indices, weights = memory.sample(BATCH_SIZE, beta)
                if experiences:
                    batch = Experience(*zip(*experiences))
                    weights = torch.FloatTensor(weights)
                    
                    state_batch = torch.FloatTensor(batch.state)
                    action_batch = torch.LongTensor(batch.action).view(-1, 1)
                    reward_batch = torch.FloatTensor(batch.reward)
                    next_state_batch = torch.FloatTensor(batch.next_state)
                    done_batch = torch.FloatTensor(batch.done)
                    
                    # Double DQN: action selection from policy net
                    with torch.no_grad():
                        next_actions = policy_net(next_state_batch).argmax(1).unsqueeze(1)
                        next_values = target_net(next_state_batch).gather(1, next_actions).squeeze(1)
                        target_q = reward_batch + GAMMA**N_STEP * next_values * (1 - done_batch)
                    
                    current_q = policy_net(state_batch).gather(1, action_batch).squeeze(1)
                    
                    # PER loss
                    td_errors = torch.abs(current_q - target_q).detach().numpy()
                    memory.update_priorities(indices, td_errors + 1e-6)
                    
                    loss = (weights * (current_q - target_q) ** 2).mean()
                    episode_loss += loss.item()
                    
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            
            if steps_done % TARGET_UPDATE == 0:
                target_net.load_state_dict(policy_net.state_dict())
            
            steps_done += 1
            if done:
                break
        
        epsilon = max(EPS_END, EPS_START - steps_done/EPS_DECAY)
        scores.append(total_reward)
        losses.append(episode_loss / (t + 1))
        
        avg_score = np.mean(scores[-50:])
        if avg_score > best_score:
            best_score = avg_score
            torch.save(policy_net.state_dict(), 'snake_dqn.pth')
        
        if episode % 10 == 0:
            print(f'Episode {episode}, Score: {total_reward:.1f}, '
                  f'Avg Score: {avg_score:.1f}, Loss: {losses[-1]:.3f}, '
                  f'Epsilon: {epsilon:.2f}')

def play():
    env = SnakeEnv()
    state_size = len(env.reset())
    policy_net = DuelingDQN(state_size, 3)
    policy_net.load_state_dict(torch.load('snake_dqn.pth'))
    policy_net.eval()
    
    state = env.reset()
    total_reward = 0
    done = False
    
    while not done:
        env.render()
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state)
            action = policy_net(state_tensor).squeeze(0).argmax().item()
        state, reward, done = env.step(action)
        total_reward += reward
    
    print(f'Game Over! Final Score: {total_reward:.1f}')

if __name__ == '__main__':
    train()
    play()