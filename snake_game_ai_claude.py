import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque, namedtuple
from typing import List, Tuple
import time
import os

# Set seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Environment constants
GRID_SIZE = 10
DIRECTIONS = [(0, 1), (1, 0), (0, -1), (-1, 0)]  # Right, Down, Left, Up

# Training hyperparameters
EPISODES = 1500
MAX_STEPS = 300
MEMORY_SIZE = 10000
BATCH_SIZE = 128
GAMMA = 0.97
LR = 1e-2
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 5000
TARGET_UPDATE = 500

Experience = namedtuple('Experience', ('state', 'action', 'reward', 'next_state', 'done'))

class SnakeEnv:
    def __init__(self):
        self.reset()
    
    def reset(self) -> np.ndarray:
        self.snake = [(GRID_SIZE//2, GRID_SIZE//2)]
        self.direction = 0  # Start moving right
        self.food = self._place_food()
        self.steps = 0
        return self._get_state()
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        # Action: 0=left, 1=straight, 2=right
        self.direction = (self.direction + (action - 1)) % 4
        
        # Move snake
        head_x, head_y = self.snake[0]
        dx, dy = DIRECTIONS[self.direction]
        new_head = (head_x + dx, head_y + dy)
        
        # Check collision
        if (self._is_collision(new_head)):
            return self._get_state(), -10.0, True
        
        self.snake.insert(0, new_head)
        
        # Check food
        reward = -0.008  # Small time penalty
        if new_head == self.food:
            reward = 1.0
            self.food = self._place_food()
        else:
            self.snake.pop()
        
        self.steps += 1
        done = self.steps >= MAX_STEPS
        
        return self._get_state(), reward, done
    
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
        
        # Direction one-hot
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
        
        # Food direction
        food_x, food_y = self.food
        food_dx = np.sign(food_x - head_x)
        food_dy = np.sign(food_y - head_y)
        
        return np.array(
            direction_state + 
            [danger_straight, danger_right, danger_left,
             food_dx, food_dy]
        )
    
    def render(self):
        os.system('clear')
        grid = [['.'] * GRID_SIZE for _ in range(GRID_SIZE)]
        for x, y in self.snake[1:]:
            grid[x][y] = 'O'
        x, y = self.snake[0]
        grid[x][y] = 'X'
        fx, fy = self.food
        grid[fx][fy] = '*'
        print('\n'.join(''.join(row) for row in grid))
        print(f'Length: {len(self.snake)}  Steps: {self.steps}')
        time.sleep(0.1)

class DQN(nn.Module):
    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_size)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class ReplayMemory:
    def __init__(self, capacity: int):
        self.memory = deque(maxlen=capacity)
    
    def push(self, *args):
        self.memory.append(Experience(*args))
    
    def sample(self, batch_size: int) -> List[Experience]:
        return random.sample(self.memory, batch_size)
    
    def __len__(self) -> int:
        return len(self.memory)

def train():
    env = SnakeEnv()
    state_size = len(env.reset())
    n_actions = 3
    
    policy_net = DQN(state_size, n_actions)
    target_net = DQN(state_size, n_actions)
    target_net.load_state_dict(policy_net.state_dict())
    
    optimizer = optim.Adam(policy_net.parameters(), lr=LR)
    memory = ReplayMemory(MEMORY_SIZE)
    
    scores = []
    epsilon = EPS_START
    steps_done = 0
    best_score = float('-inf')
    
    for episode in range(EPISODES):
        state = env.reset()
        total_reward = 0
        
        for t in range(MAX_STEPS):
            # Epsilon-greedy action selection
            if random.random() < epsilon:
                action = random.randint(0, 2)
            else:
                with torch.no_grad():
                    q_values = policy_net(torch.FloatTensor(state))
                    action = q_values.argmax().item()
            
            next_state, reward, done = env.step(action)
            total_reward += reward
            
            memory.push(state, action, reward, next_state, done)
            state = next_state
            
            if len(memory) >= BATCH_SIZE:
                experiences = memory.sample(BATCH_SIZE)
                batch = Experience(*zip(*experiences))
                
                state_batch = torch.FloatTensor(batch.state)
                action_batch = torch.LongTensor(batch.action).view(-1, 1)
                reward_batch = torch.FloatTensor(batch.reward)
                next_state_batch = torch.FloatTensor(batch.next_state)
                done_batch = torch.FloatTensor(batch.done)
                
                current_q = policy_net(state_batch).gather(1, action_batch)
                with torch.no_grad():
                    next_q = target_net(next_state_batch).max(1)[0]
                    target_q = reward_batch + GAMMA * next_q * (1 - done_batch)
                
                loss = nn.MSELoss()(current_q.squeeze(), target_q)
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
        
        # Save best model
        avg_score = np.mean(scores[-50:])
        if avg_score > best_score:
            best_score = avg_score
            torch.save(policy_net.state_dict(), 'snake_dqn.pth')
        
        if episode % 10 == 0:
            print(f'Episode {episode}, Score: {total_reward:.1f}, '
                  f'Avg Score: {avg_score:.1f}, Epsilon: {epsilon:.2f}')

def play():
    env = SnakeEnv()
    state_size = len(env.reset())
    policy_net = DQN(state_size, 3)
    policy_net.load_state_dict(torch.load('snake_dqn.pth'))
    policy_net.eval()
    
    state = env.reset()
    total_reward = 0
    done = False
    
    while not done:
        env.render()
        with torch.no_grad():
            action = policy_net(torch.FloatTensor(state)).argmax().item()
        state, reward, done = env.step(action)
        total_reward += reward
    
    print(f'Game Over! Final Score: {total_reward:.1f}')

if __name__ == '__main__':
    train()
    play()