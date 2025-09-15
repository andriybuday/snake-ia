# snake-AI
Just vibe-coding AI that plays snake game. Below are the prompts I used to generate the game at first and then NN to learn how to play the game.

![Snake Game AI Learning and Play](https://github.com/andriybuday/snake-ia/blob/main/snakeai.gif)

# Manual prompt to generate prompt for game
```
Generate a good prompt for copilot AI in Visual Code so it generates code for the snake game. Snake game can be the simplest possible terminal based game on a small field.
```

# Generated prompt:
```
# Write a simple snake game in Python that runs in the terminal.
# Requirements:
# - Keep the game as simple as possible.
# - Use a small fixed grid (e.g., 10x10).
# - The snake moves automatically in the last chosen direction.
# - Use WASD keys for movement (no fancy key handling needed, blocking input is fine).
# - Place food randomly; eating food makes the snake longer.
# - The game ends if the snake runs into itself or the walls.
# - Print the field after each move using simple ASCII characters:
#   - "." for empty space
#   - "O" for snake body
#   - "X" for snake head
#   - "*" for food
# - Keep the code in a single file, no external libraries beyond Python standard library.
# - Keep it short and readable.
# - Keep the score of the game. The score equals the total number of food eaten.
```

# Manual prompt to generate NN

```
Now we need another prompt. This time we want to use pytorch and will be building a simple 2 hidden layers neural network with reinforcement learning. Use large punishment for loosing the game and small rewards for each eaten food. We want to achieve quick learning without too many iterations.
```

# Generate prompt

```
# Build a minimal reinforcement learning setup in a single Python file using PyTorch
# to learn a tiny terminal Snake game quickly (few hundred episodes).
#
# ENVIRONMENT
# - Implement a small 10x10 grid Snake game with a simple text render (optional).
# - API: class SnakeEnv with reset() -> state, step(action) -> (next_state, reward, done), and render().
# - State should be compact and learnable (no raw images). Use a fixed-length vector including:
#   * Direction one-hot (up, down, left, right)
#   * Relative danger flags: danger_ahead, danger_left, danger_right (1/0) based on immediate collision risk
#   * Food direction: sign(dx_food), sign(dy_food) or normalized dx, dy in [-1, 1]
#   * Optionally snake length or remaining free-space fraction
# - Action space = 3 discrete actions: turn_left / go_straight / turn_right (relative to current heading).
# - Rewards:
#   * +1.0 for eating food (small positive)
#   * -10.0 for dying (large negative)
#   * -0.01 per time step (small penalty to encourage faster food seeking)
# - Food spawns uniformly in any empty cell. Episode ends on collision with wall or self.
#
# MODEL
# - Define a DQN with two hidden layers (e.g., 128 and 64 units, ReLU activations).
# - Input size = len(state vector). Output size = 3 Q-values (one per action).
#
# TRAINING
# - Use experience replay (deque) and a separate target network.
# - Loss: MSE between Q(s,a) and r + gamma * max_a' Q_target(s', a') (0 if done).
# - Optimizer: Adam(lr=1e-3). gamma ~ 0.95–0.99 (pick 0.97 by default).
# - Epsilon-greedy with fast decay (e.g., eps_start=1.0 -> eps_end=0.05 over ~5k steps).
# - Batch size ~128; warm up replay before learning.
# - Target network soft or periodic hard update every N steps (e.g., 500).
# - Train for ~300–800 episodes; cap steps per episode to avoid infinite loops.
# - Track and print episode score, moving average of last 50 episodes, and epsilon.
# - Save best model (highest moving average) to "snake_dqn.pth".
#
# IMPLEMENTATION NOTES
# - Keep everything CPU-only and deterministic: set torch, numpy, and random seeds.
# - Avoid external deps beyond: torch, numpy, random, collections, dataclasses/typing, time.
# - (Optional) If matplotlib is available, live-plot the moving average; otherwise print.
# - Keep code clean and under ~300–400 lines.
#
# DELIVERABLES
# - Single file runnable via: `python snake_dqn.py`
# - Include a `if __name__ == "__main__":` block that trains and then plays one episode with the learned policy (rendering to terminal).
# - Provide brief comments explaining key choices (state design, reward shaping, epsilon decay) aimed at quick learning with few iterations.
```

# Improving AI

```
Generate prompt I can give to Claude to improve performance of the Snake AI, potentially with these improvements: Change head to Dueling DQN, Add Double DQN target selection, Add PER (proportional, α=0.6, β anneal 0.4→1.0), Add 3-step returns, Add distance-delta shaping + starvation cap.
```

# Generated Prompt

```
I have a Python project that trains a Snake AI using PyTorch and DQN.  
Please refactor and improve it with the following upgrades, while keeping the code in one file and runnable via `python snake_dqn.py`:

MODEL / AGENT:
- Change network head to **Dueling DQN** (separate value and advantage streams).
- Use **Double DQN** for target action selection.
- Keep model simple: 2 hidden layers (128, 64), ReLU activations.

EXPERIENCE REPLAY:
- Implement **Prioritized Experience Replay (PER)** with proportional prioritization:
  - α = 0.6
  - β annealing from 0.4 → 1.0 across training
- Store TD error priorities; update after each batch.

RETURNS:
- Support **3-step returns** in the replay buffer.

REWARD SHAPING:
- Rewards:
  * +1.0 when food eaten
  * -10.0 when snake dies
  * -0.01 per time step
  * +0.01 × (Δdistance_to_food) each step (positive if closer, negative if further)
- Implement a **starvation cap**: end episode if no food eaten for `100 + 2*snake_length` steps.

TRAINING SETTINGS:
- Adam optimizer, lr=1e-3 (decay optional).
- γ=0.97
- Batch size=128
- Target network update: hard copy every 1000 steps.
- Epsilon-greedy exploration, decay from 1.0 → 0.05 over ~5000 steps.
- Train ~500 episodes with max steps per episode capped.
- Print per-episode score, moving average of last 50, epsilon, and loss.
- Save best model as `snake_dqn.pth`.

OTHER REQUIREMENTS:
- Environment: `SnakeEnv` with reset(), step(action), render().
- Action space: 3 discrete actions (turn_left, straight, turn_right).
- State: danger_ahead/left/right flags, one-hot direction, normalized dx/dy to food.
- Dependencies: torch, numpy, collections, random, time. (no heavy libs like gym).
- Keep it CPU-only, deterministic (set seeds).
- Code should be <400 lines, readable, with comments for each improvement.

DELIVERABLE:
- Provide the complete single-file script with all these improvements.
- Make sure the training loop runs as-is and demonstrates learning.
```
