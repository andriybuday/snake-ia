import os
import random
import time

# Constants
GRID_SIZE = 10
SNAKE_CHAR = "O"
HEAD_CHAR = "X"
FOOD_CHAR = "*"
EMPTY_CHAR = "."
DIRECTIONS = {"w": (-1, 0), "s": (1, 0), "a": (0, -1), "d": (0, 1)}

# Initialize game state
snake = [(5, 5)]  # Snake starts in the middle
direction = "d"  # Initial direction: right
food = (random.randint(0, GRID_SIZE - 1), random.randint(0, GRID_SIZE - 1))
score = 0

def print_grid():
    os.system("clear")  # Clear the terminal (use "cls" on Windows)
    grid = [[EMPTY_CHAR for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
    for segment in snake:
        grid[segment[0]][segment[1]] = SNAKE_CHAR
    grid[snake[0][0]][snake[0][1]] = HEAD_CHAR
    grid[food[0]][food[1]] = FOOD_CHAR
    for row in grid:
        print("".join(row))
    print(f"Score: {score}")

def move_snake():
    global food, score
    head = snake[0]
    dx, dy = DIRECTIONS[direction]
    new_head = (head[0] + dx, head[1] + dy)

    # Check for collisions
    if (
        new_head[0] < 0 or new_head[0] >= GRID_SIZE or
        new_head[1] < 0 or new_head[1] >= GRID_SIZE or
        new_head in snake
    ):
        print("Game Over!")
        print(f"Final Score: {score}")
        exit()

    # Move snake
    snake.insert(0, new_head)
    if new_head == food:
        score += 1
        while food in snake:  # Ensure food doesn't spawn on the snake
            food = (random.randint(0, GRID_SIZE - 1), random.randint(0, GRID_SIZE - 1))
    else:
        snake.pop()

def get_input():
    global direction
    try:
        new_direction = input("Move (WASD): ").lower()
        if new_direction in DIRECTIONS:
            # Prevent reversing direction
            opposite = DIRECTIONS[new_direction][0] == -DIRECTIONS[direction][0] and \
                       DIRECTIONS[new_direction][1] == -DIRECTIONS[direction][1]
            if not opposite:
                direction = new_direction
    except EOFError:
        pass

# Main game loop
while True:
    print_grid()
    get_input()
    move_snake()
    time.sleep(0.2)  # Adjust speed of the game