# weight A* 

import pygame
import heapq
import random
import time

# Game Constants
WIDTH, HEIGHT = 800, 600
GRID_SIZE = 50
ROWS, COLS = HEIGHT // GRID_SIZE, WIDTH // GRID_SIZE

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
BLUE = (0, 0, 255)
GREEN = (0, 255, 0)
LIGHT_GRAY = (200, 200, 200)
DARK_GRAY = (100, 100, 100)

# Initialize Pygame
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Pizzeria Madness")
clock = pygame.time.Clock()

# Node for algorithm Weighted A*
class Node:
    def __init__(self, x, y, cost=0):
        self.x = x
        self.y = y
        self.cost = cost
        self.parent = None

    def __lt__(self, other):
        return self.cost < other.cost

    def _hash_(self):
        return hash((self.x, self.y))

    def _eq_(self, other):
        return self.x == other.x and self.y == other.y


def heuristic(a, b):
    return abs(a.x - b.x) + abs(a.y - b.y)


# Weighted A* algorithm
def weighted_a_star(start, goal, walls, weight=1.5):
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    cost_so_far = {start: 0}

    while open_set:
        _, current = heapq.heappop(open_set)

        if current.x == goal.x and current.y == goal.y:
            path = []
            while current:
                path.append((current.x, current.y))
                current = came_from.get(current)
            return path[::-1]

        neighbors = [
            (current.x + dx, current.y + dy)
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]
        ]

        for x, y in neighbors:
            if 0 <= x < COLS and 0 <= y < ROWS and (x, y) not in walls:
                new_cost = cost_so_far[current] + 1
                next_node = Node(x, y)
                if next_node not in cost_so_far or new_cost < cost_so_far[next_node]:
                    cost_so_far[next_node] = new_cost
                    priority = new_cost + weight * heuristic(next_node, goal)
                    heapq.heappush(open_set, (priority, next_node))
                    came_from[next_node] = current

    return []


def reset_game():
    global delivery_person, customer, walls, win, lose, start_time, ai_steps, ai_path, player_path, ai_visible, countdown
    delivery_person = Node(1, 1)
    walls = {(random.randint(2, COLS - 3), random.randint(2, ROWS - 3)) for _ in range(50)}
    while True:
        customer_x, customer_y = random.randint(2, COLS - 3), random.randint(2, ROWS - 3)
        if (customer_x, customer_y) not in walls:
            customer = Node(customer_x, customer_y)
            break
    win = False
    lose = False
    start_time = time.time()
    ai_path = weighted_a_star(delivery_person, customer, walls)
    ai_steps = len(ai_path) - 1  # Exclude the starting position from the step count
    player_path = [(delivery_person.x, delivery_person.y)]  # Add starting position to player path
    ai_visible = False
    countdown = 20  # Reset countdown to 20 seconds


# Function to show a message box
def show_message_box(message, player_steps, ai_steps):
    # Box dimensions and position
    box_width, box_height = 400, 200
    box_x, box_y = (WIDTH - box_width) // 2, (HEIGHT - box_height) // 2

    # Create a semi-transparent surface
    box_surface = pygame.Surface((box_width, box_height))
    box_surface.set_alpha(200)  # Set transparency level (0-255)
    box_surface.fill(DARK_GRAY)

    # Draw the box background
    screen.blit(box_surface, (box_x, box_y))
    pygame.draw.rect(screen, BLACK, (box_x, box_y, box_width, box_height), 3)


    # Load font
    font = pygame.font.Font(None, 36)

    # Render the message
    message_text = font.render(message, True, WHITE)
    message_rect = message_text.get_rect(center=(box_x + box_width // 2, box_y + 50))
    screen.blit(message_text, message_rect)

    # Render player steps
    player_step_text = font.render(f"Your Steps: {player_steps}", True, WHITE)
    player_step_rect = player_step_text.get_rect(center=(box_x + box_width // 2, box_y + 100))
    screen.blit(player_step_text, player_step_rect)

    # Render AI steps
    ai_step_text = font.render(f"AI Steps: {ai_steps}", True, WHITE)
    ai_step_rect = ai_step_text.get_rect(center=(box_x + box_width // 2, box_y + 150))
    screen.blit(ai_step_text, ai_step_rect)

    # Update the display
    pygame.display.flip()


# Initialize game state
reset_game()

# Load font for emojis
emoji_font = pygame.font.SysFont("Segoe UI Emoji", GRID_SIZE)

player_steps = 0

running = True

while running:
    screen.fill(LIGHT_GRAY)

    # Grid frame
    for x in range(0, WIDTH, GRID_SIZE):
        pygame.draw.line(screen, BLACK, (x, 0), (x, HEIGHT))
    for y in range(0, HEIGHT, GRID_SIZE):
        pygame.draw.line(screen, BLACK, (0, y), (WIDTH, y))

    # Obstacle walls
    for wall in walls:
        house_emoji = emoji_font.render("🏠", True, BLACK)
        house_rect = house_emoji.get_rect(center=(wall[0] * GRID_SIZE + GRID_SIZE // 2, wall[1] * GRID_SIZE + GRID_SIZE // 2))
        screen.blit(house_emoji, house_rect.topleft)

    # Player Path
    for step in player_path:
        pygame.draw.rect(screen, RED, (step[0] * GRID_SIZE, step[1] * GRID_SIZE, GRID_SIZE, GRID_SIZE))

    # AI Path appears after reaching the goal or losing
    if (win or lose) and ai_visible:
        for step in ai_path:
            pygame.draw.rect(screen, GREEN, (step[0] * GRID_SIZE, step[1] * GRID_SIZE, GRID_SIZE, GRID_SIZE))

    # Customer
    pizza_emoji = emoji_font.render("🍕", True, GREEN)
    pizza_rect = pizza_emoji.get_rect(center=(customer.x * GRID_SIZE + GRID_SIZE // 2, customer.y * GRID_SIZE + GRID_SIZE // 2))
    screen.blit(pizza_emoji, pizza_rect.topleft)

    # Pizza delivery
    car_emoji = emoji_font.render("🚗", True, RED)
    car_rect = car_emoji.get_rect(center=(delivery_person.x * GRID_SIZE + GRID_SIZE // 2, delivery_person.y * GRID_SIZE + GRID_SIZE // 2))
    screen.blit(car_emoji, car_rect.topleft)

    # Timer (stop when winning or losing)
    if not win and not lose:
        elapsed_time = time.time() - start_time
        countdown = max(0, 20 - int(elapsed_time))  # Update countdown
    
    timer_font = pygame.font.Font(None, 36)
    timer_text = timer_font.render(f"Time: {countdown} s", True, BLACK)
    screen.blit(timer_text, (10, 10))

    # Display Steps (Player and AI)
    step_text = timer_font.render(f"Your Steps: {player_steps} | AI Steps: {ai_steps}", True, BLACK)
    screen.blit(step_text, (10, 40))

   # Display Win/Lose Status
    if win:
        if player_steps > ai_steps:
            show_message_box("You Lose!", player_steps, ai_steps)
            win = False
            lose = True
            ai_visible = True
        else:
            show_message_box("You Win!", player_steps, ai_steps)
            ai_visible = True
    elif lose or countdown == 0:
        show_message_box("You Lose!", player_steps, ai_steps)
        ai_visible = True
        lose = True
        
    pygame.display.flip()
    clock.tick(60)

    # Event Handling
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:  # If a key is pressed
            if (win or lose) and event.key == pygame.K_r:
                reset_game()
                player_steps = 0
            elif not win and not lose:
                new_x, new_y = delivery_person.x, delivery_person.y
                if event.key == pygame.K_UP:
                    new_y -= 1
                elif event.key == pygame.K_DOWN:
                    new_y += 1
                elif event.key == pygame.K_LEFT:
                    new_x -= 1
                elif event.key == pygame.K_RIGHT:
                    new_x += 1

                # Ensure the player does not go out of bounds
                if 0 <= new_x < COLS and 0 <= new_y < ROWS:
                    # Check if the player hits a wall
                    if (new_x, new_y) in walls:
                        lose = True  # Player loses if they hit a wall
                    else:
                        delivery_person.x, delivery_person.y = new_x, new_y
                        player_steps += 1
                        player_path.append((new_x, new_y))

                        # Check if the player has reached the customer
                        if delivery_person.x == customer.x and delivery_person.y == customer.y:
                            win = True
                            ai_visible = True  # Show AI path after winning

pygame.quit()