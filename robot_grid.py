import pygame
import sys

# ── Configuration ────────────────────────────────────────────────────────────
GRID_COLS   = 15
GRID_ROWS   = 15
CELL_SIZE   = 50
MARGIN      = 2

WIN_W = GRID_COLS * (CELL_SIZE + MARGIN) + MARGIN
WIN_H = GRID_ROWS * (CELL_SIZE + MARGIN) + MARGIN + 80  # extra space for status bar

# Colors
C_BG         = (15,  15,  25)
C_GRID_EMPTY = (30,  30,  50)
C_GRID_LINE  = (50,  50,  80)
C_OBSTACLE   = (180, 60,  60)
C_OBSTACLE_B = (220, 80,  80)
C_TRAIL      = (50,  120, 200)
C_TRAIL_FADE = (30,  60,  120)
C_ROBOT      = (80,  220, 120)
C_ROBOT_B    = (40,  180, 80)
C_STATUS_BG  = (20,  20,  35)
C_TEXT       = (220, 220, 220)
C_TEXT_DIM   = (120, 120, 150)
C_CMD_ACTIVE = (80,  220, 120)
C_STOP       = (220, 100, 80)
C_WHITE      = (255, 255, 255)

# Robot start position
START_POS = (1, 1)

# Obstacle layout — (col, row) positions
OBSTACLES = [
    (3, 0), (3, 1), (3, 2), (3, 3),
    (7, 2), (7, 3), (7, 4), (7, 5), (7, 6),
    (11, 1), (11, 2), (11, 3),
    (5, 7), (6, 7), (7, 7), (8, 7),
    (1, 10), (2, 10), (3, 10),
    (9, 10), (10, 10), (10, 11), (10, 12),
    (13, 5), (13, 6), (13, 7), (13, 8),
    (4, 13), (5, 13), (6, 13),
    (0, 5), (0, 6),
]

# Direction vectors
DIRECTION_MAP = {
    "forward"  : (0, -1),
    "backward" : (0,  1),
    "left"     : (-1, 0),
    "right"    : (1,  0),
    "stop"     : (0,  0),
    "go"       : None,      # reset — handled separately
}

# ── Robot State ──────────────────────────────────────────────────────────────
class Robot:
    def __init__(self, start):
        self.pos       = list(start)
        self.trail     = []
        self.last_cmd  = "none"
        self.stopped   = False

    def move(self, command):
        self.last_cmd = command

        if command == "go":
            self.pos   = list(START_POS)
            self.trail = []
            self.stopped = False
            return

        if command == "stop":
            self.stopped = True
            return

        self.stopped = False
        delta = DIRECTION_MAP.get(command, (0, 0))
        if delta == (0, 0):
            return

        new_col = self.pos[0] + delta[0]
        new_row = self.pos[1] + delta[1]

        # boundary check
        if not (0 <= new_col < GRID_COLS and 0 <= new_row < GRID_ROWS):
            return

        # obstacle check
        if (new_col, new_row) in OBSTACLES:
            return

        # save trail
        self.trail.append(tuple(self.pos))
        if len(self.trail) > 40:
            self.trail.pop(0)

        self.pos = [new_col, new_row]


# ── Drawing ──────────────────────────────────────────────────────────────────
def cell_rect(col, row):
    x = MARGIN + col * (CELL_SIZE + MARGIN)
    y = MARGIN + row * (CELL_SIZE + MARGIN)
    return pygame.Rect(x, y, CELL_SIZE, CELL_SIZE)


def draw_grid(surface, robot):
    surface.fill(C_BG)

    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            rect = cell_rect(col, row)

            if (col, row) in OBSTACLES:
                pygame.draw.rect(surface, C_OBSTACLE,   rect, border_radius=6)
                pygame.draw.rect(surface, C_OBSTACLE_B, rect, width=2, border_radius=6)
            else:
                pygame.draw.rect(surface, C_GRID_EMPTY, rect, border_radius=4)

    # draw trail
    for i, (tc, tr) in enumerate(robot.trail):
        rect    = cell_rect(tc, tr)
        alpha   = int(80 + 120 * (i / max(len(robot.trail), 1)))
        color   = C_TRAIL if i == len(robot.trail) - 1 else C_TRAIL_FADE
        s = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
        pygame.draw.rect(s, (*color, alpha), s.get_rect(), border_radius=4)
        surface.blit(s, rect.topleft)

    # draw robot
    rect = cell_rect(*robot.pos)
    pygame.draw.rect(surface, C_ROBOT,   rect, border_radius=8)
    pygame.draw.rect(surface, C_ROBOT_B, rect, width=3, border_radius=8)

    # robot direction arrow
    cx, cy = rect.centerx, rect.centery
    arrow_points = {
        "forward"  : [(cx, cy-14), (cx-8, cy+6), (cx+8, cy+6)],
        "backward" : [(cx, cy+14), (cx-8, cy-6), (cx+8, cy-6)],
        "left"     : [(cx-14, cy), (cx+6, cy-8), (cx+6, cy+8)],
        "right"    : [(cx+14, cy), (cx-6, cy-8), (cx-6, cy+8)],
    }
    if robot.last_cmd in arrow_points:
        pygame.draw.polygon(surface, C_WHITE, arrow_points[robot.last_cmd])
    else:
        pygame.draw.circle(surface, C_WHITE, (cx, cy), 6)


def draw_status(surface, font_large, font_small, robot):
    bar_y  = GRID_ROWS * (CELL_SIZE + MARGIN) + MARGIN
    bar_rect = pygame.Rect(0, bar_y, WIN_W, 80)
    pygame.draw.rect(surface, C_STATUS_BG, bar_rect)
    pygame.draw.line(surface, C_GRID_LINE, (0, bar_y), (WIN_W, bar_y), 2)

    # last command
    cmd    = robot.last_cmd.upper()
    color  = C_STOP if robot.stopped else C_CMD_ACTIVE
    label  = font_large.render(f"Command: {cmd}", True, color)
    surface.blit(label, (20, bar_y + 10))

    # position
    pos_text = font_small.render(f"Position: ({robot.pos[0]}, {robot.pos[1]})", True, C_TEXT_DIM)
    surface.blit(pos_text, (20, bar_y + 48))



# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    pygame.init()
    screen     = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Voice-Commanded Robot Navigator")
    clock      = pygame.time.Clock()
    font_large = pygame.font.SysFont("Arial", 22, bold=True)
    font_small = pygame.font.SysFont("Arial", 16)

    robot = Robot(START_POS)

    # keyboard → command mapping
    KEY_MAP = {
        pygame.K_w     : "forward",
        pygame.K_s     : "backward",
        pygame.K_a     : "left",
        pygame.K_d     : "right",
        pygame.K_SPACE : "stop",
        pygame.K_r     : "go",
        pygame.K_UP    : "forward",
        pygame.K_DOWN  : "backward",
        pygame.K_LEFT  : "left",
        pygame.K_RIGHT : "right",
    }

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()
                if event.key in KEY_MAP:
                    robot.move(KEY_MAP[event.key])

        draw_grid(screen, robot)
        draw_status(screen, font_large, font_small, robot)
        pygame.display.flip()
        clock.tick(30)


if __name__ == "__main__":
    main()