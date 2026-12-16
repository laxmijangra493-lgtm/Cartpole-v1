import math
import sys
import numpy as np
import pygame
import torch
import torch.nn as nn
from torch.distributions import Categorical


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class CartPolePhysicsSim:
    """
    Pure Python physics simulator for a pole balanced on a rolling cart.
    State vector shape: (4,) -> [x, x_dot, theta, theta_dot]
    Action: 0 -> push left (-force_mag), 1 -> push right (+force_mag)
    """

    def __init__(self, dt: float = 0.02, max_steps: int = 500):
        self.gravity = 9.81
        self.mass_cart = 1.0
        self.mass_pole = 0.1
        self.total_mass = self.mass_cart + self.mass_pole
        self.half_pole_len = 0.5
        self.pole_mass_length = self.mass_pole * self.half_pole_len
        self.force_mag = 10.0
        self.dt = dt
        self.max_steps = max_steps

        self.x_threshold = 2.4
        self.theta_threshold = 12.0 * math.pi / 180.0

        self.state = np.zeros(4, dtype=np.float32)
        self.steps = 0

    def reset(self) -> np.ndarray:
        self.state = np.random.uniform(low=-0.05, high=0.05, size=(4,)).astype(np.float32)
        self.state[2] = wrap_angle(float(self.state[2]))
        self.steps = 0
        return self.state.copy()

    def step(self, action: int, external_impulse: float = 0.0):
        x, x_dot, theta, theta_dot = self.state
        theta = wrap_angle(float(theta))
        force = (self.force_mag if action == 1 else -self.force_mag) + external_impulse

        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        temp = (force + self.pole_mass_length * (theta_dot ** 2) * sin_t) / self.total_mass
        theta_acc = (self.gravity * sin_t - cos_t * temp) / (
            self.half_pole_len * (4.0 / 3.0 - (self.mass_pole * (cos_t ** 2)) / self.total_mass)
        )
        x_acc = temp - (self.pole_mass_length * theta_acc * cos_t) / self.total_mass

        x_dot = x_dot + self.dt * x_acc
        x = x + self.dt * x_dot
        theta_dot = theta_dot + self.dt * theta_acc
        theta = wrap_angle(theta + self.dt * theta_dot)

        self.state = np.array([x, x_dot, theta, theta_dot], dtype=np.float32)
        self.steps += 1

        terminated = bool(abs(x) > self.x_threshold or abs(theta) > self.theta_threshold)
        truncated = bool(self.steps >= self.max_steps)
        done = terminated or truncated

        reward = 1.0 if not terminated else 0.0
        return self.state.copy(), reward, terminated, truncated, done


class PolicyValueNet(nn.Module):
    def __init__(self, state_dim: int = 4, num_actions: int = 2, hidden_dim: int = 128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.policy_head = nn.Linear(hidden_dim, num_actions)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, states: torch.Tensor):
        h = self.shared(states)
        logits = self.policy_head(h)
        values = self.value_head(h).squeeze(-1)
        return logits, values


def world_to_screen(x: float, y: float, width: int, height: int, scale: float):
    sx = int(width / 2 + x * scale)
    sy = int(height * 0.72 - y * scale)
    return sx, sy


def run_live(weights_path: str = "cartpole_0deg.pt"):
    pygame.init()
    width, height = 960, 540
    scale = 160.0
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Live CartPole PPO — Pure PyTorch + Pygame")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 18)

    sim = CartPolePhysicsSim(dt=0.02, max_steps=500)
    net = PolicyValueNet(state_dim=4, num_actions=2, hidden_dim=128)
    net.load_state_dict(torch.load(weights_path, map_location="cpu"))
    net.eval()

    state = sim.reset()
    paused = False
    deterministic = True
    best_streak = 0
    current_streak = 0
    flash_timer = 0

    while True:
        impulse = 0.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    state = sim.reset()
                    current_streak = 0
                elif event.key == pygame.K_d:
                    deterministic = not deterministic
                elif event.key == pygame.K_LEFT:
                    impulse = -18.0
                    flash_timer = 8
                elif event.key == pygame.K_RIGHT:
                    impulse = 18.0
                    flash_timer = 8

        action = 0
        if not paused:
            s_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                logits, _ = net(s_tensor)
                if deterministic:
                    action = int(torch.argmax(logits, dim=-1).item())
                else:
                    action = int(Categorical(logits=logits).sample().item())

            state, _, _, _, done = sim.step(action, external_impulse=impulse)
            current_streak += 1
            best_streak = max(best_streak, current_streak)

            if done:
                state = sim.reset()
                current_streak = 0

        screen.fill((18, 22, 30))

        _, rail_y = world_to_screen(0.0, 0.0, width, height, scale)
        pygame.draw.line(screen, (90, 100, 120), (40, rail_y), (width - 40, rail_y), 3)

        left_wall_x, _ = world_to_screen(-sim.x_threshold, 0.0, width, height, scale)
        right_wall_x, _ = world_to_screen(sim.x_threshold, 0.0, width, height, scale)
        pygame.draw.line(screen, (220, 75, 75), (left_wall_x, rail_y - 180), (left_wall_x, rail_y + 20), 2)
        pygame.draw.line(screen, (220, 75, 75), (right_wall_x, rail_y - 180), (right_wall_x, rail_y + 20), 2)

        x, _, theta, _ = state
        cart_w_m, cart_h_m = 0.45, 0.20
        cart_sx, cart_sy = world_to_screen(x, cart_h_m, width, height, scale)
        cart_w_px = int(cart_w_m * scale)
        cart_h_px = int(cart_h_m * scale)

        cart_rect = pygame.Rect(cart_sx - cart_w_px // 2, cart_sy, cart_w_px, cart_h_px)
        cart_color = (255, 200, 60) if flash_timer > 0 else (70, 155, 245)
        if flash_timer > 0:
            flash_timer -= 1
        pygame.draw.rect(screen, cart_color, cart_rect, border_radius=5)

        pole_len_m = 2.0 * sim.half_pole_len
        tip_x_m = x + pole_len_m * math.sin(theta)
        tip_y_m = cart_h_m + pole_len_m * math.cos(theta)

        hinge_px = (cart_sx, cart_sy)
        tip_px = world_to_screen(tip_x_m, tip_y_m, width, height, scale)

        pygame.draw.line(screen, (245, 130, 35), hinge_px, tip_px, 7)
        pygame.draw.circle(screen, (255, 230, 180), hinge_px, 6)
        pygame.draw.circle(screen, (255, 90, 50), tip_px, 8)

        mode_str = "DETERMINISTIC" if deterministic else "SAMPLED"
        status_str = "PAUSED" if paused else "RUNNING"
        hud_lines = [
            f"Status: {status_str} | Mode: {mode_str}",
            f"Current Streak: {current_streak:3d} steps | Best Streak: {best_streak:3d} steps",
            f"x: {x:+5.2f} m | angle: {math.degrees(theta):+5.1f} deg | push: {'RIGHT' if action == 1 else 'LEFT'}",
            "Keys: [LEFT / RIGHT] push cart | [SPACE] pause | [D] toggle mode | [R] reset",
        ]
        for i, line in enumerate(hud_lines):
            surf = font.render(line, True, (230, 235, 245))
            screen.blit(surf, (24, 18 + i * 24))

        pygame.display.flip()
        clock.tick(50)


if __name__ == "__main__":
    run_live("cartpole_0deg.pt")