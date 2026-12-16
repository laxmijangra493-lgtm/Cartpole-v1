import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

torch.manual_seed(42)
np.random.seed(42)


def wrap_angle(angle: float) -> float:
    """Keep any angle inside [-pi, pi] so radians never drift endlessly."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class CartPolePhysicsSim:
    """
    Pure Python/PyTorch physics simulator for a pole balanced on a rolling cart.
    State vector shape: (4,) -> [x, x_dot, theta, theta_dot]
    Action: 0 -> push left (-force_mag), 1 -> push right (+force_mag)
    """

    def __init__(self, dt: float = 0.02, max_steps: int = 1000):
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
        self.theta_threshold = 20.0 * math.pi / 180.0

        self.state = np.zeros(4, dtype=np.float32)
        self.steps = 0

    def reset(self) -> np.ndarray:
        self.state = np.random.uniform(low=-0.05, high=0.05, size=(4,)).astype(np.float32)
        self.state[2] = wrap_angle(float(self.state[2]))
        self.steps = 0
        return self.state.copy()

    def step(self, action: int):
        x, x_dot, theta, theta_dot = self.state
        theta = wrap_angle(float(theta))
        force = self.force_mag if action == 1 else -self.force_mag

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

        # +1.0 for each balanced step inside track bounds
        reward = 1.0 if not terminated else 0.0
        return self.state.copy(), reward, terminated, truncated, done


class PolicyValueNet(nn.Module):
    def __init__(self, state_dim: int = 4, num_actions: int = 2, hidden_dim: int = 64):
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


def compute_discounted_returns(rewards, terminateds, next_val: float, gamma: float = 0.99):
    T = len(rewards)
    returns = np.zeros(T, dtype=np.float32)
    future_return = next_val
    for t in reversed(range(T)):
        # Only zero future return on true crash (terminated), not when a rollout window ends
        not_terminal = 0.0 if terminateds[t] else 1.0
        future_return = rewards[t] + gamma * future_return * not_terminal
        returns[t] = future_return
    return returns


def train_from_scratch(updates: int = 250, steps_per_update: int = 1024, epochs: int = 4, minibatch_size: int = 128, lr: float = 3e-4, gamma: float = 0.99, clip_eps: float = 0.2,):
    sim = CartPolePhysicsSim(dt=0.02, max_steps=500)
    net = PolicyValueNet(state_dim=4, num_actions=2, hidden_dim=64)
    optimizer = optim.Adam(net.parameters(), lr=lr)

    state = sim.reset()
    ep_scores = []
    running_score = 0.0
    best_avg_25 = -1.0

    for upd in range(1, updates + 1):
        states_buf, actions_buf, old_logps_buf = [], [], []
        rewards_buf, term_buf, values_buf = [], [], []

        for _ in range(steps_per_update):
            s_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                logits, val = net(s_tensor)
                dist = Categorical(logits=logits)
                action_t = dist.sample()
                logp_t = dist.log_prob(action_t)

            action = int(action_t.item())
            next_state, reward, terminated, truncated, done = sim.step(action)

            states_buf.append(state)
            actions_buf.append(action)
            old_logps_buf.append(float(logp_t.item()))
            rewards_buf.append(reward)
            term_buf.append(terminated)
            values_buf.append(float(val.item()))

            running_score += reward
            state = next_state

            if done:
                ep_scores.append(running_score)
                running_score = 0.0
                state = sim.reset()

        # Bootstrap V(s_next) unless the final step was a true crash (terminated)
        with torch.no_grad():
            next_s_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            _, next_val_t = net(next_s_tensor)
            next_val = 0.0 if term_buf[-1] else float(next_val_t.item())

        returns = compute_discounted_returns(rewards_buf, term_buf, next_val, gamma=gamma)
        values_arr = np.array(values_buf, dtype=np.float32)
        advantages = returns - values_arr
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        b_states = torch.tensor(np.array(states_buf), dtype=torch.float32)
        b_actions = torch.tensor(np.array(actions_buf), dtype=torch.int64)
        b_old_logps = torch.tensor(np.array(old_logps_buf), dtype=torch.float32)
        b_returns = torch.tensor(returns, dtype=torch.float32)
        b_advantages = torch.tensor(advantages, dtype=torch.float32)

        for _ in range(epochs):
            perm = np.random.permutation(steps_per_update)
            for start in range(0, steps_per_update, minibatch_size):
                idx = perm[start : start + minibatch_size]

                logits, pred_values = net(b_states[idx])
                dist = Categorical(logits=logits)
                new_logps = dist.log_prob(b_actions[idx])
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logps - b_old_logps[idx])
                adv_mb = b_advantages[idx]

                unclipped = ratio * adv_mb
                clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_mb
                policy_loss = -torch.min(unclipped, clipped).mean()

                value_loss = 0.5 * ((pred_values - b_returns[idx]) ** 2).mean()
                total_loss = policy_loss + value_loss - 0.01 * entropy

                optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), max_norm=0.5)
                optimizer.step()

        if upd % 25 == 0 and len(ep_scores) > 0:
            avg_25 = float(np.mean(ep_scores[-25:]))
            print(f"Update {upd:3d} | Last 25 Episodes Avg Step Survived: {avg_25:.2f}")
            if avg_25 > best_avg_25:
                best_avg_25 = avg_25
                torch.save(net.state_dict(), "cartpole_best.pt")

    torch.save(net.state_dict(), "cartpole2.pt")
    print("Saved trained weights to cartpole2.pt (and best run to cartpole_best.pt)")


if __name__ == "__main__":
    train_from_scratch()