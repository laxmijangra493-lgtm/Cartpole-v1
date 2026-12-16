# CartPole Physics & Reinforcement Learning (PyTorch)

A lightweight, self-contained **CartPole** physics simulation and **Proximal Policy Optimization (PPO)** training pipeline written in Python and PyTorch—with zero external gym dependencies.

---

## Overview

This project simulates a rigid pole hinged to a rolling cart on a 1D track (`[-2.4, 2.4]`) and trains a neural network policy to keep the pole balanced upright (`theta` within `±12°`) while surviving up to `500` steps (`10` seconds at `dt = 0.02s`).

### Key Components

- **`CartPolePhysicsSim`**: Simulates coupled cart-pole dynamics using semi-implicit Euler integration (`dt = 0.02s`), angle wrapping (`[-π, π]`), termination/truncation checks, and step rewards.
- **`PolicyValueNet`**: Shared two-layer `Tanh` backbone (`64` hidden units) feeding two heads:
  - **Policy head**: Outputs action logits over discrete left (`0`) and right (`1`) forces (`±10.0`).
  - **Value head**: Estimates expected discounted return `V(s)` for advantage calculation.
- **`train_from_scratch`**: Collects `1024`-step rollouts, computes discounted returns with terminal-aware bootstrapping, normalizes advantages, and runs clipped PPO updates (`clip_eps = 0.2`), value loss, entropy regularization, and gradient clipping.

---

## Project Structure

```text
.
├── train_cartpole.py      # Physics simulator, network, and PPO training loop
├── cartpole_best.pt       # Saved weights for best rolling 25-episode average (generated)
├── cartpole2.pt           # Saved weights at end of training (generated)
└── README.md
