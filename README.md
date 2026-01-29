# Deep Q-Network (DQN) for LunarLander-v3
*this readme was authored by chatgpt based on `lunar_lander.py`*

This project implements a **Deep Q-Network (DQN)** agent from scratch using **TensorFlow / Keras** to solve the `LunarLander-v3` environment from **Gymnasium**.  
The implementation closely follows the classic DQN algorithm with **experience replay**, **target networks**, and **ε-greedy exploration**.

The code is largely adapted and extended from concepts taught in **Andrew Ng’s Machine Learning Specialization (Coursera)**, with additional engineering for clarity and experimentation.

---

## 🚀 Features

- Gymnasium `LunarLander-v3` environment
- Fully connected Deep Q-Network (MLP)
- Target network with **soft updates**
- Experience replay buffer using `deque`
- ε-greedy exploration with decay
- Mini-batch training with MSE loss
- Video generation of trained agent
- Training progress visualization (rolling mean)
- Model saving & inference playback

---

## 🧠 Algorithm Overview

The agent learns an approximation of the optimal action-value function:

\[
Q(s, a) \approx \mathbb{E}\left[\sum_{t=0}^{\infty} \gamma^t r_t \mid s_0=s, a_0=a\right]
\]

### Key Components

| Component | Description |
|---------|-------------|
| **Q-Network** | Predicts Q-values for each action |
| **Target Network** | Stabilizes training by slowly tracking Q-network |
| **Replay Buffer** | Breaks correlation between sequential experiences |
| **ε-Greedy Policy** | Balances exploration vs exploitation |
| **Soft Updates** | Prevents oscillations during training |

---

## 🏗️ Network Architecture

```text
Input: 8-dimensional state vector
↓
Dense(64, ReLU)
↓
Dense(64, ReLU)
↓
Dense(4, Linear) → Q-values
