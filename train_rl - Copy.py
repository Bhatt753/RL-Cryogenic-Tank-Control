import numpy as np
import matplotlib.pyplot as plt
from tank_env import TankEnv

# ── Setup Environment ─────────────────────────────────────────
env = TankEnv()

# ── Q-Table Setup ─────────────────────────────────────────────
# State space: h from 0 to 2m (step 0.1) = 21 values
#              error from -1 to 1 (step 0.1) = 21 values
# Action space: 10 discrete Qin values

h_bins    = np.round(np.arange(0.0, 2.1, 0.1), 1)   # 21 values
e_bins    = np.round(np.arange(-1.0, 1.1, 0.1), 1)  # 21 values
n_actions = env.n_actions                             # 10 actions

# Q-table: rows = states, cols = actions
# Shape: (21 h values, 21 error values, 10 actions)
Q = np.zeros((len(h_bins), len(e_bins), n_actions))

print(f"Q-table shape: {Q.shape}")
print(f"Total states: {len(h_bins) * len(e_bins)}")
print(f"Total actions: {n_actions}")

# ── Helper: Convert state to Q-table index ────────────────────
def state_to_index(state):
    h, e = state

    # Find closest bin index
    h_idx = np.argmin(np.abs(h_bins - float(h)))
    e_idx = np.argmin(np.abs(e_bins - float(e)))

    return h_idx, e_idx

# ── Q-Learning Hyperparameters ────────────────────────────────
alpha   = 0.1    # Learning rate: how fast to update Q values
gamma   = 0.95   # Discount factor: how much future rewards matter
epsilon = 1.0    # Exploration rate: 1.0 = fully random at start
epsilon_min = 0.01
epsilon_decay = 0.995  # Reduce exploration each episode

n_episodes = 3000  # Number of training episodes

# ── Storage for tracking progress ────────────────────────────
rewards_per_episode = []

# ── Training Loop ─────────────────────────────────────────────
print("\nTraining started...")

for episode in range(n_episodes):
    state = env.reset()
    total_reward = 0
    done = False

    while not done:

        # ── Epsilon-Greedy Action Selection ───────────────────
        # Explore: pick random action
        # Exploit: pick best known action from Q-table
        if np.random.random() < epsilon:
            action = np.random.randint(n_actions)   # Random
        else:
            h_idx, e_idx = state_to_index(state)
            action = np.argmax(Q[h_idx, e_idx])     # Best known

        # ── Take action in environment ────────────────────────
        next_state, reward, done = env.step(action)
        total_reward += reward

        # ── Q-Table Update (Bellman Equation) ─────────────────
        h_idx,  e_idx  = state_to_index(state)
        nh_idx, ne_idx = state_to_index(next_state)

        # Current Q value
        current_Q = Q[h_idx, e_idx, action]

        # Best future Q value
        max_future_Q = np.max(Q[nh_idx, ne_idx])

        # Update rule: Q = Q + alpha*(reward + gamma*maxQ - Q)
        Q[h_idx, e_idx, action] = current_Q + alpha * (
            reward + gamma * max_future_Q - current_Q
        )

        state = next_state

    # Decay epsilon (explore less as agent learns more)
    epsilon = max(epsilon_min, epsilon * epsilon_decay)
    rewards_per_episode.append(total_reward)

    # Print progress every 500 episodes
    if (episode + 1) % 500 == 0:
        avg = np.mean(rewards_per_episode[-500:])
        print(f"Episode {episode+1}/{n_episodes} | "
              f"Avg Reward: {avg:.2f} | "
              f"Epsilon: {epsilon:.3f}")

print("\nTraining complete!")

# ── Plot Training Progress ────────────────────────────────────
plt.figure(figsize=(10, 4))
# Smooth the rewards for better visualization
window = 100
smoothed = np.convolve(rewards_per_episode,
                       np.ones(window)/window, mode='valid')
plt.plot(smoothed, 'b-', label='Avg Reward (smoothed)')
plt.xlabel('Episode')
plt.ylabel('Total Reward')
plt.title('RL Agent Training Progress')
plt.legend()
plt.grid(True)
plt.show()

# ── Save Q-table for later use ────────────────────────────────
np.save('q_table.npy', Q)
print("Q-table saved as q_table.npy")