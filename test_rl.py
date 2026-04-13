import numpy as np
import matplotlib.pyplot as plt
from tank_env import TankEnv

# ── Load trained Q-table ──────────────────────────────────────
Q = np.load('q_table.npy')
env = TankEnv()

# ── Same bins as training ─────────────────────────────────────
h_bins = np.round(np.arange(0.0, 2.1, 0.1), 1)
e_bins = np.round(np.arange(-1.0, 1.1, 0.1), 1)

def state_to_index(state):
    h, e = state
    h_idx = np.argmin(np.abs(h_bins - float(h)))
    e_idx = np.argmin(np.abs(e_bins - float(e)))
    return h_idx, e_idx

# ── Run trained agent (NO random actions) ────────────────────
state = env.reset()
done = False

h_history   = []
qin_history = []
time_history = []

print("Testing trained RL agent...")
print(f"{'Time':>6} | {'Level h(t)':>10} | {'Qin':>8} | {'Error':>8}")
print("-" * 45)

while not done:
    # Always pick BEST action from Q-table (no exploration)
    h_idx, e_idx = state_to_index(state)
    action = np.argmax(Q[h_idx, e_idx])
    Qin = env.actions[action]

    next_state, reward, done = env.step(action)

    h_history.append(env.h)
    qin_history.append(Qin)
    time_history.append(env.t)

    # Print every 50 steps
    if len(h_history) % 50 == 0:
        error = abs(1.0 - env.h)
        print(f"{env.t:>6.2f} | {env.h:>10.4f} | "
              f"{Qin:>8.3f} | {error:>8.4f}")

    state = next_state

print("\nFinal level:", round(env.h, 4), "m")
print("Target was:  1.0000 m")
print("Final error:", round(abs(1.0 - env.h), 4), "m")

# ── Plot RL Agent Performance ─────────────────────────────────
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))

ax1.plot(time_history, h_history, 'b-',
         linewidth=2, label='RL Agent Level h(t)')
ax1.axhline(y=1.0, color='r', linestyle='--',
            linewidth=1.5, label='Target = 1.0 m')
ax1.set_ylabel('Liquid Level [m]')
ax1.set_title('RL Agent — Trained Performance')
ax1.legend()
ax1.grid(True)
ax1.set_ylim(-0.1, 2.1)

ax2.plot(time_history, qin_history, 'g-',
         linewidth=2, label='Qin (pump flow)')
ax2.axhline(y=1.0, color='orange', linestyle='--',
            linewidth=1, label='Steady state Qin=1.0')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Qin [m³/s]')
ax2.set_title('RL Agent Control Signal')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()