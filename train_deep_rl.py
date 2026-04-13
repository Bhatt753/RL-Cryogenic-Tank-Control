import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.env_checker import check_env
from deep_tank_env import DeepTankEnv
import matplotlib.pyplot as plt

print("="*50)
print("Deep RL (DQN) Training - LH2 Tank Control")
print("Trained WITH noise + disturbance!")
print("="*50)

# ── Create environment ────────────────────────────────────────
env = DeepTankEnv()

# Check environment
print("\nChecking environment...")
check_env(env)
print("Environment OK!")

# ── Create DQN Agent ──────────────────────────────────────────
print("\nCreating DQN agent with neural network...")

model = DQN(
    policy="MlpPolicy",
    env=env,
    learning_rate=1e-3,
    batch_size=64,
    buffer_size=50000,
    learning_starts=1000,
    gamma=0.95,
    exploration_fraction=0.3,
    exploration_final_eps=0.02,
    train_freq=4,
    target_update_interval=500,
    verbose=1,
    policy_kwargs=dict(
        net_arch=[64, 64]
    )
)

print("\nNeural Network:")
print("Input:   3 neurons (h, error, target)")
print("Hidden1: 64 neurons")
print("Hidden2: 64 neurons")
print("Output:  10 neurons (Q per action)")

# ── Train ─────────────────────────────────────────────────────
print("\nTraining started...")
print("Training WITH noise and disturbances")
print("Takes 3-5 minutes...\n")

model.learn(
    total_timesteps=200000,
    progress_bar=True
)

print("\nTraining complete!")
model.save("dqn_tank_model")
print("Model saved!")

# ── Test on multiple targets ──────────────────────────────────
print("\n" + "="*50)
print("Testing on different targets with noise:")
print("="*50)

test_targets = [0.5, 0.8, 1.0, 1.2, 1.5]

for target in test_targets:
    test_env = DeepTankEnv()
    test_env.disturbance_on = False  # Clean test first
    test_env.noise_std = 0.02

    obs, _ = test_env.reset()
    test_env.h = 0.0
    test_env.h_ref = target
    obs = test_env._get_obs()

    h_history = []
    done = False
    truncated = False

    while not done and not truncated:
        action, _ = model.predict(
            obs, deterministic=True
        )
        obs, reward, done, truncated, _ = test_env.step(
            int(action)
        )
        h_history.append(test_env.h)

    h_arr = np.array(h_history)
    final_error = abs(h_arr[-1] - target)
    overshoot = max(
        0, (np.max(h_arr) - target)/target*100
    )

    status = "PASS" if final_error < 0.05 else "FAIL"
    print(f"[{status}] Target={target}m | "
          f"Final={h_arr[-1]:.3f}m | "
          f"Error={final_error:.4f}m | "
          f"Overshoot={overshoot:.1f}%")

print("\nDQN ready!")