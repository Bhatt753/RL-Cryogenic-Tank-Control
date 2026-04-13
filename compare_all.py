import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import DQN
from deep_tank_env import DeepTankEnv

# ════════════════════════════════════════════════════
# LOAD TRAINED DQN MODEL
# ════════════════════════════════════════════════════
model = DQN.load("dqn_tank_model")
print("DQN model loaded!")

# ════════════════════════════════════════════════════
# SIMULATION FUNCTION — PID
# ════════════════════════════════════════════════════
def run_pid(target, noise_std=0.02, dist_size=0.3):
    A=1.0; R=1.0; dt=0.05
    Kp=350; Ki=300; Kd=50
    h=0.0; integral=0.0; prev_error=0.0
    np.random.seed(42)
    dist_applied = False

    h_hist=[]; q_hist=[]; t_hist=[]
    t=0.0
    while t <= 10.0:
        # Disturbance at t=5s
        if not dist_applied and abs(t-5.0) < dt/2:
            h = max(h - dist_size, 0.0)
            dist_applied = True

        # Sensor noise
        noise = np.random.normal(0, noise_std)
        h_meas = np.clip(h + noise, 0.0, 2.0)

        # PID
        error = target - h_meas
        integral += error * dt
        derivative = (error - prev_error) / dt
        Qin = np.clip(
            Kp*error + Ki*integral + Kd*derivative,
            0.0, 5.0
        )

        # Tank physics
        dhdt = (1/A)*Qin - (1/(A*R))*h
        h = np.clip(h + dhdt*dt, 0.0, 2.0)

        h_hist.append(h)
        q_hist.append(Qin)
        t_hist.append(t)
        prev_error = error
        t += dt

    return np.array(t_hist), np.array(h_hist), \
           np.array(q_hist)

# ════════════════════════════════════════════════════
# SIMULATION FUNCTION — DQN
# ════════════════════════════════════════════════════
def run_dqn(target, noise_std=0.02, dist_size=0.3):
    env = DeepTankEnv()
    env.noise_std = noise_std
    env.disturbance_on = True
    env.dist_time = 5.0
    env.disturbance_size = dist_size

    obs, _ = env.reset()
    env.h = 0.0
    env.h_ref = target
    env.dist_applied = False
    obs = env._get_obs()

    h_hist=[]; q_hist=[]; t_hist=[]
    done=False; truncated=False

    while not done and not truncated:
        action, _ = model.predict(
            obs, deterministic=True
        )
        Qin = env.actions[int(action)]
        obs, reward, done, truncated, _ = env.step(
            int(action)
        )
        h_hist.append(env.h)
        q_hist.append(Qin)
        t_hist.append(env.t)

    return np.array(t_hist), np.array(h_hist), \
           np.array(q_hist)

# ════════════════════════════════════════════════════
# GET METRICS
# ════════════════════════════════════════════════════
def get_metrics(h_arr, t_arr, target):
    overshoot = max(
        0, (np.max(h_arr)-target)/target*100
    )
    ss_error = abs(
        np.mean(h_arr[int(0.8*len(h_arr)):]) - target
    )
    settled = np.where(
        np.abs(h_arr-target) <= 0.05*target
    )[0]
    settling = t_arr[settled[0]] \
        if len(settled) > 0 else float('nan')
    return overshoot, ss_error, settling

# ════════════════════════════════════════════════════
# RUN COMPARISON FOR MULTIPLE TARGETS
# ════════════════════════════════════════════════════
targets = [0.5, 1.0, 1.5]
noise  = 0.02
dist   = 0.3

print("\n" + "="*65)
print(f"{'Target':<8}{'Metric':<20}"
      f"{'PID':>12}{'DQN':>12}")
print("="*65)

fig, axes = plt.subplots(
    len(targets), 2,
    figsize=(14, 4*len(targets))
)
fig.suptitle(
    'PID vs Deep RL (DQN) - Multiple Targets '
    'with Noise + Disturbance',
    fontsize=13, fontweight='bold'
)

for i, target in enumerate(targets):
    # Run both
    t_p, h_p, q_p = run_pid(target, noise, dist)
    t_r, h_r, q_r = run_dqn(target, noise, dist)

    # Metrics
    p_os, p_ss, p_st = get_metrics(h_p, t_p, target)
    r_os, r_ss, r_st = get_metrics(h_r, t_r, target)

    print(f"\nTarget = {target}m:")
    print(f"{'':8}{'Overshoot':<20}"
          f"{p_os:>11.1f}%{r_os:>11.1f}%")
    print(f"{'':8}{'SS Error':<20}"
          f"{p_ss:>12.4f}{r_ss:>12.4f}")
    print(f"{'':8}{'Settling Time':<20}"
          f"{p_st:>11.3f}s{r_st:>11.3f}s")

    # Plot level
    ax1 = axes[i, 0]
    ax1.plot(t_p, h_p, 'b-',
             linewidth=2, label='PID')
    ax1.plot(t_r, h_r, 'r-',
             linewidth=2, label='DQN (Deep RL)')
    ax1.axhline(y=target, color='k',
                linestyle='--', linewidth=1.5,
                label=f'Target={target}m')
    ax1.axvline(x=5.0, color='orange',
                linestyle=':', linewidth=2,
                label='Disturbance')
    ax1.set_title(f'Level Response — Target={target}m')
    ax1.set_ylabel('Level h(t) [m]')
    ax1.set_ylim(-0.1, 2.1)
    ax1.legend(fontsize=8)
    ax1.grid(True)

    # Plot pump
    ax2 = axes[i, 1]
    ax2.plot(t_p, q_p, 'b-',
             linewidth=1.5, label='PID Pump')
    ax2.plot(t_r, q_r, 'r-',
             linewidth=1.5, label='DQN Pump')
    ax2.axvline(x=5.0, color='orange',
                linestyle=':', linewidth=2,
                label='Disturbance')
    ax2.set_title(f'Pump Signal — Target={target}m')
    ax2.set_ylabel('Qin [m3/s]')
    ax2.legend(fontsize=8)
    ax2.grid(True)

    if i == len(targets)-1:
        ax1.set_xlabel('Time (s)')
        ax2.set_xlabel('Time (s)')

print("\n" + "="*65)
plt.tight_layout()
plt.show()