import numpy as np
import matplotlib.pyplot as plt

# ════════════════════════════════════════════════════
# PARAMETERS
# ════════════════════════════════════════════════════
A = 1.0; R = 1.0; dt = 0.05
h_ref = 1.0

# Noise level (how shaky the sensor is)
NOISE_STD = 0.02        # +-0.02m sensor noise

# Disturbance settings
DISTURBANCE_TIME = 5.0  # at t=5s, disturbance hits
DISTURBANCE_SIZE = 0.3  # level suddenly drops 0.3m

np.random.seed(42)      # same random numbers every run

# ════════════════════════════════════════════════════
# SECTION 1: PID WITH NOISE + DISTURBANCE
# ════════════════════════════════════════════════════
Kp = 350; Ki = 300; Kd = 50

h = 0.0
integral = 0.0
prev_error = 0.0

pid_h_real    = []   # actual level
pid_h_sensed  = []   # what sensor reports (noisy)
pid_qin       = []
times         = []

t = 0.0
while t <= 10.0:

    # Disturbance at t=5s
    if abs(t - DISTURBANCE_TIME) < dt/2:
        h = h - DISTURBANCE_SIZE
        h = max(h, 0.0)
        print(f"[DISTURBANCE] Hit at t={t:.2f}s!")
        print(f"   Level dropped to {h:.3f}m")

    # Sensor reads level WITH noise
    noise = np.random.normal(0, NOISE_STD)
    h_measured = h + noise
    h_measured = np.clip(h_measured, 0.0, 2.0)

    # PID uses NOISY measurement
    error = h_ref - h_measured
    integral += error * dt
    derivative = (error - prev_error) / dt
    Qin = Kp*error + Ki*integral + Kd*derivative
    Qin = np.clip(Qin, 0.0, 5.0)

    # Real tank physics
    dhdt = (1/A)*Qin - (1/(A*R))*h
    h = h + dhdt * dt
    h = np.clip(h, 0.0, 2.0)

    # Save data
    pid_h_real.append(h)
    pid_h_sensed.append(h_measured)
    pid_qin.append(Qin)
    times.append(t)

    prev_error = error
    t += dt

# ════════════════════════════════════════════════════
# SECTION 2: RL AGENT WITH NOISE + DISTURBANCE
# ════════════════════════════════════════════════════
Q = np.load('q_table.npy')

h_bins = np.round(np.arange(0.0, 2.1, 0.1), 1)
e_bins = np.round(np.arange(-1.0, 1.1, 0.1), 1)
actions = np.linspace(0.0, 3.0, 10)

np.random.seed(42)      # same noise as PID (fair test!)

def state_to_index(h_val, target):
    e_val = target - h_val
    h_idx = np.argmin(np.abs(h_bins - round(float(h_val), 1)))
    e_idx = np.argmin(np.abs(e_bins - round(float(e_val), 1)))
    return h_idx, e_idx

h = 0.0
rl_h_real   = []
rl_h_sensed = []
rl_qin      = []

t = 0.0
while t <= 10.0:

    # Same disturbance at t=5s
    if abs(t - DISTURBANCE_TIME) < dt/2:
        h = h - DISTURBANCE_SIZE
        h = max(h, 0.0)

    # Sensor noise
    noise = np.random.normal(0, NOISE_STD)
    h_measured = h + noise
    h_measured = np.clip(h_measured, 0.0, 2.0)

    # RL uses NOISY measurement
    h_idx, e_idx = state_to_index(h_measured, h_ref)
    action = np.argmax(Q[h_idx, e_idx])
    Qin = actions[action]

    # Real tank physics
    dhdt = (1/A)*Qin - (1/(A*R))*h
    h = h + dhdt * dt
    h = np.clip(h, 0.0, 2.0)

    rl_h_real.append(h)
    rl_h_sensed.append(h_measured)
    rl_qin.append(Qin)

    t += dt

# ════════════════════════════════════════════════════
# SECTION 3: CALCULATE RECOVERY METRICS
# ════════════════════════════════════════════════════
times_arr = np.array(times)
pid_arr   = np.array(pid_h_real)
rl_arr    = np.array(rl_h_real)

# Find disturbance index
dist_idx = np.argmin(np.abs(times_arr - DISTURBANCE_TIME))

# Recovery time = how long to get back within 0.05m of target
def recovery_time(h_arr, times_arr, dist_idx, target=1.0):
    after   = h_arr[dist_idx:]
    after_t = times_arr[dist_idx:]
    recovered = np.where(np.abs(after - target) < 0.05)[0]
    if len(recovered) > 0:
        return after_t[recovered[0]] - times_arr[dist_idx]
    return float('nan')

pid_recovery = recovery_time(pid_arr, times_arr, dist_idx)
rl_recovery  = recovery_time(rl_arr,  times_arr, dist_idx)

# Steady state error after disturbance
pid_ss = abs(np.mean(pid_arr[int(0.9*len(pid_arr)):]) - h_ref)
rl_ss  = abs(np.mean(rl_arr[int(0.9*len(rl_arr)):])  - h_ref)

print("\n" + "="*50)
print(f"{'Metric':<25} {'PID':>10} {'RL':>10}")
print("="*50)
print(f"{'Recovery Time (s)':<25} {pid_recovery:>10.3f} "
      f"{rl_recovery:>10.3f}")
print(f"{'SS Error after dist.':<25} {pid_ss:>10.4f} "
      f"{rl_ss:>10.4f}")
print("="*50)

# ════════════════════════════════════════════════════
# SECTION 4: PLOTTING
# ════════════════════════════════════════════════════
fig, axes = plt.subplots(3, 1, figsize=(12, 10))
fig.suptitle(
    'PID vs RL Agent - With Sensor Noise + Disturbance',
    fontsize=13, fontweight='bold'
)

# Plot 1: PID response
ax1 = axes[0]
ax1.plot(times, pid_h_real,   'b-',
         linewidth=2,   label='PID - Real Level')
ax1.plot(times, pid_h_sensed, 'b--',
         linewidth=0.8, alpha=0.5,
         label='PID - Sensor (noisy)')
ax1.axhline(y=h_ref, color='k',
            linestyle='--', linewidth=1,
            label='Target')
ax1.axvline(x=DISTURBANCE_TIME, color='red',
            linestyle=':', linewidth=2,
            label='[D] Disturbance at t=5s')
ax1.set_ylabel('Level [m]')
ax1.set_title(f'PID Controller  |  '
              f'Recovery: {pid_recovery:.3f}s  |  '
              f'SS Error: {pid_ss:.4f}m')
ax1.legend(loc='upper right', fontsize=8)
ax1.set_ylim(-0.1, 2.0)
ax1.grid(True)

# Plot 2: RL response
ax2 = axes[1]
ax2.plot(times, rl_h_real,   'r-',
         linewidth=2,   label='RL - Real Level')
ax2.plot(times, rl_h_sensed, 'r--',
         linewidth=0.8, alpha=0.5,
         label='RL - Sensor (noisy)')
ax2.axhline(y=h_ref, color='k',
            linestyle='--', linewidth=1,
            label='Target')
ax2.axvline(x=DISTURBANCE_TIME, color='red',
            linestyle=':', linewidth=2,
            label='[D] Disturbance at t=5s')
ax2.set_ylabel('Level [m]')
ax2.set_title(f'RL Agent  |  '
              f'Recovery: {rl_recovery:.3f}s  |  '
              f'SS Error: {rl_ss:.4f}m')
ax2.legend(loc='upper right', fontsize=8)
ax2.set_ylim(-0.1, 2.0)
ax2.grid(True)

# Plot 3: Pump signals
ax3 = axes[2]
ax3.plot(times, pid_qin, 'b-',
         linewidth=1.5, alpha=0.8,
         label='PID Pump')
ax3.plot(times, rl_qin,  'r-',
         linewidth=1.5, alpha=0.8,
         label='RL Pump')
ax3.axvline(x=DISTURBANCE_TIME, color='red',
            linestyle=':', linewidth=2,
            label='[D] Disturbance at t=5s')
ax3.set_ylabel('Qin [m3/s]')
ax3.set_xlabel('Time (s)')
ax3.set_title('Pump Response to Disturbance')
ax3.legend(loc='upper right', fontsize=8)
ax3.grid(True)

plt.tight_layout()
plt.show()