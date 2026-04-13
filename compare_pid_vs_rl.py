import numpy as np
import matplotlib.pyplot as plt
from tank_env import TankEnv

# ════════════════════════════════════════════════════
# SECTION 1: RUN PID CONTROLLER
# ════════════════════════════════════════════════════
A = 1.0;  R = 1.0;  dt = 0.05
Kp = 350; Ki = 300; Kd = 50
h_ref = 1.0

h = 0.0
integral = 0.0
prev_error = 0.0

pid_h   = []
pid_qin = []
pid_time = []

t = 0.0
while t <= 10.0:
    error = h_ref - h
    integral += error * dt
    derivative = (error - prev_error) / dt
    Qin = Kp*error + Ki*integral + Kd*derivative
    Qin = np.clip(Qin, 0.0, 3.0)

    dhdt = (1/A)*Qin - (1/(A*R))*h
    h = h + dhdt * dt
    h = np.clip(h, 0.0, 2.0)

    pid_h.append(h)
    pid_qin.append(Qin)
    pid_time.append(t)
    prev_error = error
    t += dt

# ════════════════════════════════════════════════════
# SECTION 2: RUN RL AGENT
# ════════════════════════════════════════════════════
Q = np.load('q_table.npy')
env = TankEnv()

h_bins = np.round(np.arange(0.0, 2.1, 0.1), 1)
e_bins = np.round(np.arange(-1.0, 1.1, 0.1), 1)

def state_to_index(state):
    h, e = state
    h_idx = np.argmin(np.abs(h_bins - float(h)))
    e_idx = np.argmin(np.abs(e_bins - float(e)))
    return h_idx, e_idx

state = env.reset()
done  = False
rl_h  = []
rl_qin = []
rl_time = []

while not done:
    h_idx, e_idx = state_to_index(state)
    action = np.argmax(Q[h_idx, e_idx])
    Qin = env.actions[action]
    next_state, reward, done = env.step(action)
    rl_h.append(env.h)
    rl_qin.append(Qin)
    rl_time.append(env.t)
    state = next_state

# ════════════════════════════════════════════════════
# SECTION 3: CALCULATE METRICS
# ════════════════════════════════════════════════════
def get_metrics(h_list, time_list, target=1.0):
    h_arr = np.array(h_list)
    t_arr = np.array(time_list)

    # Overshoot
    overshoot = max(0, (np.max(h_arr) - target) / target * 100)

    # Rise time (10% to 90% of target)
    try:
        t10 = t_arr[np.argmax(h_arr >= 0.1 * target)]
        t90 = t_arr[np.argmax(h_arr >= 0.9 * target)]
        rise_time = t90 - t10
    except:
        rise_time = float('nan')

    # Settling time (within 2% of target)
    settled = np.where(np.abs(h_arr - target) <= 0.02 * target)[0]
    settling_time = t_arr[settled[0]] if len(settled) > 0 else float('nan')

    # Steady state error (last 20% of time)
    last = h_arr[int(0.8*len(h_arr)):]
    ss_error = abs(np.mean(last) - target)

    # Pump smoothness (total variation — lower = smoother)
    return overshoot, rise_time, settling_time, ss_error

pid_metrics = get_metrics(pid_h, pid_time)
rl_metrics  = get_metrics(rl_h,  rl_time)

labels = ['Overshoot (%)', 'Rise Time (s)',
          'Settling Time (s)', 'Steady-State Error']

print("\n" + "="*55)
print(f"{'Metric':<22} {'PID':>12} {'RL Agent':>12}")
print("="*55)
for i, label in enumerate(labels):
    print(f"{label:<22} {pid_metrics[i]:>12.4f} "
          f"{rl_metrics[i]:>12.4f}")
print("="*55)

# ════════════════════════════════════════════════════
# SECTION 4: COMPARISON PLOTS
# ════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle('PID vs RL Agent — Full Comparison',
             fontsize=14, fontweight='bold')

# ── Plot 1: Level comparison ──────────────────────────────────
ax = axes[0, 0]
ax.plot(pid_time, pid_h, 'b-',  linewidth=2, label='PID')
ax.plot(rl_time,  rl_h,  'r-',  linewidth=2, label='RL Agent')
ax.axhline(y=1.0, color='k', linestyle='--',
           linewidth=1, label='Target')
ax.set_title('Liquid Level Response')
ax.set_xlabel('Time (s)')
ax.set_ylabel('Level h(t) [m]')
ax.legend(); ax.grid(True)

# ── Plot 2: Pump signal comparison ───────────────────────────
ax = axes[0, 1]
ax.plot(pid_time, pid_qin, 'b-', linewidth=1.5, label='PID Qin')
ax.plot(rl_time,  rl_qin,  'r-', linewidth=1.5, label='RL Qin')
ax.set_title('Control Signal (Pump Flow)')
ax.set_xlabel('Time (s)')
ax.set_ylabel('Qin [m³/s]')
ax.legend(); ax.grid(True)

# ── Plot 3: Zoom — first 2 seconds ───────────────────────────
ax = axes[1, 0]
pid_t = np.array(pid_time); pid_ha = np.array(pid_h)
rl_t  = np.array(rl_time);  rl_ha  = np.array(rl_h)

ax.plot(pid_t[pid_t<=2], pid_ha[pid_t<=2],
        'b-', linewidth=2, label='PID')
ax.plot(rl_t[rl_t<=2],   rl_ha[rl_t<=2],
        'r-', linewidth=2, label='RL Agent')
ax.axhline(y=1.0, color='k', linestyle='--', linewidth=1)
ax.set_title('Zoom: First 2 Seconds')
ax.set_xlabel('Time (s)')
ax.set_ylabel('Level h(t) [m]')
ax.legend(); ax.grid(True)

# ── Plot 4: Metrics bar chart ─────────────────────────────────
ax = axes[1, 1]
x = np.arange(len(labels))
width = 0.35
bars1 = ax.bar(x - width/2, pid_metrics, width,
               label='PID', color='blue', alpha=0.7)
bars2 = ax.bar(x + width/2, rl_metrics,  width,
               label='RL Agent', color='red', alpha=0.7)
ax.set_title('Performance Metrics Comparison')
ax.set_xticks(x)
ax.set_xticklabels(['Overshoot', 'Rise Time',
                    'Settling', 'SS Error'], fontsize=9)
ax.legend(); ax.grid(True, axis='y')

plt.tight_layout()
plt.show()