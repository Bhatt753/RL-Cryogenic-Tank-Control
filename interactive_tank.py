import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from tank_env import TankEnv

# ════════════════════════════════════════════════════
# SETUP
# ════════════════════════════════════════════════════
Q = np.load('q_table.npy')

h_bins = np.round(np.arange(0.0, 2.1, 0.1), 1)
e_bins = np.round(np.arange(-1.0, 1.1, 0.1), 1)

def state_to_index(h_val, target):
    e_val = target - h_val
    h_idx = np.argmin(np.abs(h_bins - round(float(h_val), 1)))
    e_idx = np.argmin(np.abs(e_bins - round(float(e_val), 1)))
    return h_idx, e_idx

def run_simulation(target_level):
    """Run both PID and RL for any target level"""

    A = 1.0; R = 1.0; dt = 0.05
    Kp = 350; Ki = 300; Kd = 50

    # ── PID ──────────────────────────────────────────
    h = 0.0
    integral = 0.0
    prev_error = 0.0
    pid_h = []; pid_qin = []; times = []

    t = 0.0
    while t <= 10.0:
        error = target_level - h
        integral += error * dt
        derivative = (error - prev_error) / dt
        Qin = Kp*error + Ki*integral + Kd*derivative
        Qin = np.clip(Qin, 0.0, 5.0)
        dhdt = (1/A)*Qin - (1/(A*R))*h
        h = h + dhdt * dt
        h = np.clip(h, 0.0, 2.0)
        pid_h.append(h)
        pid_qin.append(Qin)
        times.append(t)
        prev_error = error
        t += dt

    # ── RL Agent ──────────────────────────────────────
    h_rl = 0.0
    rl_h = []; rl_qin = []
    actions = np.linspace(0.0, 3.0, 10)

    t = 0.0
    while t <= 10.0:
        h_idx, e_idx = state_to_index(h_rl, target_level)
        action = np.argmax(Q[h_idx, e_idx])
        Qin = actions[action]

        dhdt = (1/A)*Qin - (1/(A*R))*h_rl
        h_rl = h_rl + dhdt * dt
        h_rl = np.clip(h_rl, 0.0, 2.0)

        rl_h.append(h_rl)
        rl_qin.append(Qin)
        t += dt

    return times, pid_h, pid_qin, rl_h, rl_qin

# ════════════════════════════════════════════════════
# BUILD INTERACTIVE PLOT
# ════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 1, figsize=(11, 8))
plt.subplots_adjust(bottom=0.30, hspace=0.4)

fig.suptitle('🚰 Interactive Tank Controller — PID vs RL Agent',
             fontsize=13, fontweight='bold')

# Initial simulation at target = 1.0m
init_target = 1.0
times, pid_h, pid_qin, rl_h, rl_qin = run_simulation(init_target)

# ── Top plot: Level ───────────────────────────────────────────
ax1 = axes[0]
line_pid, = ax1.plot(times, pid_h,  'b-',
                     linewidth=2, label='PID')
line_rl,  = ax1.plot(times, rl_h,   'r-',
                     linewidth=2, label='RL Agent')
target_line = ax1.axhline(y=init_target, color='k',
                           linestyle='--', linewidth=1.5,
                           label=f'Target = {init_target}m')
ax1.set_ylabel('Liquid Level [m]')
ax1.set_title('Level Response')
ax1.set_ylim(-0.1, 2.2)
ax1.legend(loc='upper right')
ax1.grid(True)

# ── Bottom plot: Pump ─────────────────────────────────────────
ax2 = axes[1]
line_pid_q, = ax2.plot(times, pid_qin, 'b-',
                        linewidth=1.5, label='PID Pump')
line_rl_q,  = ax2.plot(times, rl_qin,  'r-',
                        linewidth=1.5, label='RL Pump')
ax2.set_ylabel('Qin [m³/s]')
ax2.set_xlabel('Time (s)')
ax2.set_title('Pump Flow (Control Signal)')
ax2.set_ylim(-0.1, 3.5)
ax2.legend(loc='upper right')
ax2.grid(True)

# ── Metrics text box ──────────────────────────────────────────
metrics_text = fig.text(
    0.15, 0.13,
    '',
    fontsize=10,
    fontfamily='monospace',
    bbox=dict(boxstyle='round', facecolor='lightyellow',
              alpha=0.8)
)

def update_metrics(target, pid_h, rl_h):
    pid_arr = np.array(pid_h)
    rl_arr  = np.array(rl_h)

    pid_os = max(0, (np.max(pid_arr) - target)/target*100)
    rl_os  = max(0, (np.max(rl_arr)  - target)/target*100)

    pid_ss = abs(np.mean(pid_arr[int(0.8*len(pid_arr)):]) - target)
    rl_ss  = abs(np.mean(rl_arr[int(0.8*len(rl_arr)):])  - target)

    text = (
        f"{'Metric':<18} {'PID':>8} {'RL':>10}\n"
        f"{'─'*38}\n"
        f"{'Overshoot (%)':<18} {pid_os:>8.2f} {rl_os:>10.2f}\n"
        f"{'SS Error (m)':<18} {pid_ss:>8.4f} {rl_ss:>10.4f}\n"
        f"{'Target Level':<18} {target:>8.2f} {'m':>10}"
    )
    metrics_text.set_text(text)

update_metrics(init_target, pid_h, rl_h)

# ════════════════════════════════════════════════════
# SLIDER
# ════════════════════════════════════════════════════
ax_slider = plt.axes([0.2, 0.05, 0.6, 0.03])
slider = Slider(
    ax=ax_slider,
    label='Target Level (m)',
    valmin=0.1,
    valmax=1.9,
    valinit=init_target,
    valstep=0.1,
    color='steelblue'
)

# ════════════════════════════════════════════════════
# UPDATE FUNCTION — runs when slider moves
# ════════════════════════════════════════════════════
def update(val):
    target = slider.val

    # Re-run simulation with new target
    times, pid_h, pid_qin, rl_h, rl_qin = run_simulation(target)

    # Update all plot lines
    line_pid.set_ydata(pid_h)
    line_rl.set_ydata(rl_h)
    line_pid_q.set_ydata(pid_qin)
    line_rl_q.set_ydata(rl_qin)

    # Update target line
    target_line.set_ydata([target, target])
    target_line.set_label(f'Target = {target}m')
    ax1.legend(loc='upper right')

    # Update metrics
    update_metrics(target, pid_h, rl_h)

    # Update title
    fig.suptitle(
        f'🚰 Interactive Tank — Target = {target:.1f}m',
        fontsize=13, fontweight='bold'
    )

    fig.canvas.draw_idle()

slider.on_changed(update)

# ════════════════════════════════════════════════════
# RESET BUTTON
# ════════════════════════════════════════════════════
ax_button = plt.axes([0.45, 0.10, 0.1, 0.04])
button = Button(ax_button, 'Reset to 1.0m',
                color='lightcoral', hovercolor='red')

def reset(event):
    slider.set_val(1.0)

button.on_clicked(reset)

plt.show()