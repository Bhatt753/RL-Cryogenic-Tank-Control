import numpy as np
import matplotlib.pyplot as plt

# ── Tank Parameters ──────────────────────────────────────────
A = 1.0
R = 1.0
dt = 0.01
t_end = 10.0

# ── PID Gains (from your DA1) ────────────────────────────────
Kp = 350
Ki = 300
Kd = 50

# ── Initial Conditions ───────────────────────────────────────
h = 0.0
h_ref = 1.0

# ── PID memory variables ─────────────────────────────────────
integral = 0.0
prev_error = 0.0

# ── Time array ───────────────────────────────────────────────
time = np.arange(0, t_end, dt)

# ── Storage ──────────────────────────────────────────────────
h_history = []
qin_history = []

# ── Simulation Loop ──────────────────────────────────────────
for t in time:

    # Calculate error
    error = h_ref - h

    # PID formula
    integral = integral + error * dt
    derivative = (error - prev_error) / dt
    Qin = Kp*error + Ki*integral + Kd*derivative

    # Clamp Qin between 0 and 5 (physical limit of pump)
    Qin = np.clip(Qin, 0.0, 5.0)

    # Tank dynamics (your DA1 equation)
    dhdt = (1/A)*Qin - (1/(A*R))*h
    h = h + dhdt * dt

    # Save
    prev_error = error
    h_history.append(h)
    qin_history.append(Qin)

# ── Plot ──────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))

ax1.plot(time, h_history, 'b-', label='Liquid Level h(t)')
ax1.axhline(y=h_ref, color='r', linestyle='--', label='Target = 1.0 m')
ax1.set_ylabel('Liquid Level [m]')
ax1.set_title('PID Controlled Tank — Baseline')
ax1.legend()
ax1.grid(True)

ax2.plot(time, qin_history, 'g-', label='Qin (pump flow)')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Qin [m³/s]')
ax2.set_title('PID Control Signal')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()