import numpy as np
import matplotlib.pyplot as plt

#Tank Parameters
A = 1.0       # Cross-sectional area (m²)
R = 1.0       # Hydraulic resistance (m/(m³/s))
dt = 0.01     # Time step (seconds)
t_end = 10.0  # Simulate for 10 seconds

#Initial Conditions
h = 0.0       # Starting liquid level (m)
h_ref = 1.0   # Target level (m) — same as your DA setpoint

#Fixed inlet flow (open-loop, no controller yet)
Qin = 1.0     # Constant inlet flow (m³/s)

#Time array
time = np.arange(0, t_end, dt)

#Storage for results
h_history = []

#Simulation Loop
for t in time:

    #  equation: dh/dt = (1/A)*Qin - (1/A*R)*h
    dhdt = (1/A) * Qin - (1/(A*R)) * h

    # Update level using Euler method (simple integration)
    h = h + dhdt * dt

    # Save result
    h_history.append(h)

# ── Plot Results ─────────────────────────────────────────────
plt.figure(figsize=(10, 5))
plt.plot(time, h_history, 'b-', label='Liquid Level h(t)')
plt.axhline(y=h_ref, color='r', linestyle='--', label='Target = 1.0 m')
plt.xlabel('Time (s)')
plt.ylabel('Liquid Level h(t) [m]')
plt.title('Open-Loop Tank Simulation — No Controller')
plt.legend()
plt.grid(True)
plt.show()