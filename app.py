import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# ════════════════════════════════════════════════════
# PAGE SETUP
# ════════════════════════════════════════════════════
st.set_page_config(
    page_title="Cryogenic Tank RL Controller",
    page_icon="🧊",
    layout="wide"
)

st.title("Cryogenic Tank RL Controller")
st.markdown("### Liquid Hydrogen Level Control — PID vs RL Agent")
st.markdown("---")

# ════════════════════════════════════════════════════
# SIDEBAR CONTROLS
# ════════════════════════════════════════════════════
st.sidebar.title("Control Panel")
st.sidebar.markdown("Adjust settings and click Run")

# Target level slider
target = st.sidebar.slider(
    label="Target Level (m)",
    min_value=0.1,
    max_value=1.9,
    value=1.0,
    step=0.1
)

# Noise slider
noise_std = st.sidebar.slider(
    label="Sensor Noise Level",
    min_value=0.0,
    max_value=0.1,
    value=0.02,
    step=0.01
)

# Disturbance toggle
add_disturbance = st.sidebar.checkbox(
    "Add Disturbance at t=5s",
    value=False
)

disturbance_size = 0.0
if add_disturbance:
    disturbance_size = st.sidebar.slider(
        "Disturbance Size (m)",
        min_value=0.1,
        max_value=0.5,
        value=0.3,
        step=0.1
    )

# Controller selection
show_pid = st.sidebar.checkbox("Show PID", value=True)
show_rl  = st.sidebar.checkbox("Show RL Agent", value=True)

# Run button
run = st.sidebar.button("Run Simulation", type="primary")

# ════════════════════════════════════════════════════
# SIMULATION FUNCTIONS
# ════════════════════════════════════════════════════
def run_pid(target, noise_std, disturbance_size):
    A = 1.0; R = 1.0; dt = 0.05
    Kp = 350; Ki = 300; Kd = 50

    h = 0.0
    integral = 0.0
    prev_error = 0.0
    np.random.seed(42)

    h_real = []; h_sensed = []
    qin_list = []; times = []

    t = 0.0
    while t <= 10.0:
        if disturbance_size > 0 and abs(t - 5.0) < dt/2:
            h = max(h - disturbance_size, 0.0)

        noise = np.random.normal(0, noise_std)
        h_meas = np.clip(h + noise, 0.0, 2.0)

        error = target - h_meas
        integral += error * dt
        derivative = (error - prev_error) / dt
        Qin = np.clip(
            Kp*error + Ki*integral + Kd*derivative,
            0.0, 5.0
        )

        dhdt = (1/A)*Qin - (1/(A*R))*h
        h = np.clip(h + dhdt*dt, 0.0, 2.0)

        h_real.append(h)
        h_sensed.append(h_meas)
        qin_list.append(Qin)
        times.append(t)
        prev_error = error
        t += dt

    return np.array(times), np.array(h_real), \
           np.array(h_sensed), np.array(qin_list)

def run_rl(target, noise_std, disturbance_size):
    try:
        Q = np.load('q_table.npy')
    except:
        return None, None, None, None

    A = 1.0; R = 1.0; dt = 0.05
    h_bins  = np.round(np.arange(0.0, 2.1, 0.1), 1)
    e_bins  = np.round(np.arange(-1.0, 1.1, 0.1), 1)
    actions = np.linspace(0.0, 3.0, 10)
    np.random.seed(42)

    def get_idx(h_val, tgt):
        e_val = tgt - h_val
        hi = np.argmin(np.abs(h_bins - round(float(h_val),1)))
        ei = np.argmin(np.abs(e_bins - round(float(e_val),1)))
        return hi, ei

    h = 0.0
    h_real = []; h_sensed = []
    qin_list = []; times = []

    t = 0.0
    while t <= 10.0:
        if disturbance_size > 0 and abs(t - 5.0) < dt/2:
            h = max(h - disturbance_size, 0.0)

        noise = np.random.normal(0, noise_std)
        h_meas = np.clip(h + noise, 0.0, 2.0)

        hi, ei = get_idx(h_meas, target)
        action = np.argmax(Q[hi, ei])
        Qin = actions[action]

        dhdt = (1/A)*Qin - (1/(A*R))*h
        h = np.clip(h + dhdt*dt, 0.0, 2.0)

        h_real.append(h)
        h_sensed.append(h_meas)
        qin_list.append(Qin)
        times.append(t)
        t += dt

    return np.array(times), np.array(h_real), \
           np.array(h_sensed), np.array(qin_list)

def get_metrics(h_arr, times_arr, target):
    overshoot = max(0, (np.max(h_arr)-target)/target*100)
    ss_error  = abs(np.mean(h_arr[int(0.8*len(h_arr)):]) - target)
    settled   = np.where(np.abs(h_arr - target) <= 0.02*target)[0]
    settling  = times_arr[settled[0]] if len(settled)>0 else float('nan')
    return overshoot, ss_error, settling

# ════════════════════════════════════════════════════
# MAIN DISPLAY
# ════════════════════════════════════════════════════

# Show settings summary
col1, col2, col3 = st.columns(3)
col1.metric("Target Level", f"{target} m")
col2.metric("Noise Level",  f"{noise_std} m")
col3.metric("Disturbance",
            f"{disturbance_size} m" if add_disturbance else "None")

st.markdown("---")

if run:
    with st.spinner("Running simulation..."):

        # Run simulations
        times_p, h_p, hs_p, q_p = run_pid(
            target, noise_std, disturbance_size
        )
        times_r, h_r, hs_r, q_r = run_rl(
            target, noise_std, disturbance_size
        )

    # ── Plot level response ───────────────────────────────
    st.subheader("Liquid Level Response")
    fig1, ax1 = plt.subplots(figsize=(11, 4))

    if show_pid:
        ax1.plot(times_p, h_p, 'b-',
                 linewidth=2, label='PID')
    if show_rl and h_r is not None:
        ax1.plot(times_r, h_r, 'r-',
                 linewidth=2, label='RL Agent')

    ax1.axhline(y=target, color='k',
                linestyle='--', linewidth=1.5,
                label=f'Target = {target}m')

    if add_disturbance:
        ax1.axvline(x=5.0, color='orange',
                    linestyle=':', linewidth=2,
                    label='Disturbance at t=5s')

    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Level h(t) [m]')
    ax1.set_ylim(-0.1, 2.1)
    ax1.legend(); ax1.grid(True)
    st.pyplot(fig1)

    # ── Plot pump signal ──────────────────────────────────
    st.subheader("Pump Flow Signal (Qin)")
    fig2, ax2 = plt.subplots(figsize=(11, 3))

    if show_pid:
        ax2.plot(times_p, q_p, 'b-',
                 linewidth=1.5, label='PID Pump')
    if show_rl and q_r is not None:
        ax2.plot(times_r, q_r, 'r-',
                 linewidth=1.5, label='RL Pump')

    if add_disturbance:
        ax2.axvline(x=5.0, color='orange',
                    linestyle=':', linewidth=2,
                    label='Disturbance')

    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Qin [m3/s]')
    ax2.legend(); ax2.grid(True)
    st.pyplot(fig2)

    # ── Metrics table ─────────────────────────────────────
    st.subheader("Performance Metrics")
    st.markdown("---")

    m1, m2, m3 = st.columns(3)

    if show_pid:
        pid_os, pid_ss, pid_st = get_metrics(
            h_p, times_p, target
        )
        with m1:
            st.markdown("#### PID Controller")
            st.metric("Overshoot",    f"{pid_os:.2f} %")
            st.metric("SS Error",     f"{pid_ss:.4f} m")
            st.metric("Settling Time",f"{pid_st:.3f} s")

    if show_rl and h_r is not None:
        rl_os, rl_ss, rl_st = get_metrics(
            h_r, times_r, target
        )
        with m2:
            st.markdown("#### RL Agent")
            st.metric("Overshoot",    f"{rl_os:.2f} %")
            st.metric("SS Error",     f"{rl_ss:.4f} m")
            st.metric("Settling Time",f"{rl_st:.3f} s")

    if show_pid and show_rl and h_r is not None:
        with m3:
            st.markdown("#### RL Improvement")
            st.metric("Overshoot",
                      f"{pid_os - rl_os:.2f} %",
                      delta="better")
            st.metric("SS Error",
                      f"{pid_ss - rl_ss:.4f} m",
                      delta="better")

else:
    st.info("Adjust settings in sidebar and click Run Simulation")
    st.markdown("""
    ### How to use:
    1. Set target level using slider in sidebar
    2. Toggle noise and disturbance
    3. Click **Run Simulation**
    4. Compare PID vs RL results!
    """)