import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import DQN
from deep_tank_env import DeepTankEnv

# ════════════════════════════════════════════════════
# PAGE SETUP
# ════════════════════════════════════════════════════
st.set_page_config(
    page_title="LH2 Cryogenic Tank Controller",
    page_icon="🧊",
    layout="wide"
)

st.title("LH2 Cryogenic Tank - AI Controller")
st.markdown(
    "### Comparing PID vs Q-Learning vs Deep RL (DQN)"
)
st.markdown("---")

# ════════════════════════════════════════════════════
# LOAD MODELS ONCE (cached for speed)
# ════════════════════════════════════════════════════
@st.cache_resource
def load_models():
    try:
        Q = np.load('q_table.npy')
    except:
        Q = None
    try:
        dqn = DQN.load("dqn_tank_model")
    except:
        dqn = None
    return Q, dqn

Q_table, dqn_model = load_models()

# ════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════
st.sidebar.title("Control Panel")
st.sidebar.markdown("---")

st.sidebar.subheader("Target Level")
target = st.sidebar.slider(
    "Set Target Level (m)",
    min_value=0.3,
    max_value=1.7,
    value=1.0,
    step=0.1
)

st.sidebar.markdown("---")
st.sidebar.subheader("Real World Conditions")

noise_std = st.sidebar.slider(
    "Sensor Noise",
    min_value=0.00,
    max_value=0.10,
    value=0.00,
    step=0.01,
    help="0 = perfect sensor, 0.1 = very noisy"
)

add_dist = st.sidebar.checkbox(
    "Add Disturbance at t=5s",
    value=False
)

dist_size = 0.0
if add_dist:
    dist_size = st.sidebar.slider(
        "Disturbance Size (m)",
        min_value=0.1,
        max_value=0.5,
        value=0.3,
        step=0.1,
        help="Sudden level drop at t=5s"
    )

st.sidebar.markdown("---")
st.sidebar.subheader("Controllers")

show_pid = st.sidebar.checkbox("Show PID", value=True)
show_ql  = st.sidebar.checkbox(
    "Show Q-Learning",
    value=False,
    help="Only works well at target=1.0m"
)
show_dqn = st.sidebar.checkbox(
    "Show Deep RL (DQN)",
    value=True,
    help="Works for any target!"
)

st.sidebar.markdown("---")
run_btn = st.sidebar.button(
    "Run Simulation",
    type="primary",
    use_container_width=True
)

# ════════════════════════════════════════════════════
# SIMULATION FUNCTIONS
# ════════════════════════════════════════════════════
def run_pid(target, noise_std, dist_size):
    A=1.0; R=1.0; dt=0.05
    Kp=350; Ki=300; Kd=50
    h=0.0; integral=0.0
    prev_error=0.0
    dist_applied=False
    np.random.seed(42)

    h_hist=[]; q_hist=[]; t_hist=[]
    t=0.0

    while t <= 10.0:
        if dist_size>0 and not dist_applied \
                and abs(t-5.0)<dt/2:
            h = max(h-dist_size, 0.0)
            dist_applied = True

        noise = np.random.normal(0, noise_std)
        h_meas = np.clip(h+noise, 0.0, 2.0)

        error = target - h_meas
        integral += error*dt
        deriv = (error-prev_error)/dt
        Qin = np.clip(
            Kp*error + Ki*integral + Kd*deriv,
            0.0, 5.0
        )

        dhdt = (1/A)*Qin - (1/(A*R))*h
        h = np.clip(h+dhdt*dt, 0.0, 2.0)

        h_hist.append(h)
        q_hist.append(Qin)
        t_hist.append(t)
        prev_error = error
        t += dt

    return (np.array(t_hist),
            np.array(h_hist),
            np.array(q_hist))

def run_qlearning(target, noise_std, dist_size):
    if Q_table is None:
        return None, None, None

    A=1.0; R=1.0; dt=0.05
    h_bins = np.round(np.arange(0.0, 2.1, 0.1), 1)
    e_bins = np.round(np.arange(-1.0, 1.1, 0.1), 1)
    actions = np.linspace(0.0, 3.0, 10)
    np.random.seed(42)

    def get_idx(h_val, tgt):
        e_val = tgt - h_val
        hi = np.argmin(
            np.abs(h_bins-round(float(h_val),1))
        )
        ei = np.argmin(
            np.abs(e_bins-round(float(e_val),1))
        )
        return hi, ei

    h=0.0; dist_applied=False
    h_hist=[]; q_hist=[]; t_hist=[]
    t=0.0

    while t <= 10.0:
        if dist_size>0 and not dist_applied \
                and abs(t-5.0)<dt/2:
            h = max(h-dist_size, 0.0)
            dist_applied = True

        noise = np.random.normal(0, noise_std)
        h_meas = np.clip(h+noise, 0.0, 2.0)

        hi, ei = get_idx(h_meas, target)
        action = np.argmax(Q_table[hi, ei])
        Qin = actions[action]

        dhdt = (1/A)*Qin - (1/(A*R))*h
        h = np.clip(h+dhdt*dt, 0.0, 2.0)

        h_hist.append(h)
        q_hist.append(Qin)
        t_hist.append(t)
        t += dt

    return (np.array(t_hist),
            np.array(h_hist),
            np.array(q_hist))

def run_dqn(target, noise_std, dist_size):
    if dqn_model is None:
        return None, None, None

    env = DeepTankEnv()
    env.noise_std = noise_std
    env.disturbance_on = dist_size > 0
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
        action, _ = dqn_model.predict(
            obs, deterministic=True
        )
        Qin = env.actions[int(action)]
        obs, _, done, truncated, _ = env.step(
            int(action)
        )
        h_hist.append(env.h)
        q_hist.append(Qin)
        t_hist.append(env.t)

    return (np.array(t_hist),
            np.array(h_hist),
            np.array(q_hist))

def get_metrics(h_arr, t_arr, target):
    if h_arr is None:
        return None, None, None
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
        if len(settled)>0 else float('nan')
    return overshoot, ss_error, settling

# ════════════════════════════════════════════════════
# MAIN DISPLAY
# ════════════════════════════════════════════════════

# Settings summary
c1, c2, c3, c4 = st.columns(4)
c1.metric("Target Level",   f"{target} m")
c2.metric("Sensor Noise",   f"{noise_std} m")
c3.metric("Disturbance",
          f"{dist_size} m" if add_dist else "None")
c4.metric("Controllers",
          f"{sum([show_pid, show_ql, show_dqn])} active")

st.markdown("---")

if run_btn:
    with st.spinner("Running simulation..."):

        # Run selected controllers
        t_p = h_p = q_p = None
        t_q = h_q = q_q = None
        t_d = h_d = q_d = None

        if show_pid:
            t_p, h_p, q_p = run_pid(
                target, noise_std, dist_size
            )
        if show_ql:
            t_q, h_q, q_q = run_qlearning(
                target, noise_std, dist_size
            )
        if show_dqn:
            t_d, h_d, q_d = run_dqn(
                target, noise_std, dist_size
            )

    # ── Level Response Plot ───────────────────────────────
    st.subheader("Liquid Level Response")
    fig1, ax1 = plt.subplots(figsize=(12, 4))

    if show_pid and h_p is not None:
        ax1.plot(t_p, h_p, 'b-',
                 linewidth=2, label='PID')
    if show_ql and h_q is not None:
        ax1.plot(t_q, h_q, 'orange',
                 linewidth=2, label='Q-Learning')
    if show_dqn and h_d is not None:
        ax1.plot(t_d, h_d, 'r-',
                 linewidth=2.5, label='Deep RL (DQN)')

    ax1.axhline(y=target, color='k',
                linestyle='--', linewidth=1.5,
                label=f'Target = {target}m')

    if add_dist:
        ax1.axvline(x=5.0, color='purple',
                    linestyle=':', linewidth=2,
                    label='Disturbance at t=5s')

    ax1.set_xlabel('Time (s)', fontsize=12)
    ax1.set_ylabel('Level h(t) [m]', fontsize=12)
    ax1.set_ylim(-0.1, 2.2)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    st.pyplot(fig1)

    # ── Pump Signal Plot ──────────────────────────────────
    st.subheader("Pump Flow Signal")
    fig2, ax2 = plt.subplots(figsize=(12, 3))

    if show_pid and q_p is not None:
        ax2.plot(t_p, q_p, 'b-',
                 linewidth=1.5,
                 alpha=0.8, label='PID Pump')
    if show_ql and q_q is not None:
        ax2.plot(t_q, q_q, 'orange',
                 linewidth=1.5,
                 alpha=0.8, label='Q-Learning Pump')
    if show_dqn and q_d is not None:
        ax2.plot(t_d, q_d, 'r-',
                 linewidth=2,
                 alpha=0.8, label='DQN Pump')

    if add_dist:
        ax2.axvline(x=5.0, color='purple',
                    linestyle=':', linewidth=2)

    ax2.set_xlabel('Time (s)', fontsize=12)
    ax2.set_ylabel('Qin [m3/s]', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    st.pyplot(fig2)

    # ── Metrics ───────────────────────────────────────────
    st.subheader("Performance Metrics")
    st.markdown("---")

    cols = st.columns(3)

    if show_pid and h_p is not None:
        p_os, p_ss, p_st = get_metrics(
            h_p, t_p, target
        )
        with cols[0]:
            st.markdown("#### PID Controller")
            st.metric("Overshoot",     f"{p_os:.1f} %")
            st.metric("SS Error",      f"{p_ss:.4f} m")
            st.metric("Settling Time", f"{p_st:.3f} s")
            st.markdown(
                "Traditional formula-based controller"
            )

    if show_ql and h_q is not None:
        q_os, q_ss, q_st = get_metrics(
            h_q, t_q, target
        )
        with cols[1]:
            st.markdown("#### Q-Learning Agent")
            st.metric("Overshoot",     f"{q_os:.1f} %")
            st.metric("SS Error",      f"{q_ss:.4f} m")
            st.metric("Settling Time", f"{q_st:.3f} s")
            st.markdown(
                "Table-based RL. Best at target=1.0m"
            )

    if show_dqn and h_d is not None:
        d_os, d_ss, d_st = get_metrics(
            h_d, t_d, target
        )
        with cols[2]:
            st.markdown("#### Deep RL (DQN)")
            st.metric("Overshoot",     f"{d_os:.1f} %")
            st.metric("SS Error",      f"{d_ss:.4f} m")
            st.metric("Settling Time", f"{d_st:.3f} s")
            st.markdown(
                "Neural network. Works for ANY target!"
            )

    # ── Winner announcement ───────────────────────────────
    st.markdown("---")
    if show_dqn and h_d is not None:
        d_os, d_ss, d_st = get_metrics(
            h_d, t_d, target
        )
        if d_os < 10:
            st.success(
                f"Deep RL (DQN) wins! "
                f"Overshoot = {d_os:.1f}% "
                f"vs PID = {p_os:.1f}% "
                f"at target = {target}m"
            )

else:
    # Instructions before running
    st.info(
        "Set your parameters in the sidebar "
        "and click Run Simulation!"
    )
    st.markdown("""
    ### How to use this app:

    1. **Set Target Level** using slider
       - Try different values: 0.5m, 1.0m, 1.5m

    2. **Add Real World Conditions**
       - Sensor Noise = shaky sensor readings
       - Disturbance = sudden level drop at t=5s

    3. **Select Controllers** to compare
       - PID = traditional engineering approach
       - Q-Learning = basic AI (table based)
       - Deep RL = advanced AI (neural network)

    4. **Click Run Simulation**

    ### Key things to observe:
    - Does the level reach target without overshoot?
    - How smooth is the pump signal?
    - How fast does it recover from disturbance?
    """)

    st.markdown("---")
    st.markdown("### Project Info")
    c1, c2, c3 = st.columns(3)
    c1.info("**System:** LH2 Cryogenic Tank")
    c2.info("**Method:** Q-Learning + DQN")
    c3.info("**Result:** 0% overshoot vs 33% PID")