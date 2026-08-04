# Reinforcement Learning Based Control of a Cryogenic Liquid Level System

> Replacing a traditional PID controller with AI agents (Q-Learning and Deep RL) 
> for Liquid Hydrogen cryogenic tank level control.

## Live Demo
Try the app here:
https://rl-cryogenic-tank-control-5wknfpdapkjnsdztwawqiz.streamlit.app/

## Project Overview
This project replaces a traditional PID controller with Reinforcement Learning 
agents for controlling the liquid level in a Liquid Hydrogen (LH2) cryogenic 
storage tank. The tank must maintain liquid hydrogen at approximately 20K (-253C) 
and 1 atm pressure.

The project progresses through three controller types:
- PID Controller (traditional approach — baseline)
- Q-Learning Agent (basic RL — table based)
- Deep Q-Network / DQN (advanced RL — neural network)


Liquid Hydrogen Cryogenic Storage Tank
Operating Temperature: ~20K (-253C)
Operating Pressure: 1 atm
Control Objective: Regulate liquid level h(t)

### Mathematical Model (First Principles)
Conservation of Mass:
A * dh/dt = Qin(t) - h(t)/R
Transfer Function:
G(s) = 1/(s+1)
Parameters:
A = 1 m2     (tank cross-section)
R = 1 m/m3s  (hydraulic resistance)
T = 1s       (time constant)

### RL Framework
State:   [h(t), error(t), target]
Action:  Qin in [0, 3] m3/s (10 discrete values  )
Reward:  -|error|  (+10 bonus when error < 0.01m)

## Project Structure
RL-Cryogenic-Tank-Control/
│
├── final_app.py              # Main Streamlit web app
├── deep_tank_env.py          # DQN environment (gymnasium)
├── tank_env.py               # Q-Learning environment
│
├── train_deep_rl.py          # DQN training script
├── train_rl.py               # Q-Learning training script
│
├── compare_all.py            # Full 3-way comparison
├── compare_pid_vs_rl.py      # PID vs Q-Learning
├── noise_disturbance_test.py # Stress testing
│
├── dqn_tank_model.zip        # Trained DQN model
├── q_table.npy               # Trained Q-Learning table
│
├── requirements.txt          # Dependencies
└── .gitignore

## Neural Network Architecture (DQN)
Input Layer:   3 neurons  [h(t), error, target]
Hidden Layer1: 64 neurons [ReLU activation]
Hidden Layer2: 64 neurons [ReLU activation]
Output Layer:  10 neurons [Q-value per action]
Training:
Steps:          200,000
Learning Rate:  0.001
Batch Size:     64
Memory Buffer:  50,000

###PID Problems:
Needs manual tuning (Kp, Ki, Kd)
Overshoots target (dangerous for cryogenic tank)
Pump signal is chaotic (hardware damage)
Struggles with noise and disturbances
###RL Solution:
Learns optimal policy automatically  
Zero overshoot (safe for LH2 storage)
Smooth pump signal (hardware friendly)
Trained with noise and disturbances
