# Physics-Informed Neural Network-Based Parameter Estimation and Energy-Aware LQR Control of a Linearized Quadrotor

## Project Overview

This research project presents a two-stage framework for **state estimation, physical parameter identification, and control of a linearized quadrotor system** using Physics-Informed Neural Networks (PINNs) and Linear Quadratic Regulator (LQR).

The primary objective is to investigate whether a PINN can accurately estimate quadrotor states and physical parameters and whether the estimated parameters can be used for effective LQR controller design.

The proposed framework combines neural networks, mathematical dynamics, state estimation, and optimal control.

## Research Objectives

1. Estimate quadrotor physical parameters using a Physics-Informed Neural Network.
2. Estimate the complete 12-dimensional quadrotor state.
3. Compare PINN-based state estimation with a conventional Kalman Filter.
4. Construct a state-space model using PINN-estimated physical parameters.
5. Design a discrete-time LQR controller.
6. Investigate the trade-off between trajectory tracking and control effort.

## System Model

The research uses a 12-state linearized quadrotor model.

### State Variables

The state vector is defined as:

\[
X = [x,y,z,v_x,v_y,v_z,\phi,\theta,\psi,
\omega_1,\omega_2,\omega_3]^T
\]

These variables represent:

- **Position:** x, y, z
- **Translational velocity:** vx, vy, vz
- **Attitude:** Roll, Pitch, Yaw
- **Angular rates:** ω1, ω2, ω3

### Control Inputs

The system has four control inputs:

- Collective thrust deviation
- Roll torque
- Pitch torque
- Yaw torque

### Unknown Physical Parameters

The PINN estimates four physical parameters:

\[
\vartheta = [m,J_x,J_y,J_z]^T
\]

Where:
- m = Quadrotor mass
- Jx = Moment of inertia about the X-axis
- Jy = Moment of inertia about the Y-axis
- Jz = Moment of inertia about the Z-axis

## Methodology

The research is divided into two main programs.

### Program 1: PINN-Based Parameter Estimation and Kalman Filter Comparison

A Physics-Informed Neural Network is developed to estimate the quadrotor's physical parameters and states.

**PINN Architecture:**
- Input: Time, Fourier time features, initial pose, and control inputs.
- Hidden layers: 4
- Neurons per hidden layer: 80
- Activation function: Tanh
- Output: Six pose variables.

The PINN predicts six pose variables:

\[
\hat{Y}(t)=[\hat{x},\hat{y},\hat{z},
\hat{\phi},\hat{\theta},\hat{\psi}]
\]

The remaining six states are obtained using automatic differentiation.

**Physics-Informed Training**

The loss function combines measurement-data loss and physics loss:

\[
L_{PINN}=L_{data}+\gamma L_{physics}
\]

This ensures that the predicted trajectories follow both the available measurements and the governing quadrotor dynamics.

**Kalman Filter Comparison**

A conventional discrete-time Kalman Filter is implemented as a baseline for state estimation.

The KF estimates all 12 states using six pose measurements and a fixed reference model.

The comparison includes:
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Integrated Squared Error (ISE)
- Integrated Absolute Error (IAE)
- Integrated Time-weighted Absolute Error (ITAE)

### Program 2: PINN-Based Energy-Aware LQR Controller

In the second program, the PINN-estimated physical parameters are used to construct the quadrotor state-space model.

**Controller Design:**

1. Train the PINN using the complete dataset.
2. Estimate mass and three moments of inertia.
3. Construct the estimated state-space matrices.
4. Apply exact Zero-Order Hold (ZOH) discretization.
5. Design a discrete-time LQR controller.
6. Evaluate trajectory tracking and control effort.
7. Perform a control-penalty weight (ρ) sweep.

The LQR controller minimizes the quadratic cost function:

\[
J=\sum_{k=0}^{\infty}
(x_k^TQx_k+u_k^TRu_k)
\]

The control penalty multiplier ρ is varied to investigate the relationship between control effort and settling time.

## Experimental Results

### 1. PINN vs Kalman Filter

The following table presents the reported RMSE values for the six measured pose variables.

| State | PINN RMSE | KF RMSE |
|:---|---:|---:|
| X (m) | 0.01891 | 0.0227 |
| Y (m) | 0.0191 | 0.0243 |
| Z (m) | 0.0130 | 0.0239 |
| Roll (rad) | 0.0060 | 0.0102 |
| Pitch (rad) | 0.0070 | 0.0114 |
| Yaw (rad) | 0.0068 | 0.0107 |

The reported results show lower PINN RMSE for all six measured pose variables.

### 2. Unmeasured-State Estimation

The PINN also reconstructs the six unmeasured states using automatic differentiation.

| State | KF RMSE | PINN RMSE |
|:---|---:|---:|
| vx | 0.1238 | 0.1293 |
| vy | 0.1435 | 0.1067 |
| vz | 0.1100 | 0.0551 |
| ω1 | 0.0982 | 0.1067 |
| ω2 | 0.1067 | 0.0899 |
| ω3 | 0.1021 | 0.0768 |

### 3. Computational Runtime

| Operation | Runtime (seconds) |
|:---|---:|
| KF execution | 0.0187 |
| PINN training | 111.0864 |
| PINN inference and derivative evaluation | 0.0071 |

### 4. LQR Control-Effort Trade-off

The control penalty multiplier influences the normalized control effort and settling time.

| ρ | Normalized Control Effort | Settling Time (s) |
|---:|---:|---:|
| 0.1 | 3.60 | 2.39 |
| 1 | 1.28 | 2.60 |
| 10 | 0.24 | 4.38 |
| 100 | 0.05 | 6.30 |
| 1000 | 0.006 | 9.66 |

Increasing ρ reduces normalized control effort but increases settling time.

At ρ = 10, normalized control effort decreases by approximately 93.3% compared with ρ = 0.1.

**Note:** Normalized control effort is used as a proxy for control-input usage. It is not a direct measurement of battery energy in joules.

## Project Structure

```text
Quadrotor-PINN-LQR/
│
├── parameter_estimation_quadrotor_pinn.py
│
├── pinn_lqr_quadrotor.py
│
├── dataset/
│   └── quadrotor_all_missions.csv
│
├── results/
│   ├── PINN_KF_Comparison/
│   │
│   └── PINN_LQR_Results/
│
└── README.md
```

*The structure above describes the intended organization; adjust filenames and folders to match the files uploaded to the repository.*

## Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- SciPy
- Matplotlib
- Physics-Informed Neural Networks (PINNs)
- Kalman Filtering
- Linear Quadratic Regulator (LQR)
- State-Space Modelling
- Automatic Differentiation

## Future Work

The following improvements are planned:

1. Perform repeated-seed experiments and sensitivity analysis.
2. Compare LQR performance using true benchmark parameters and PINN-estimated parameters.
3. Improve parameter-estimation accuracy and robustness.
4. Incorporate sensor-based state estimation into the control loop.
5. Validate the controller through simulation and controlled hardware experiments.
6. Develop a propulsion and electrical power model for physically meaningful battery-energy estimation.

## Research Institution

**Indian Institute of Engineering Science and Technology (IIEST), Shibpur**

Department: Electrical Engineering

Research Area: Physics-Informed Machine Learning, Quadrotor Dynamics, State Estimation and Optimal Control.

**Researcher:** Himanshu Kumar Mahawar

**Supervisor:** Prof. Mousumi Mukherjee

**Year:** 2026

## References

1. Bianchi et al., "Physics-Informed Neural Networks for Unmanned Aerial Vehicle System Estimation," *Drones*, 2024.
2. Raissi et al., "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems," *Journal of Computational Physics*, 2019.
3. Gu et al., "Physics-Informed Neural Network for Quadrotor Dynamical Modeling," *Robotics and Autonomous Systems*, 2024.
4. Kalman, R. E., "Mathematical Description of Linear Dynamical Systems," 1963.

---

**Disclaimer:** This repository presents simulation-based research on a linearized quadrotor model. The current LQR evaluation uses ideal full-state feedback and does not establish physical flight-hardware validation or direct battery-energy optimization.
