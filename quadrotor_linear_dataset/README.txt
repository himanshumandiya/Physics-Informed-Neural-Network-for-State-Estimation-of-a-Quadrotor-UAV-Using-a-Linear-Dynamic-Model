Linear hover-model quadrotor dataset
12 states, 4 inputs
Sampling time: 0.01 s
Mission duration: 15 s
Training missions: 00-09
Test missions: 10-12
Limited measurements: 20 Hz
Model: x_dot = A x + B u + disturbance
Inputs: delta_u_p, tau1, tau2, tau3
delta_u_p is thrust deviation from hover thrust.
A_matrix.npy and B_matrix.npy contain the model matrices.
