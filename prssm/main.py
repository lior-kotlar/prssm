import matplotlib
matplotlib.use('Agg') # Force Matplotlib to run in headless mode

import sys
import os
import json
from datetime import datetime
from tasks.real_world_tasks import *
from models.prssm import PRSSM
import numpy as np

def create_directory_structure(job_id):
    timestamp = datetime.now().strftime("%Y/%m/%d_%H:%M:%S")
    results_dir = f"dsvigpssm/run_{job_id}_{timestamp}"
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(os.path.join(results_dir, 'train'), exist_ok=True)
    os.makedirs(os.path.join(results_dir, 'test'), exist_ok=True)
    print(f"Target Directory Generated: {results_dir}", flush=True)
    return results_dir

def main():
    job_id = '0' if len(sys.argv) < 3 else sys.argv[2]
    kernel_type = 'Matern32' if len(sys.argv) < 3 else sys.argv[1] # The default kernel is Matern32, but you can experiment with others like RBF or locally_periodic
    results_dir = create_directory_structure(job_id)

    # Load the Data
    print("Loading FlyFlight Task...", flush=True)
    task = FlyFlight('../asl/Data') # This should point to the directory where your 12-column npz is stored
    task.load_data() # This triggers the data loading and auto-normalizes the 12 kinematics!

    # Initialize the Model
    print("Initializing PRSSM...", flush=True)
    hidden_dim = 20
    y_dim = 6
    model = PRSSM(result_dir=results_dir, dx=hidden_dim)

    # --- HYPERPARAMETERS ---
    sensor_noise = 1e-5 # This is the variance of the sensor noise (the 6 wing angles)
    kernel_variance = 0.001
    prior_process_noise = 0.1**2 # This is the variance of the process noise (the hidden state evolution)
    matern_lengthscales = 150.0 # This is the lengthscale for the Matern kernel (if using Matern)
    periodic_lengthscales = 1.5 # This is the lengthscale for the periodic component (if using LocallyPeriodic)
    regular_lengthscales = 2.0 # This is the lengthscale for the RBF or matern kernel (if using RBF)
    period = 72.0 # The rigid skeletal period for the wing flap
    n_inducing = 150 # The number of inducing points for the sparse GP approximation
    inducing_noise = 1e-4 # The "jitter" for the inducing points to ensure numerical stability
    n_samples = 100 # The number of particles/samples to use for the variational approximation
    n_batch = 10 # The batch size for training (number of sequences per batch)
    h_batch = 100 # The number of time steps per batch (the "truncation length" for backpropagation through time)
    maxiter = 5000 # The maximum number of training iterations
    learning_rate = 0.001 # The learning rate for the optimizer

    # Give the sensor noise a starting guess for the 6 wing angles
    model.var_y_np = np.ones(y_dim) * sensor_noise

    # Give the process noise a starting guess for all hidden state dimensions
    model.var_x_np = np.ones(model.Dx) * prior_process_noise

    # --- BIND VARIABLES TO MODEL ---
    model.config_inducing_inputs['noise'] = inducing_noise
    model.N_inducing = n_inducing
    model.N_samples = n_samples
    model.H_batch = h_batch
    model.N_batch = n_batch
    model.maxiter = maxiter
    model.learning_rate = learning_rate
    model.variance = kernel_variance

    # Kernel-specific bindings
    model.kernel_type = kernel_type
    model.lengthscales = regular_lengthscales
    model.matern_lengthscales = matern_lengthscales
    model.periodic_lengthscales = periodic_lengthscales
    model.period = period

    # --- SAVE CONFIGURATION TO JSON ---
    config_dict = {
        "hidden_dim": hidden_dim,
        "y_dim": y_dim,
        "kernel_type": kernel_type,
        "sensor_noise": sensor_noise,
        "kernel_variance": kernel_variance,
        "prior_process_noise": prior_process_noise,
        "regular_lengthscales": regular_lengthscales,
        "matern_lengthscales": matern_lengthscales,
        "periodic_lengthscales": periodic_lengthscales,
        "period": period,
        "n_inducing": n_inducing,
        "inducing_noise": inducing_noise,
        "n_samples": n_samples,
        "n_batch": n_batch,
        "h_batch": h_batch,
        "maxiter": maxiter,
        "learning_rate": learning_rate
    }

    config_path = os.path.join(results_dir, 'config.json')

    with open(config_path, 'w') as f:
        json.dump(config_dict, f, indent=4)

    print(f"Created directories and saved configuration to {config_path}", flush=True)

    # Fit the Model (This is where the magic happens)
    print("Starting Training...", flush=True)
    # We pass the formatted experiments from the task into the model
    model.fit(task.train_exps, val_exps=task.test_exps)

    print("Finished!", flush=True)

if __name__ == "__main__":
    main()