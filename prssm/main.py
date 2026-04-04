import matplotlib
matplotlib.use('Agg') # Force Matplotlib to run in headless mode

import sys
import os
import json
import argparse
from datetime import datetime
from tasks.real_world_tasks import *
from models.prssm import PRSSM
import numpy as np

def create_directory_structure(job_id):
    timestamp = datetime.now().strftime("%Y_%m_%d_%H:%M:%S")
    results_dir = f"dsvigpssm/run_{job_id}_{timestamp}"
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(os.path.join(results_dir, 'train'), exist_ok=True)
    os.makedirs(os.path.join(results_dir, 'test'), exist_ok=True)
    print(f"Target Directory Generated: {results_dir}", flush=True)
    return results_dir

def main():
    # Setup argparse for required config path and optional job_id
    parser = argparse.ArgumentParser(description="Run PRSSM model training.")
    parser.add_argument("config_path", type=str, help="Path to the JSON configuration file")
    parser.add_argument("job_id", type=str, nargs="?", default="0", help="Optional Job ID (e.g., from sbatch)")
    args = parser.parse_args()

    config_path_in = args.config_path
    job_id = args.job_id

    # Load the configuration from the provided JSON file
    if not os.path.exists(config_path_in):
        raise FileNotFoundError(f"Configuration file not found at: {config_path_in}")
        
    with open(config_path_in, 'r') as f:
        config = json.load(f)

    results_dir = create_directory_structure(job_id)

    # Load the Data
    print("Loading FlyFlight Task...", flush=True)
    task = FlyFlight('../asl/Data') # This should point to the directory where your 12-column npz is stored
    task.load_data() # This triggers the data loading and auto-normalizes the 12 kinematics!

    # --- HYPERPARAMETERS (Strict Extraction) ---
    try:
        hidden_dim = config["hidden_dim"]
        y_dim = config["y_dim"]
        kernel_type = config["kernel_type"]
        sensor_noise = config["sensor_noise"]
        kernel_variance = config["kernel_variance"]
        prior_process_noise = config["prior_process_noise"]
        matern_lengthscales = config["matern_lengthscales"]
        periodic_lengthscales = config["periodic_lengthscales"]
        regular_lengthscales = config["regular_lengthscales"]
        period = config["period"]
        n_inducing = config["n_inducing"]
        inducing_noise = config["inducing_noise"]
        n_samples = config["n_samples"]
        n_batch = config["n_batch"]
        h_batch = config["h_batch"]
        maxiter = config["maxiter"]
        learning_rate = config["learning_rate"]
    except KeyError as e:
        raise KeyError(f"Missing required hyperparameter in JSON config file: {e}")

    # Initialize the Model
    print("Initializing PRSSM...", flush=True)
    model = PRSSM(result_dir=results_dir, dx=hidden_dim)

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

    # --- SAVE A COPY OF CONFIGURATION TO THE RUN DIRECTORY ---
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

    config_path_out = os.path.join(results_dir, 'config.json')

    with open(config_path_out, 'w') as f:
        json.dump(config_dict, f, indent=4)

    print(f"Created directories and saved run configuration to {config_path_out}", flush=True)

    # Fit the Model (This is where the magic happens)
    print("Starting Training...", flush=True)
    # We pass the formatted experiments from the task into the model
    model.fit(task.train_exps, val_exps=task.test_exps)

    print("Finished!", flush=True)

if __name__ == "__main__":
    main()