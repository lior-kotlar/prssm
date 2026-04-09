import matplotlib
matplotlib.use('Agg')

import os
import json
import argparse
import itertools
from datetime import datetime
from tasks.real_world_tasks import *
from models.prssm import PRSSM
import numpy as np

def create_directory_structure(job_name, job_id, conf_idx=None):
    timestamp = datetime.now().strftime("%Y_%m_%d_%H:%M:%S")
    
    # Check if we are running a multi-config array or a single run
    if conf_idx is not None:
        # Appends the index to the job_name (e.g., golden_horse1_123_datetime)
        dir_name = f"{job_name}{conf_idx}_{job_id}_{timestamp}"
    else:
        # Standard execution fallback (e.g., golden_horse_123_datetime)
        dir_name = f"{job_name}_{job_id}_{timestamp}"
        
    results_dir = os.path.join("dsvigpssm", dir_name)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(os.path.join(results_dir, 'train'), exist_ok=True)
    os.makedirs(os.path.join(results_dir, 'test'), exist_ok=True)
    print(f"Target Directory Generated: {results_dir}", flush=True)
    
    return results_dir

def run_training_pipeline(config, task, job_name, job_id, conf_idx=None):
    """Encapsulated single training run logic."""
    results_dir = create_directory_structure(job_name, job_id, conf_idx)

    # --- HYPERPARAMETERS (Strict Extraction) ---
    try:
        hidden_dim = config["hidden_dim"]
        y_dim = config["y_dim"]
        kernel_type = config["kernel_type"]
        sensor_noise = config["sensor_noise"]
        kernel_variance = config["kernel_variance"]
        prior_process_noise = config["prior_process_noise"]
        regular_lengthscales = config["regular_lengthscales"]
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
    run_label = f"Config {conf_idx}" if conf_idx else "Single Config"
    print(f"[{run_label}] Initializing PRSSM...", flush=True)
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

    # --- SAVE A COPY OF CONFIGURATION TO THE RUN DIRECTORY ---
    config_path_out = os.path.join(results_dir, 'config.json')
    
    # Since 'config' is already a single-value dict for this specific run, 
    # we can dump it directly.
    with open(config_path_out, 'w') as f:
        json.dump(config, f, indent=4)

    print(f"[{run_label}] Saved run configuration to {config_path_out}", flush=True)

    # Fit the Model
    print(f"[{run_label}] Starting Training...", flush=True)
    model.fit(task.train_exps, val_exps=task.test_exps)
    print(f"[{run_label}] Finished!", flush=True)


def main():
    # Setup argparse for required config path and optional job_name / job_id
    parser = argparse.ArgumentParser(description="Run PRSSM model training.")
    parser.add_argument("config_path", type=str, help="Path to the JSON configuration file")
    parser.add_argument("job_name", type=str, nargs="?", default="run", help="Optional Job Name")
    parser.add_argument("job_id", type=str, nargs="?", default="0", help="Optional Job ID (e.g., from sbatch)")
    args = parser.parse_args()

    config_path_in = args.config_path
    job_name = args.job_name
    job_id = args.job_id

    # Load the configuration from the provided JSON file
    if not os.path.exists(config_path_in):
        raise FileNotFoundError(f"Configuration file not found at: {config_path_in}")
        
    with open(config_path_in, 'r') as f:
        raw_config = json.load(f)
    
    use_only_angacc = raw_config.get("use_only_angacc", False)  # Default to False if not provided

    # 1. Normalize the config so every value is a list (scalars become single-item lists)
    listified_config = {k: (v if isinstance(v, list) else [v]) for k, v in raw_config.items()}
    
    # 2. Extract keys and the lists of values
    keys, values = zip(*listified_config.items())
    
    # 3. Create all combinations of the parameters
    config_combinations = [dict(zip(keys, combo)) for combo in itertools.product(*values)]
    num_configs = len(config_combinations)

    print(f"Found {num_configs} configuration(s) to run.", flush=True)

    # Load the Data ONCE globally
    print("Loading FlyFlight Task...", flush=True)
    task = FlyFlight('../asl/Data', only_angacc=use_only_angacc) 
    task.load_data()

    # Route based on number of configurations
    if num_configs == 1:
        # Run exactly as it originally did
        run_training_pipeline(config_combinations[0], task, job_name, job_id, conf_idx=None)
    else:
        # Iterate through the grid search combinations
        for i, config_instance in enumerate(config_combinations, start=1):
            print(f"\n==========================================")
            print(f"   STARTING RUN {i} of {num_configs}")
            print(f"==========================================", flush=True)
            
            run_training_pipeline(config_instance, task, job_name, job_id, conf_idx=i)

if __name__ == "__main__":
    main()