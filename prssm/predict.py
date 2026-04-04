import matplotlib
matplotlib.use('Agg') # Safe headless rendering for the cluster
import matplotlib.pyplot as plt

from tasks.real_world_tasks import FlyFlight
from models.prssm import PRSSM
from utils.data_management import compute_experiment_normalization
import numpy as np
import sys
import os
import json

if len(sys.argv) < 2:
    print("Usage: python predict.py <train_directory>")
    sys.exit(1)

results_dir = sys.argv[1]
saved_model_path = os.path.join(results_dir, 'train/final_model.ckpt')

# 1. Load the Data
print("Loading dataset...", flush=True)
task = FlyFlight('../asl/Data') 
task.load_data() 


config_path = os.path.join(results_dir, 'config.json')

if not os.path.exists(config_path):
    print(f"CRITICAL ERROR: No config.json found in {results_dir}. Cannot reconstruct architecture. Exiting.", flush=True)
    sys.exit(1)

print(f"Loading configuration from {config_path}...", flush=True)
with open(config_path, 'r') as f:
    config = json.load(f)

try:
    hidden_dim = config['hidden_dim']
    kernel_type = config['kernel_type']
    n_inducing = config['n_inducing']
    n_samples = config['n_samples']
    inducing_noise = config['inducing_noise']
    sensor_noise = config['sensor_noise']
    prior_process_noise = config['prior_process_noise']
    kernel_variance = config['kernel_variance']
    regular_lengthscales = config['regular_lengthscales']
    matern_lengthscales = config['matern_lengthscales']
    periodic_lengthscales = config['periodic_lengthscales']
    period = config['period']
except KeyError as e:
    print(f"CRITICAL ERROR: Missing crucial hyperparameter {e} in config.json. Exiting.", flush=True)
    sys.exit(1)

# 3. Initialize the model using the strictly loaded dimensions
print("Initializing PRSSM...", flush=True)
model = PRSSM(result_dir=results_dir, dx=hidden_dim)

# Inject variables directly onto the model
model.kernel_type = kernel_type
model.N_inducing = n_inducing
model.N_samples = n_samples
model.config_inducing_inputs['noise'] = inducing_noise

# Rebuild the exact noises from training
model.var_y_np = np.ones(6) * sensor_noise
model.var_x_np = np.ones(hidden_dim) * prior_process_noise

# Kernel Hyperparameters
model.variance = kernel_variance
model.lengthscales = regular_lengthscales
model.matern_lengthscales = matern_lengthscales
model.periodic_lengthscales = periodic_lengthscales
model.period = period

print(f"Model configured to use kernel: {model.kernel_type}", flush=True)

# =====================================================================
# Restore Data Normalization
# =====================================================================
print("Restoring data normalization statistics from training set...", flush=True)
u_mean, u_std, y_mean, y_std, data_mean, data_std = compute_experiment_normalization(task.train_exps)
model.set_data_normalization(u_mean, u_std, y_mean, y_std, data_mean, data_std)

# 4. Load the Saved Weights
print("Loading saved model parameters...", flush=True)

# Because we already injected the variables directly onto the model, 
# we safely pass config={} here. The load_model function will call _build_graph(),
# and _build_graph() will look at the variables we just injected to build 
# the correct Matern32 or LocallyPeriodic framework!
model.load_model(exps=task.test_exps, config={}, name=saved_model_path)

# 5. Generate Predictions (Open-Loop Freerun)
print("Running predictions...", flush=True)

# Because we used set_data_normalization, freerun() will now automatically
# scale the test inputs perfectly, run them through the GP, and then
# un-scale the outputs back into real-world aerodynamic force units!
M_pred, S_pred = model.freerun(task.test_exps)

print(f"Successfully generated predictions for {len(M_pred)} trajectories!", flush=True)

# 6. Visualize Predictions vs Ground Truth
print("Generating plots...", flush=True)

# Choose which test trajectory to visualize 
traj_idx = 0

# Extract Ground Truth from the task object
ground_truth_y = task.test_exps[traj_idx]['y']  
time_steps = np.arange(ground_truth_y.shape[0])

# Extract Prediction Mean and Variance
mean_trajectory = M_pred[traj_idx]
var_trajectory = S_pred[traj_idx]

# Isolate the 'y' (output) dimensions
pred_y_mean = mean_trajectory[:, :model.Dy]
pred_y_var = np.diagonal(var_trajectory, axis1=1, axis2=2)[:, :model.Dy]
pred_y_std = np.sqrt(pred_y_var)

# Get the labels for the axes
output_labels = task.test_exps[traj_idx].get('y_label', [f'Output {i}' for i in range(model.Dy)])

# Create the Plot
fig, axes = plt.subplots(model.Dy, 1, figsize=(10, 2.5 * model.Dy), sharex=True)

if model.Dy == 1:
    axes = [axes]

for i in range(model.Dy):
    ax = axes[i]
    
    # Plot Ground Truth (Black dashed line)
    ax.plot(time_steps, ground_truth_y[:, i], 'k--', label='Ground Truth (Measured)', linewidth=2)
    
    # Plot Prediction Mean (Red solid line)
    ax.plot(time_steps, pred_y_mean[:, i], 'r-', label='PRSSM Prediction', linewidth=1.5)
    
    # Plot 95% Confidence Interval (Mean +/- 2*StdDev)
    lower_bound = pred_y_mean[:, i] - 2 * pred_y_std[:, i]
    upper_bound = pred_y_mean[:, i] + 2 * pred_y_std[:, i]
    ax.fill_between(time_steps, lower_bound, upper_bound, color='red', alpha=0.2, label='95% Confidence')
    
    ax.set_ylabel(output_labels[i], fontsize=12)
    ax.grid(True, linestyle=':', alpha=0.7)
    
    if i == 0:
        ax.legend(loc='upper right')

axes[-1].set_xlabel('Stroke Cycle (Time Steps)', fontsize=12)
plt.suptitle(f'PRSSM Aerodynamic Predictions vs Ground Truth (Test Trajectory {traj_idx})', fontsize=16, y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.97]) 
plt.savefig(f'{results_dir}/prssm_prediction_traj_{traj_idx}.png', dpi=300)
plt.close(fig)