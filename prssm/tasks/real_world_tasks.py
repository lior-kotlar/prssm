# -*- coding: utf-8 -*-
"""
Copyright (c) 2018 Robert Bosch GmbH
All rights reserved.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

@author: Andreas Doerr
"""

import os
from re import split
import numpy as np
import scipy.io

from tasks.tasks import AutoregTask


class RealWorldTask(AutoregTask):

    def __init__(self):
        datapath = os.path.join(os.path.dirname(__file__),
                                '../../datasets/real_world_tasks')
        super(RealWorldTask, self).__init__(datapath)

#
# Datasets from: http://www.gaussianprocess.org/gpml/data/
#


class SarcosArm(RealWorldTask):
    """
    The data relates to an inverse dynamics problem for a seven
    degrees-of-freedom SARCOS anthropomorphic robot arm. The task is
    to map from a 21-dimensional input space (7 joint positions,
    7 joint velocities, 7 joint accelerations) to the corresponding
    7 joint torques.

    Training data: sarcos_inv, 44484x28, double array
    Test data: sarcos_inv_test, 4449x28, double array

    Data order:
    7 joint pos, 7 joint vel, 7 joint acc, 7 joint torques

    Previously used to learn the mapping from (pos, vel, acc) --> torques

    These data had previously been used in the papers
     - LWPR: An O(n) Algorithm for Incremental Real Time Learning
       in High Dimensional Space, S. Vijayakumar and S. Schaal,
       Proc ICML 2000, 1079-1086 (2000).
     - Statistical Learning for Humanoid Robots, S. Vijayakumar,
       A. D'Souza, T. Shibata, J. Conradt, S. Schaal, Autonomous
       Robot, 12(1) 55-69 (2002)
     - Incremental Online Learning in High Dimensions S. Vijayakumar,
       A. D'Souza, S. Schaal, Neural Computation 17(12) 2602-2634 (2005)
    """

    name = 'sarcosarm'

    def __init__(self):
        super(SarcosArm, self).__init__()

        # All inputs and all outputs
        # self.input_ind = list(range(21, 28))
        # self.output_ind = list(range(0, 21))

        # Predict pos and vel for single joint from all inputs
        # joint = 0
        # self.input_ind = list(range(21, 28))
        # self.output_ind = [0 + joint, 7 + joint]

        # Predict pos and vel for all joints from all inputs
        # self.input_ind = list(range(21, 28))
        # self.output_ind = list(range(0, 14))

        # Predict pos and vel for single joint from single joint input
        # joint = 0
        # self.input_ind = [21]
        # self.output_ind = [0 + joint, 7 + joint]

        # INVERSE DYNAMICS

        # Predict torque from pos, vel, acc
        # self.input_ind = list(range(0, 21))
        # self.output_ind = list(range(21, 28))

        # FORWARD DYNAMICS

        # Predict positions from torques
        self.input_ind = list(range(21, 28))
        self.output_ind = list(range(0, 7))

        self.train_ind = list(range(0, 60))
        self.test_ind = list(range(60, 66))

        # self.test_sub = 50

        self.downsample = 1

    def _load_data(self):
        # Load train data
        data = scipy.io.loadmat(os.path.join(self.datapath, 'sarcos_inv.mat'))
        data = data['sarcos_inv']
        data = data.astype(np.float64)

        H = data.shape[0]
        H_exp = 674

        data_exps = [data[ind:ind+H_exp, :] for ind in range(0, H, H_exp)]

        # Downsample original data
        self.dt = 0.01 * self.downsample
        data_exps_sub = [data[::self.downsample, :] for data in data_exps]

        self.data_in_train = []
        self.data_out_train = []

        self.data_in_test = []
        self.data_out_test = []

        for i, data in enumerate(data_exps_sub):
            # Training data
            if i in self.train_ind:
                self.data_in_train.append(data[:, self.input_ind])
                self.data_out_train.append(data[:, self.output_ind])

            # Test data
            if i in self.test_ind:
                self.data_in_test.append(data[:, self.input_ind])
                self.data_out_test.append(data[:, self.output_ind])

        # Load test data
        # data = scipy.io.loadmat(os.path.join(self.datapath, 'sarcos_inv_test.mat'))
        # data = data['sarcos_inv_test']
        # data = data.astype(np.float64)

        return True

#
# Datasets from: http://www.iau.dtu.dk/nnbook/systems.html
#


class Actuator(RealWorldTask):

    name = 'actuator'
    filename = 'actuator.mat'

    def __init__(self):
        super(Actuator, self).__init__()
        self.split_point = 512

    def _load_data(self):
        data = scipy.io.loadmat(os.path.join(self.datapath, self.filename))

        split_point = self.split_point
        data_in = data['u'].astype(np.float64)
        data_out = data['p'].astype(np.float64)

        self.data_in_train = data_in[:split_point]
        self.data_out_train = data_out[:split_point]

        self.data_in_test = data_in[split_point:]
        self.data_out_test = data_out[split_point:]

        return True

#
# Datasets from http://homes.esat.kuleuven.be/~smc/daisy/daisydata.html
#


class Ballbeam(RealWorldTask):

    name = 'ballbeam'
    filename = 'ballbeam.dat'

    def _load_data(self):
        data = np.loadtxt(os.path.join(self.datapath, self.filename))

        split_point = 500
        data_in = data[:, 0]
        data_out = data[:, 1]

        self.data_in_train = data_in[:split_point]
        self.data_out_train = data_out[:split_point]

        self.data_in_test = data_in[split_point:]
        self.data_out_test = data_out[split_point:]

        self.dt = 0.1

        return True


class Drive(RealWorldTask):

    name = 'drive'
    filename = 'drive.mat'

    def _load_data(self):
        data = scipy.io.loadmat(os.path.join(self.datapath, self.filename))

        split_point = 250
        data_in = data['u1']
        data_out = data['z1']

        self.data_in_train = data_in[:split_point]
        self.data_out_train = data_out[:split_point]

        self.data_in_test = data_in[split_point:]
        self.data_out_test = data_out[split_point:]

        return True


class Gas_furnace(RealWorldTask):

    name = 'gas_furnace'
    filename = 'gas_furnace.csv'

    def _load_data(self):
        data = np.loadtxt(os.path.join(self.datapath, self.filename),
                          skiprows=1, delimiter=',')

        split_point = 148
        data_in = data[:, 0]
        data_out = data[:, 1]

        self.data_in_train = data_in[:split_point]
        self.data_out_train = data_out[:split_point]

        self.data_in_test = data_in[split_point:]
        self.data_out_test = data_out[split_point:]

        return True

class Dryer(RealWorldTask):

    name = 'dryer'
    filename = 'dryer.dat'

    def _load_data(self):
        data = np.loadtxt(os.path.join(self.datapath, self.filename))

        split_point = 500
        data_in = data[:, 0]
        data_out = data[:, 1]

        self.data_in_train = data_in[:split_point]
        self.data_out_train = data_out[:split_point]

        self.data_in_test = data_in[split_point:]
        self.data_out_test = data_out[split_point:]

        return True

class FlyFlight(AutoregTask):
    
    name = 'fly_flight'

    # Added the only_angacc flag here
    def __init__(self, datapath, split_ratio=0.85, only_angacc=False):
        super(FlyFlight, self).__init__(datapath)
        self.dt = 1/16000 # Set this to your camera/sensor sampling rate in seconds!
        self.split_ratio = split_ratio
        self.only_angacc = only_angacc 

    def _load_data(self):
        filepath = os.path.join(self.datapath, 'fly_dataset.npz')
        data = np.load(filepath, allow_pickle=True)
        u_all = data['u']
        y_all = data['y']
        
        # =================================================================
        # NEW CODE: Injecting the Phase (Clock)
        # =================================================================
        # You likely already have a solid estimate for the average 
        # flapping frequency of the insects you are modeling.
        # Set this to your specific frequency in Hz!
        flapping_frequency = 222.0  
        
        u_enhanced = []
        for u_traj in u_all:
            # If the flag is True, extract only the angular acceleration
            # Angular acceleration sits at indices 9, 10, 11
            if self.only_angacc:
                u_traj = u_traj[:, 9:12]
                
            H = u_traj.shape[0] # Number of time steps in this flight
            
            # Create a time vector for this specific flight
            t = np.arange(H) * self.dt
            
            # Create the clock signals (shape: H x 1)
            clock_sin = np.sin(2 * np.pi * flapping_frequency * t).reshape(-1, 1)
            clock_cos = np.cos(2 * np.pi * flapping_frequency * t).reshape(-1, 1)
            
            # Horizontally stack the body kinematics with the 2D clock
            # u_new shape: (H, 5) if only_angacc is True, else (H, 14)
            u_new = np.hstack((u_traj, clock_sin, clock_cos))
            u_enhanced.append(u_new)
            
        u_all = u_enhanced # Overwrite the original inputs
        # =================================================================

        num_experiments = len(u_all)
        split_index = int(num_experiments * self.split_ratio)
        self.data_in_train = list(u_all[:split_index])
        self.data_out_train = list(y_all[:split_index])

        self.data_in_test = list(u_all[split_index:])
        self.data_out_test = list(y_all[split_index:])

        print(f"Loaded {num_experiments} total flights.", flush=True)
        print(f"Training on {split_index} flights, Testing on {num_experiments - split_index} flights.", flush=True)
        print(f"Input dimensions per timestep: {u_all[0].shape[1]}", flush=True)

        return True