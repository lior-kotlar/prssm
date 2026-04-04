# -*- coding: utf-8 -*-
"""
Copyright (c) 2018 Robert Bosch GmbH
All rights reserved.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

@author: Andreas Doerr
"""

import numpy as np
import tensorflow.compat.v1 as tf
import tensorflow_probability as tfp
tfpk = tfp.math.psd_kernels

from utils.utils_tf import tf_forward
from utils.utils_tf import backward
from utils.utils_tf import variable_summaries

"""
The following snippets are derived from GPFlow V 1.0
  (https://github.com/GPflow/GPflow)
Copyright 2017 st--, Mark van der Wilk, licensed under the Apache License, Version 2.0,
cf. 3rd-party-licenses.txt file in the root directory of this source tree.
"""


class RBF:

    def __init__(self, input_dim, variance=None, lengthscales=None):

        with tf.name_scope('kern'):
            self.input_dim = tf.constant(int(input_dim), name='input_dim')
            with tf.name_scope('variance'):
                variance = variance or 1.0
                self.variance_unc = tf.Variable(backward(np.asarray(variance)),
                                                dtype=tf.float64,
                                                collections=[tf.GraphKeys.GLOBAL_VARIABLES, 'hyperparameters'],
                                                name='signal_variance')
                self.variance = tf_forward(self.variance_unc)
                variable_summaries(self.variance, vector=False)

            with tf.name_scope('lengthscales'):
                lengthscales = lengthscales or 1.0
                self.lengthscales_unc = tf.Variable(backward(np.asarray(lengthscales)) * tf.ones((self.input_dim, ), dtype=tf.float64),
                                                    collections=[tf.GraphKeys.GLOBAL_VARIABLES, 'hyperparameters'],
                                                    name='lengthscales')
                self.lengthscales = tf_forward(self.lengthscales_unc)
                variable_summaries(self.lengthscales)

    def square_dist(self, X, X2):
        X = X / self.lengthscales
        Xs = tf.reduce_sum(tf.square(X), 1)
        if X2 is None:
            return -2 * tf.matmul(X, X, transpose_b=True) + \
                   tf.reshape(Xs, (-1, 1)) + tf.reshape(Xs, (1, -1))
        else:
            X2 = X2 / self.lengthscales
            X2s = tf.reduce_sum(tf.square(X2), 1)
            return -2 * tf.matmul(X, X2, transpose_b=True) + \
                   tf.reshape(Xs, (-1, 1)) + tf.reshape(X2s, (1, -1))

    def euclid_dist(self, X, X2):
        r2 = self.square_dist(X, X2)
        return tf.sqrt(r2 + 1e-12)

    def Kdiag(self, X):
        return tf.fill(tf.stack([tf.shape(X)[0]]), tf.squeeze(self.variance))

    def K(self, X, X2=None):
        return self.variance * tf.exp(-self.square_dist(X, X2) / 2)

class Matern32:

    def __init__(self, input_dim, variance=None, lengthscales=None):

        with tf.name_scope('kern'):
            self.input_dim = tf.constant(int(input_dim), name='input_dim')
            with tf.name_scope('variance'):
                variance = variance or 1.0
                self.variance_unc = tf.Variable(backward(np.asarray(variance)),
                                                dtype=tf.float64,
                                                collections=[tf.GraphKeys.GLOBAL_VARIABLES, 'hyperparameters'],
                                                name='signal_variance')
                self.variance = tf_forward(self.variance_unc)
                variable_summaries(self.variance, vector=False)

            with tf.name_scope('lengthscales'):
                lengthscales = lengthscales or 1.0
                # ARD is achieved here by creating a vector of lengthscales (one per input dimension)
                self.lengthscales_unc = tf.Variable(backward(np.asarray(lengthscales)) * tf.ones((self.input_dim, ), dtype=tf.float64),
                                                    collections=[tf.GraphKeys.GLOBAL_VARIABLES, 'hyperparameters'],
                                                    name='lengthscales')
                self.lengthscales = tf_forward(self.lengthscales_unc)
                variable_summaries(self.lengthscales)

    def square_dist(self, X, X2):
        X = X / self.lengthscales
        Xs = tf.reduce_sum(tf.square(X), 1)
        if X2 is None:
            return -2 * tf.matmul(X, X, transpose_b=True) + \
                   tf.reshape(Xs, (-1, 1)) + tf.reshape(Xs, (1, -1))
        else:
            X2 = X2 / self.lengthscales
            X2s = tf.reduce_sum(tf.square(X2), 1)
            return -2 * tf.matmul(X, X2, transpose_b=True) + \
                   tf.reshape(Xs, (-1, 1)) + tf.reshape(X2s, (1, -1))

    def Kdiag(self, X):
        return tf.fill(tf.stack([tf.shape(X)[0]]), tf.squeeze(self.variance))

    def K(self, X, X2=None):
        r2 = self.square_dist(X, X2)
        # Add a small epsilon (1e-12) to prevent NaN gradients at exactly 0 distance
        r = tf.sqrt(tf.maximum(r2, 1e-12))
        sqrt3 = tf.constant(np.sqrt(3.0), dtype=tf.float64)
        return self.variance * (1.0 + sqrt3 * r) * tf.exp(-sqrt3 * r)
    
class TFP_Matern32:
    def __init__(self, input_dim, variance=None, lengthscales=None):
        with tf.name_scope('kern'):
            self.input_dim = tf.constant(int(input_dim), name='input_dim')
            
            # 1. Variables stay EXACTLY the same to satisfy the TF1.x Optimizer
            with tf.name_scope('variance'):
                variance = variance or 1.0
                self.variance_unc = tf.Variable(backward(np.asarray(variance)),
                                                dtype=tf.float64,
                                                collections=[tf.GraphKeys.GLOBAL_VARIABLES, 'hyperparameters'],
                                                name='signal_variance')
                self.variance = tf_forward(self.variance_unc)
                variable_summaries(self.variance, vector=False)

            with tf.name_scope('lengthscales'):
                lengthscales = lengthscales or 1.0
                self.lengthscales_unc = tf.Variable(backward(np.asarray(lengthscales)) * tf.ones((self.input_dim, ), dtype=tf.float64),
                                                    collections=[tf.GraphKeys.GLOBAL_VARIABLES, 'hyperparameters'],
                                                    name='lengthscales')
                self.lengthscales = tf_forward(self.lengthscales_unc)
                variable_summaries(self.lengthscales)

            # 2. Instantiate the TFP Engine inside the class
            # CRITICAL DIFFERENCE: TFP requires amplitude (sqrt of variance)
            self.tfp_kernel = tfpk.MaternThreeHalves(
                amplitude=tf.sqrt(self.variance), 
                length_scale=self.lengthscales
            )

    def Kdiag(self, X):
        # The diagonal of the covariance matrix is always just the variance
        return tf.fill(tf.stack([tf.shape(X)[0]]), tf.squeeze(self.variance))

    def K(self, X, X2=None):
        # We use tf.squeeze to destroy the rogue TFP batch dimension
        if X2 is None:
            # If using CustomLocallyPeriodic, swap 'self.tfp_kernel' for 'self.composite_kernel'
            K_mat = self.tfp_kernel.matrix(X, X)
            return tf.squeeze(K_mat)
        else:
            K_mat = self.tfp_kernel.matrix(X, X2)
            return tf.squeeze(K_mat)

class CustomLocallyPeriodic:
    def __init__(self, variance_np, matern_len_np, periodic_len_np, period_np):
        
        # 1. Initialize variables EXACTLY how PRSSM initializes sensor noise
        # They MUST be in the 'hyperparameters' collection so the optimizer finds them
        self.var_unc = tf.Variable(backward(variance_np), collections=[tf.GraphKeys.GLOBAL_VARIABLES, 'hyperparameters'], name='kern_variance_unc')
        self.var = tf_forward(self.var_unc, name='kern_variance')
        
        self.m_len_unc = tf.Variable(backward(matern_len_np), collections=[tf.GraphKeys.GLOBAL_VARIABLES, 'hyperparameters'], name='matern_len_unc')
        self.m_len = tf_forward(self.m_len_unc, name='matern_len')
        
        self.p_len_unc = tf.Variable(backward(periodic_len_np), collections=[tf.GraphKeys.GLOBAL_VARIABLES, 'hyperparameters'], name='periodic_len_unc')
        self.p_len = tf_forward(self.p_len_unc, name='periodic_len')
        
        self.period_unc = tf.Variable(backward(period_np), collections=[tf.GraphKeys.GLOBAL_VARIABLES, 'hyperparameters'], name='period_unc')
        self.period = tf_forward(self.period_unc, name='period')

        # 2. Build the TFP composite kernel
        self.matern = tfpk.MaternThreeHalves(
            amplitude=tf.sqrt(self.var), 
            length_scale=self.m_len
        )
        self.periodic = tfpk.ExpSinSquared(
            amplitude=tf.cast(1.0, tf.float64), 
            length_scale=self.p_len,
            period=self.period
        )
        self.composite_kernel = self.matern * self.periodic

    def Kdiag(self, X):
        """
        Returns the diagonal of the covariance matrix. 
        For Locally Periodic kernels, this is simply the signal variance.
        """
        return tf.fill(tf.stack([tf.shape(X)[0]]), tf.squeeze(self.var))

    def K(self, X, X2=None):
        # We use tf.squeeze to destroy the rogue TFP batch dimension
        if X2 is None:
            # If using CustomLocallyPeriodic, swap 'self.tfp_kernel' for 'self.composite_kernel'
            K_mat = self.composite_kernel.matrix(X, X)
            return tf.squeeze(K_mat)
        else:
            K_mat = self.composite_kernel.matrix(X, X2)
            return tf.squeeze(K_mat)
        
class ManualLocallyPeriodic:
    def __init__(self, input_dim, variance=None, matern_lengthscales=None, periodic_lengthscales=None, period=None):
        with tf.name_scope('kern'):
            self.input_dim = tf.constant(int(input_dim), name='input_dim')
            
            with tf.name_scope('variance'):
                variance = variance or 1.0
                self.variance_unc = tf.Variable(backward(np.asarray(variance)), dtype=tf.float64, collections=[tf.GraphKeys.GLOBAL_VARIABLES, 'hyperparameters'], name='signal_variance')
                self.variance = tf_forward(self.variance_unc)
                variable_summaries(self.variance, vector=False)

            with tf.name_scope('matern_lengthscales'):
                matern_lengthscales = matern_lengthscales or 360.0
                # ARD vector for the Matern envelope
                self.m_len_unc = tf.Variable(backward(np.asarray(matern_lengthscales)) * tf.ones((self.input_dim, ), dtype=tf.float64), collections=[tf.GraphKeys.GLOBAL_VARIABLES, 'hyperparameters'], name='matern_lengthscales')
                self.m_len = tf_forward(self.m_len_unc)
                variable_summaries(self.m_len)

            with tf.name_scope('periodic_lengthscales'):
                periodic_lengthscales = periodic_lengthscales or 1.5
                # Scalar for wave smoothness
                self.p_len_unc = tf.Variable(backward(np.asarray(periodic_lengthscales)), dtype=tf.float64, collections=[tf.GraphKeys.GLOBAL_VARIABLES, 'hyperparameters'], name='periodic_lengthscales')
                self.p_len = tf_forward(self.p_len_unc)
                variable_summaries(self.p_len, vector=False)

            with tf.name_scope('period'):
                period = period or 72.0
                # ARD vector for the skeletal period
                self.period_unc = tf.Variable(backward(np.asarray(period)) * tf.ones((self.input_dim, ), dtype=tf.float64), collections=[tf.GraphKeys.GLOBAL_VARIABLES, 'hyperparameters'], name='period')
                self.period = tf_forward(self.period_unc)
                variable_summaries(self.period)

    def square_dist(self, X, X2, lengthscales):
        # The ultimate memory-saving math trick
        X_scaled = X / lengthscales
        Xs = tf.reduce_sum(tf.square(X_scaled), 1)
        if X2 is None:
            return -2 * tf.matmul(X_scaled, X_scaled, transpose_b=True) + tf.reshape(Xs, (-1, 1)) + tf.reshape(Xs, (1, -1))
        else:
            X2_scaled = X2 / lengthscales
            X2s = tf.reduce_sum(tf.square(X2_scaled), 1)
            return -2 * tf.matmul(X_scaled, X2_scaled, transpose_b=True) + tf.reshape(Xs, (-1, 1)) + tf.reshape(X2s, (1, -1))

    def Kdiag(self, X):
        return tf.fill(tf.stack([tf.shape(X)[0]]), tf.squeeze(self.variance))

    def K(self, X, X2=None):
        # Calculate Matern-3/2 Component
        r2_matern = self.square_dist(X, X2, self.m_len)
        r_matern = tf.sqrt(tf.maximum(r2_matern, 1e-12))
        sqrt3 = tf.constant(np.sqrt(3.0), dtype=tf.float64)
        k_matern = (1.0 + sqrt3 * r_matern) * tf.exp(-sqrt3 * r_matern)

        # Calculate Periodic Component
        r2_period = self.square_dist(X, X2, self.period)
        r_period = tf.sqrt(tf.maximum(r2_period, 1e-12))
        pi = tf.constant(np.pi, dtype=tf.float64)
        
        sine_term = tf.sin(pi * r_period)
        k_periodic = tf.exp(-2.0 * tf.square(sine_term) / tf.square(self.p_len))

        # Multiply with Variance
        return self.variance * k_matern * k_periodic

def conditional(Xnew, X, kern, f, q_sqrt):

    # compute kernel stuff
    num_data = tf.shape(X)[0]
    Kmn = kern.K(X, Xnew)
    Kmm = kern.K(X) + tf.eye(num_data, dtype=tf.float64) * 1e-8
    Lm = tf.cholesky(Kmm)

    # Compute the projection matrix A
    A = tf.matrix_triangular_solve(Lm, Kmn, lower=True)

    # compute the covariance due to the conditioning
    fvar = kern.Kdiag(Xnew) - tf.reduce_sum(tf.square(A), 0)
    shape = tf.stack([tf.shape(f)[1], 1])
    fvar = tf.tile(tf.expand_dims(fvar, 0), shape)  # D x N x N or D x N

    # another backsubstitution in the unwhitened case
    A = tf.matrix_triangular_solve(tf.transpose(Lm), A, lower=False)

    # construct the conditional mean
    fmean = tf.matmul(A, f, transpose_a=True)

    LTA = A * tf.expand_dims(tf.transpose(q_sqrt), 2)  # D x M x N

    fvar = fvar + tf.reduce_sum(tf.square(LTA), 1)  # D x N
    fvar = tf.transpose(fvar)  # N x D or N x N x D

    return fmean, fvar
