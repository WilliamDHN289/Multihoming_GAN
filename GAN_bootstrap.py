import os
import time
import numpy as np
import pandas as pd
import pyreadr
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from scipy.stats import norm
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import gc
import random


# -----------------------------
# Global random seed control
# -----------------------------
# GLOBAL_SEED = 123

# def set_global_seed(seed=GLOBAL_SEED):
#     """Ensure full reproducibility across Python, NumPy, and TensorFlow."""
#     random.seed(seed)
#     np.random.seed(seed)
#     tf.random.set_seed(seed)

# # Call once at startup
# set_global_seed(GLOBAL_SEED)

tf.keras.backend.clear_session()
gc.collect()

# -----------------------------
# Utility functions
# -----------------------------

def read_rds(path):
    """Read an RDS file using pyreadr and return the contained object.
    Assumes the RDS stores a single object and returns that object (pandas.DataFrame or other).
    """
    result = pyreadr.read_r(path)
    # pyreadr returns a dict: {None: object} for Rds saved with saveRDS
    return list(result.values())[0]


def ann_query(data_array, query_array, k=2):
    """Approximate nearest neighbor query equivalent for yaImpute::ann.
    data_array: 1D or 2D array of candidate points (shape: n_samples, n_features)
    query_array: 1D or 2D array of queries (shape: n_queries, n_features)
    returns: indices (n_queries, k), distances (n_queries, k)
    """
    data = np.asarray(data_array).reshape(-1, 1) if np.asarray(data_array).ndim == 1 else np.asarray(data_array)
    queries = np.asarray(query_array).reshape(-1, 1) if np.asarray(query_array).ndim == 1 else np.asarray(query_array)
    nbrs = NearestNeighbors(n_neighbors=k, algorithm='auto').fit(data)
    dist, idx = nbrs.kneighbors(queries)
    return idx, dist

# -----------------------------
# Core functions 
# -----------------------------

def initialize_parameters():
    # Initial values / Debugging 
    params = dict()
    params['beta0'] = 0.92
    params['mu0'] = 0.75
    params['sig0'] = 1.0
    params['c.beta'] = params['beta0']
    params['c.mu'] = params['mu0']
    params['c.sig'] = params['sig0']
    params['c.beta.m'] = 10
    params['beta.gap'] = 0.025
    params['mu.gap'] = 0.25
    params['learning.rate'] = 1000 # 0.1 # 0.001
    params['gb'] = 100000
    params['gm'] = 100000
    params['gs'] = 100000
    params['min.mu'] = 0
    params['max.mu'] = 3
    params['n.sim'] = 10 # 100
    params['max.sim'] = 1 # 20
    params['via.cost'] = np.array([0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3.0])
    params['via.beta'] = np.array([0.825, 0.85, 0.875, 0.9, 0.925, 0.95, 0.975])
    return params


def is_float_integer(num):
    return num.is_integer()


def bootstrap_drivers(ddl, seed=123):
    rng = np.random.default_rng(seed)
    drv_unique = np.sort(ddl['drv_id'].unique())
    drvlist_boot = rng.choice(drv_unique, size=len(drv_unique), replace=True)
    drv_counts = pd.Series(drvlist_boot).value_counts().rename_axis('drv_id').reset_index(name='freq')
    drvlist_unique = np.sort(drv_counts['drv_id'].unique())
    return drvlist_boot, drvlist_unique, drv_counts


def load_initial_data(apply_bootstrap=True, seed=123):
    """
    Load fdf0 and ddl, optionally applying bootstrap resampling to drivers.
    """
    fdf0 = read_rds('/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/fdf0.Rds')
    ddl = read_rds('/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/ddwd_201707.Rds')
    drv_unique = np.sort(ddl['drv_id'].unique())
    n_drivers = len(drv_unique)

    if apply_bootstrap:
        drvlist_boot, drvlist_unique, drv_counts = bootstrap_drivers(ddl, seed)
        print(f"[Bootstrap] Original drivers: {n_drivers}, Bootstrapped drivers: {len(drvlist_boot)} (with replacement)")
        return fdf0, ddl, drvlist_boot, drvlist_unique, drv_counts
    else:
        return fdf0, ddl, drv_unique, drv_unique, pd.DataFrame({'drv_id': drv_unique, 'freq': 1})


def prepare_costs0(drvlist, n_sim, seed=123):
    rng = np.random.default_rng(seed)
    rows = []
    for drv in drvlist:
        for sim in range(1, n_sim + 1):
            rows.append((drv, sim, rng.random()))
    costs0 = pd.DataFrame(rows, columns=['drv_id', 'sim_id', 'eps'])
    return costs0


def pnorm(x, mean=0, sd=1):
    return norm.cdf(x, loc=mean, scale=sd)


def qnorm(p, mean=0, sd=1):
    return norm.ppf(p, loc=mean, scale=sd)


def pull_simulated_outcomes_for_betas(
    bv1, bv2, via_costs, max_sim,
    results_dir='/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/gan',
    default_file="simo_0.925_1_1.Rds"
):
    """
    Read and stack simulated results files.
    If a file doesn't exist, use a default fallback file.
    Returns a single pandas.DataFrame equivalent to 'csimo'.
    """
    csimo_list = []
    default_path = os.path.join(results_dir, default_file)

    for c_sim in range(1, max_sim + 1):
        for mu in via_costs:
            # Construct paths (handle integer vs float)
            if is_float_integer(mu):
                path1 = os.path.join(results_dir, f"simo_{bv1}_{int(mu)}_{c_sim}.Rds")
                path2 = os.path.join(results_dir, f"simo_{bv2}_{int(mu)}_{c_sim}.Rds")
            else:
                path1 = os.path.join(results_dir, f"simo_{bv1}_{mu}_{c_sim}.Rds")
                path2 = os.path.join(results_dir, f"simo_{bv2}_{mu}_{c_sim}.Rds")

            # Fallback if file doesn't exist
            if not os.path.exists(path1):
                print(f"Warning: {path1} not found. Using default {default_path} instead.")
                path1 = default_path
            if not os.path.exists(path2):
                print(f"Warning: {path2} not found. Using default {default_path} instead.")
                path2 = default_path

            # Read RDS and append
            try:
                df1 = read_rds(path1)
                csimo_list.append(df1)
            except Exception as e:
                print(f"Error reading {path1}: {e}")

            try:
                df2 = read_rds(path2)
                csimo_list.append(df2)
            except Exception as e:
                print(f"Error reading {path2}: {e}")

    if len(csimo_list) == 0:
        raise RuntimeError("No valid simulation files were loaded — check your directory or default file.")

    csimo = pd.concat(csimo_list, ignore_index=True)
    return csimo


def dummy_dlq_and_aggregate(csimo, max_sim):
    """Convert dlq into dummy columns and aggregate across sim_id 
    Returns csm aggregated with proportions p1..p20 (no p7).
    Assumes csimo has columns: drv_id, date, beta, mu, dhq, dlq, sim_id
    """
    # --- Step 0: pre-process to avoid the explotion of groupby ---
    # Precise the date to "day" rather than "second"
    csimo['date'] = pd.to_datetime(csimo['date']).dt.date
    # Make sure dhq is discriete int
    csimo['dhq'] = csimo['dhq'].round().astype(int)

    # --- Step 1: change dlq to dummiy variable---
    dlq_dummies = pd.get_dummies(csimo['dlq'], prefix='dlq')
    csimo = pd.concat([csimo.drop(columns=['dlq']), dlq_dummies], axis=1)

    # --- Step 2: Ensure each dummy col exists ---
    expected_cols = [f'dlq_{i}' for i in range(1, 21) if i != 7]
    for col in expected_cols:
        if col not in csimo.columns:
            csimo[col] = 0

    # --- Step 3: Aggrate with each groups ---
    group_cols = ['drv_id', 'date', 'beta', 'mu', 'dhq']
    csimo = csimo.sort_values(['drv_id', 'date', 'beta', 'mu', 'sim_id'])
    summed = csimo.groupby(group_cols, observed=True)[expected_cols].sum().reset_index()

    # --- Step 4: Turn to probability ---
    for col in expected_cols:
        newcol = 'p' + col.split('_')[1]
        summed[newcol] = summed[col] / max_sim

    # --- Step 5: Keep the needed cols ---
    pcols = ['p' + str(i) for i in range(1, 21) if i != 7]
    keep_cols = group_cols + pcols
    csm = summed[keep_cols]
    csm = csm.dropna()

    return csm


def interpolate_and_compute_derivatives(csm, costs, bv1, bv2, c_beta, params):
    """Perform interpolation steps, weight assignment, and aggregation to compute cc, cdb, cdm, cds analogous to R logic.
    Returns aggregated DataFrames cc, cdb, cdm, cds for a single simulation id.
    Note: This function implements the core interpolation / weight math using pandas operations.
    """
    mu_gap = params['mu.gap']
    beta_gap = params['beta.gap']
    # merge csm with costs (one sim) on drv_id
    merged = pd.merge(csm, costs[['drv_id','sim_id','eps','mui','cv1','cv2','dcdb','dcdm','dcds']], on='drv_id', how='inner')
    merged = merged[(merged['mu'] == merged['cv1']) | (merged['mu'] == merged['cv2'])]
    # ensure ordering of beta bounds
    small_beta = min(bv1, bv2)
    big_beta = max(bv1, bv2)
    bv1 = small_beta
    bv2 = big_beta
    merged['small.mu'] = np.where(merged['cv1'] <= merged['cv2'], merged['cv1'], merged['cv2'])
    merged['big.mu'] = np.where(merged['cv1'] < merged['cv2'], merged['cv2'], merged['cv1'])

    # create copies for dq/dbeta, dq/dmu, dq/dsigma
    c_csm = merged.copy()
    c_dqdb = merged.copy()
    c_dqdm = merged.copy()
    c_dqds = merged.copy()


    # assign weights 
    if bv1 == bv2:
        # only mu interpolation
        # for q
        cond1 = (c_csm['mu'] == c_csm['small.mu']) & (c_csm['beta'] == small_beta)
        cond2 = (c_csm['mu'] == c_csm['big.mu']) & (c_csm['beta'] == small_beta)
        c_csm.loc[cond1, 'weight'] = (c_csm.loc[cond1, 'big.mu'] - c_csm.loc[cond1, 'mui']) / mu_gap
        c_csm.loc[cond2, 'weight'] = (c_csm.loc[cond2, 'mui'] - c_csm.loc[cond2, 'small.mu']) / mu_gap
        # dq/dbeta zeros
        c_dqdb['weight'] = 0
        # dq/dmu
        c_dqdm.loc[cond1, 'weight'] = -1.0 / mu_gap
        c_dqdm.loc[cond2, 'weight'] = 1.0 / mu_gap
        # dq/dsigma
        c_dqds.loc[cond1, 'weight'] = -c_dqds.loc[cond1, 'dcds'] / mu_gap
        c_dqds.loc[cond2, 'weight'] = c_dqds.loc[cond2, 'dcds'] / mu_gap
    else:
        # Bilinear interpolation across beta and mu grid
        small_mu_mask = (c_csm['mu'] == c_csm['small.mu'])
        big_mu_mask = (c_csm['mu'] == c_csm['big.mu'])
        sb = small_beta
        bb = big_beta
        cb = c_beta
        # q weights
        c_csm.loc[small_mu_mask & (c_csm['beta'] == sb), 'weight'] = (c_csm.loc[small_mu_mask,'big.mu'] - c_csm.loc[small_mu_mask,'mui'])*(bb - cb)/(beta_gap*mu_gap)
        c_csm.loc[big_mu_mask & (c_csm['beta'] == sb), 'weight'] = (c_csm.loc[big_mu_mask,'mui'] - c_csm.loc[big_mu_mask,'small.mu'])*(bb - cb)/(beta_gap*mu_gap)
        c_csm.loc[small_mu_mask & (c_csm['beta'] == bb), 'weight'] = (c_csm.loc[small_mu_mask,'big.mu'] - c_csm.loc[small_mu_mask,'mui'])*(cb - sb)/(beta_gap*mu_gap)
        c_csm.loc[big_mu_mask & (c_csm['beta'] == bb), 'weight'] = (c_csm.loc[big_mu_mask,'mui'] - c_csm.loc[big_mu_mask,'small.mu'])*(cb - sb)/(beta_gap*mu_gap)

        # dq/dbeta weights
        c_dqdb.loc[small_mu_mask & (c_dqdb['beta'] == sb), 'weight'] = -(c_dqdb.loc[small_mu_mask,'big.mu'] - c_dqdb.loc[small_mu_mask,'mui'])/(beta_gap*mu_gap)
        c_dqdb.loc[big_mu_mask & (c_dqdb['beta'] == sb), 'weight'] = -(c_dqdb.loc[big_mu_mask,'mui'] - c_dqdb.loc[big_mu_mask,'small.mu'])/(beta_gap*mu_gap)
        c_dqdb.loc[small_mu_mask & (c_dqdb['beta'] == bb), 'weight'] = (c_dqdb.loc[small_mu_mask,'big.mu'] - c_dqdb.loc[small_mu_mask,'mui'])/(beta_gap*mu_gap)
        c_dqdb.loc[big_mu_mask & (c_dqdb['beta'] == bb), 'weight'] = (c_dqdb.loc[big_mu_mask,'mui'] - c_dqdb.loc[big_mu_mask,'small.mu'])/(beta_gap*mu_gap)

        # dq/dmu weights
        c_dqdm.loc[small_mu_mask & (c_dqdm['beta'] == sb), 'weight'] = -(bb - cb)/(beta_gap*mu_gap)
        c_dqdm.loc[big_mu_mask & (c_dqdm['beta'] == sb), 'weight'] = (bb - cb)/(beta_gap*mu_gap)
        c_dqdm.loc[small_mu_mask & (c_dqdm['beta'] == bb), 'weight'] = -(cb - sb)/(beta_gap*mu_gap)
        c_dqdm.loc[big_mu_mask & (c_dqdm['beta'] == bb), 'weight'] = (cb - sb)/(beta_gap*mu_gap)

        # dq/dsigma weights
        c_dqds.loc[small_mu_mask & (c_dqds['beta'] == sb), 'weight'] = -(bb - cb)*c_dqds.loc[small_mu_mask,'dcds']/(beta_gap*mu_gap)
        c_dqds.loc[big_mu_mask & (c_dqds['beta'] == sb), 'weight'] = (bb - cb)*c_dqds.loc[big_mu_mask,'dcds']/(beta_gap*mu_gap)
        c_dqds.loc[small_mu_mask & (c_dqds['beta'] == bb), 'weight'] = -(cb - sb)*c_dqds.loc[small_mu_mask,'dcds']/(beta_gap*mu_gap)
        c_dqds.loc[big_mu_mask & (c_dqds['beta'] == bb), 'weight'] = (cb - sb)*c_dqds.loc[big_mu_mask,'dcds']/(beta_gap*mu_gap)

    # Columns to include and transform
    inc_cols = ['p1','p2','p3','p4','p5','p6','p8','p9','p10','p11','p12','p13','p14','p15','p16','p17','p18','p19','p20']
    # multiply row values by weights
    for col in inc_cols:
        c_csm[col] = c_csm[col] * c_csm['weight']
        c_dqdb[col] = c_dqdb[col] * c_dqdb['weight']
        c_dqdm[col] = c_dqdm[col] * c_dqdm['weight']
        c_dqds[col] = c_dqds[col] * c_dqds['weight']

    # Sum over date and hour
    agg_cols = {col:'sum' for col in inc_cols}
    cc = c_csm.groupby(['date','dhq'])[inc_cols].sum().reset_index()
    cc['sum.row'] = cc[inc_cols].sum(axis=1)
    cc['sum.date'] = cc.groupby('date')['sum.row'].transform('sum')

    for col in inc_cols:
        cc[col] = np.where(cc['sum.date'] == 0, 0, cc[col] / cc['sum.date'])

    cdb = c_dqdb.groupby(['date','dhq'])[inc_cols].sum().reset_index()
    cdb['sum.row'] = cdb[inc_cols].sum(axis=1)
    cdb['sum.date'] = cdb.groupby('date')['sum.row'].transform('sum')

    for col in inc_cols:
        cdb[col] = np.where(cdb['sum.date'] == 0, 0, cdb[col] / cdb['sum.date'])

    cdm = c_dqdm.groupby(['date','dhq'])[inc_cols].sum().reset_index()
    cdm['sum.row'] = cdm[inc_cols].sum(axis=1)
    cdm['sum.date'] = cdm.groupby('date')['sum.row'].transform('sum')
    
    for col in inc_cols:
        cdm[col] = np.where(cdm['sum.date'] == 0, 0, cdm[col] / cdm['sum.date'])

    cds = c_dqds.groupby(['date','dhq'])[inc_cols].sum().reset_index()
    cds['sum.row'] = cds[inc_cols].sum(axis=1)
    cds['sum.date'] = cds.groupby('date')['sum.row'].transform('sum')

    for col in inc_cols:
        cds[col] = np.where(cds['sum.date'] == 0, 0, cds[col] / cds['sum.date'])

    # Expand to all hours 7:23 for each date, filling NA with 0, and add sim_id, wd
    all_hours = pd.DataFrame([(d,h) for d in cc['date'].unique() for h in range(7,24)], columns=['date','dhq'])
    cc = pd.merge(all_hours, cc, on=['date','dhq'], how='left')
    for col in inc_cols:
        cc[col] = cc[col].fillna(0)
    # sim_id not available here; will be set by caller
    # wd: weekday with Monday=1 matching lubridate::wday(..., week_start=1)
    cc['wd'] = pd.to_datetime(cc['date']).dt.weekday + 1

    cdb = pd.merge(all_hours, cdb, on=['date','dhq'], how='left')
    for col in inc_cols:
        cdb[col] = cdb[col].fillna(0)
    cdb['wd'] = pd.to_datetime(cdb['date']).dt.weekday + 1

    cdm = pd.merge(all_hours, cdm, on=['date','dhq'], how='left')
    for col in inc_cols:
        cdm[col] = cdm[col].fillna(0)
    cdm['wd'] = pd.to_datetime(cdm['date']).dt.weekday + 1

    cds = pd.merge(all_hours, cds, on=['date','dhq'], how='left')
    for col in inc_cols:
        cds[col] = cds[col].fillna(0)
    cds['wd'] = pd.to_datetime(cds['date']).dt.weekday + 1

    return cc, cdb, cdm, cds


def build_model(input_dim, hidden_units=[128, 64], l2_reg=1e-4):
    """
    Builds a WGAN-GP style critic network (no sigmoid, no dropout).
    Returns a Keras model mapping input -> critic score.
    """
    inputs = keras.Input(shape=(input_dim,))
    x = inputs
    for h in hidden_units:
        x = layers.Dense(h, kernel_regularizer=keras.regularizers.l2(l2_reg))(x)
        x = layers.LayerNormalization()(x)
        x = layers.LeakyReLU(alpha=0.2)(x)
    outputs = layers.Dense(1)(x)   # unbounded critic score
    model = keras.Model(inputs, outputs, name="critic")
    return model


def train_and_compute_gradients(
    model, train_x, train_y, test_x, test_y,
    epochs=5, batch_size=128, grad_batch_size=512,
    lambda_gp=10.0, lr=1e-4, n_critic=5
):
    """
    Trains a WGAN-GP style critic on real/fake data.
    Keeps inputs same as before; returns (gradients, mean_loss).
    """
    opt = keras.optimizers.Adam(learning_rate=lr, beta_1=0.5, beta_2=0.9)

    real_x = train_x[train_y == 0]
    fake_x = train_x[train_y == 1]
    num_real, num_fake = len(real_x), len(fake_x)
    total_batches = max(num_real, num_fake) // batch_size

    @tf.function
    def gradient_penalty(real_batch, fake_batch):
        """Computes gradient penalty term."""
        alpha = tf.random.uniform([tf.shape(real_batch)[0], 1], 0.0, 1.0)
        interpolates = alpha * real_batch + (1 - alpha) * fake_batch
        with tf.GradientTape() as tape:
            tape.watch(interpolates)
            d_interp = model(interpolates, training=True)
        grads = tape.gradient(d_interp, interpolates)
        slopes = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=1) + 1e-12)
        gp = tf.reduce_mean((slopes - 1.0) ** 2)
        return gp

    # --- Training loop (critic only) ---
    for epoch in range(epochs):
        for _ in range(total_batches):
            for _ in range(n_critic):
                # Sample minibatches of real and fake
                ridx = np.random.randint(0, num_real, size=batch_size)
                fidx = np.random.randint(0, num_fake, size=batch_size)
                real_batch = tf.convert_to_tensor(real_x[ridx], dtype=tf.float32)
                fake_batch = tf.convert_to_tensor(fake_x[fidx], dtype=tf.float32)

                with tf.GradientTape() as tape:
                    real_out = model(real_batch, training=True)
                    fake_out = model(fake_batch, training=True)
                    gp = gradient_penalty(real_batch, fake_batch)
                    loss = tf.reduce_mean(fake_out) - tf.reduce_mean(real_out) + lambda_gp * gp

                grads = tape.gradient(loss, model.trainable_variables)
                opt.apply_gradients(zip(grads, model.trainable_variables))

        print(f"Epoch {epoch+1}/{epochs} — Critic loss: {float(loss):.4f}")

    # -------------------------
    # Gradient computation on test_x
    # -------------------------
    all_grads = []
    all_losses = []

    for i in range(0, len(test_x), grad_batch_size):
        x_batch = tf.convert_to_tensor(test_x[i:i+grad_batch_size], dtype=tf.float32)
        y_batch = tf.convert_to_tensor(test_y[i:i+grad_batch_size], dtype=tf.float32)

        with tf.GradientTape() as tape:
            tape.watch(x_batch)
            preds = model(x_batch, training=False)
            # Wasserstein loss (sign according to real/fake labels)
            # Here we assume label 0=real, 1=fake
            loss_vals = (tf.reduce_mean(preds[y_batch == 1]) -
                         tf.reduce_mean(preds[y_batch == 0]))
            oloss = tf.abs(loss_vals)  # magnitude for interpretability

        grads = tape.gradient(oloss, x_batch)
        all_grads.append(grads.numpy())
        all_losses.append(oloss.numpy())

    grads = np.vstack(all_grads)
    mean_loss = np.mean(all_losses)
    return grads, mean_loss


# -----------------------------
# High-level orchestration: main loop
# -----------------------------

def run_adversarial_loop():
    tf.keras.backend.clear_session()
    gc.collect()

    params = initialize_parameters()
    fdf0, ddl, drvlist, drvlist_unique, drv_counts = load_initial_data(apply_bootstrap=True, seed=123)
    n_drivers = len(drvlist_unique)
    costs0 = prepare_costs0(drvlist, params['n.sim'], seed=123)

    # Log file 
    log_path = os.path.join('/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/GAN_bootstrap_result/log', f"adversarial_output_{params['beta0']}_{params['mu0']}_{params['sig0']}_{params['learning.rate']}.txt")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    # Csv file
    csv_path = os.path.join('/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/GAN_bootstrap_result/csv', f"adversarial_{params['beta0']}_{params['mu0']}_{params['sig0']}_{params['learning.rate']}.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    # Tracking files
    checkpoint_dir = "/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/GAN_bootstrap_result/checkpoints"
    model_dir = "/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/GAN_bootstrap_result/model"
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    created = 0
    c_beta = params['c.beta']
    c_mu = params['c.mu']
    c_sig = params['c.sig']
    gb = params['gb']; gm = params['gm']; gs = params['gs']

    with open(log_path, 'w') as logf:
        logf.write(f"Initial beta / mu / sigma: {params['beta0']} / {params['mu0']} / {params['sig0']}, Learning rate: {params['learning.rate']}\n")

    # main while loop
    print("Start while")
    with open(log_path, 'a') as logf:
        logf.write(f"############################################### Start Loop ###############################################\n")

    # Basic setting before starting the loops
    rep = 1
    model = None

    lf = 1.2 # Learning rate factors if sign consistent
    lb = 0.7 # Learning rate factors if sign flips
    prev_gb, prev_gm, prev_gs = 0.0, 0.0, 0.0

    loss_history = [] 

    # while not (abs(gb) <= 0.001 and abs(gm) <= 0.001 and abs(gs) <= 0.001) and (c_beta > 0.83 and c_mu > 0 and c_sig > 0 and c_beta < 0.95 and c_mu < 3):
    while rep < 21:
        print(f"Running loop {rep}")
        print(f"Current values: beta = {c_beta}, mu = {c_mu}, sigma = {c_sig}")
        with open(log_path, 'a') as logf:
            logf.write(f"Current beta / mu / sigma: {c_beta} / {c_mu} / {c_sig} \n")

        start_iter = time.time()

        # VIA BETA nearest neighbors
        if np.isin(c_beta, params['via.beta']):
            bv1 = c_beta; bv2 = c_beta; wbv1 = 1.0; wbv2 = 0.0
        else:
            idx, dist = ann_query(params['via.beta'], np.array([c_beta]), k=2)
            # idx: (1,2)
            bv1 = params['via.beta'][idx[0,0]]
            bv2 = params['via.beta'][idx[0,1]]
            wbv1 = 1.0/(dist[0,0] + 1e-6)
            wbv2 = 1.0/(dist[0,1] + 1e-6)
            s = wbv1 + wbv2
            wbv1 = wbv1/s
            wbv2 = wbv2/s
        print("Step 1: Nearest neighbor search done")

        # Compute F.a, F.b and mui assignments
        F_a = pnorm(params['min.mu'], mean=c_mu, sd=c_sig)
        F_b = pnorm(params['max.mu'], mean=c_mu, sd=c_sig)
        costs = costs0.copy()
        costs['u'] = costs['eps'] * (F_b - F_a) + F_a
        costs['mui'] = qnorm(costs['u'], mean=c_mu, sd=c_sig)
        costs['dcdb'] = 0
        costs['dcdm'] = 1
        # dcds: qnorm(pnorm(min.mu) + eps * (pnorm(max.mu) - pnorm(min.mu)))
        base_pmin = pnorm(params['min.mu'])
        base_pmax = pnorm(params['max.mu'])
        costs['dcds'] = qnorm(base_pmin + costs['eps'] * (base_pmax - base_pmin))

        # ANN for via.cost against mui
        idxs, dists = ann_query(params['via.cost'], costs['mui'].values.reshape(-1,1), k=2)
        # map to columns cv1, cv2 and compute weights
        costs['cv1'] = params['via.cost'][idxs[:,0]]
        costs['cv2'] = params['via.cost'][idxs[:,1]]
        costs['wcv1'] = 1.0/(dists[:,0] + 1e-6)
        costs['wcv2'] = 1.0/(dists[:,1] + 1e-6)
        costs['sum_weights'] = costs['wcv1'] + costs['wcv2']
        costs['wcv1'] = costs['wcv1'] / costs['sum_weights']
        costs['wcv2'] = costs['wcv2'] / costs['sum_weights']
        costs.drop(columns=['sum_weights'], inplace=True)

        # Pull simulated outcomes for the particular betas
        t0 = time.time()
        csimo = pull_simulated_outcomes_for_betas(bv1, bv2, params['via.cost'], params['max.sim'], results_dir='/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/gan')
        print("Step 2: Pull completed, shape:", csimo.shape)
        t1 = time.time()
        print(f"Pulled simulated outcomes in {t1-t0:.2f} seconds")
        with open(log_path, 'a') as logf:
            logf.write(f"Pulled simulated outcomes in {t1-t0:.2f} seconds \n")

        csm = dummy_dlq_and_aggregate(csimo, params['max.sim'])
        print("Step 3: dummy_dlq_and_aggregate done, shape:", csm.shape)

        # For each simulation (1..n.sim) build fino, findb, findm, finds
        fino_list, findb_list, findm_list, finds_list = [], [], [], []
        for c_sim in range(1, params['n.sim'] + 1):
            c_costs = costs[costs['sim_id'] == c_sim][['drv_id','sim_id','eps','mui','cv1','cv2','dcdb','dcdm','dcds']]
            # merge will be done inside interpolate function
            cc, cdb, cdm, cds = interpolate_and_compute_derivatives(csm, c_costs, bv1, bv2, c_beta, params)
            cc['sim_id'] = c_sim; cdb['sim_id'] = c_sim; cdm['sim_id'] = c_sim; cds['sim_id'] = c_sim
            # rename dhq -> h_quit and keep columns same as R's fino etc
            rename_map = { 'dhq':'h_quit' }
            cc = cc.rename(columns=rename_map)
            cdb = cdb.rename(columns=rename_map)
            cdm = cdm.rename(columns=rename_map)
            cds = cds.rename(columns=rename_map)
            # select columns ordering as R
            cols_keep = ['sim_id','wd','h_quit'] + [f'p{i}' for i in range(1,21) if i != 7]
            fino_list.append(cc[cols_keep])
            findb_list.append(cdb[cols_keep])
            findm_list.append(cdm[cols_keep])
            finds_list.append(cds[cols_keep])

        # Concat at the last time to avoid crushing
        fino = pd.concat(fino_list, ignore_index=True)
        findb = pd.concat(findb_list, ignore_index=True)
        findm = pd.concat(findm_list, ignore_index=True)
        finds = pd.concat(finds_list, ignore_index=True)

        
        # mark simulated
        fino['status'] = 0

        # Stack actual fdf0 on top of simulated ones
        fdf = fdf0.copy()
        fdf.columns.values[1:19] = fino.columns[3:21]
        if 'p20' not in fdf.columns:
            fdf['p20'] = 0
        fdf = fdf[['wd','h_quit'] + [f'p{i}' for i in range(1,21) if i!=7] + ['status']]
        simonly = fino[['wd','h_quit'] + [f'p{i}' for i in range(1,21) if i!=7] + ['status']]

        # GAN training
        t2 = time.time()
        print("Step 4: Starting GAN training")

        # --- Combine real (fdf) and fake (simonly) data ---
        real_data = fdf.copy()
        fake_data = simonly.copy()

        # Combine and shuffle
        train_data = pd.concat([real_data, fake_data], ignore_index=True)
        train_data = train_data.sample(frac=1.0, random_state=42).reset_index(drop=True)

        # Split for test 
        split_idx = int(0.8 * len(train_data))
        test_data = train_data.iloc[split_idx:]
        train_data = train_data.iloc[:split_idx]

        # Separate features and labels
        train_x = train_data.drop(columns=['status','wd','h_quit']).values
        train_y = train_data['status'].values
        test_x = test_data.drop(columns=['status','wd','h_quit']).values
        test_y = test_data['status'].values

        scaler = StandardScaler()
        train_x = scaler.fit_transform(train_x)
        test_x = scaler.transform(test_x)
        
        if model is None:
            model = build_model(train_x.shape[1])

        gradients, oloss = train_and_compute_gradients(model, train_x, train_y, test_x, test_y)
        loss_history.append(oloss)
        print(f"Current loss: {loss_history}")
        with open(log_path, 'a') as logf:
            logf.write(f"Loss history: {loss_history} \n")

        ## Save model weights each loop 
        model_path = os.path.join(model_dir, f"critic_loop_{rep}.h5")
        model.save(model_path)

        ## Save checkpoint (parameters, optimizer state, losses)
        checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_loop_{rep}.npz")
        np.savez(
            checkpoint_path,
            loop=rep,
            beta=c_beta,
            mu=c_mu,
            sigma=c_sig,
            gb=gb,
            gm=gm,
            gs=gs,
            loss_history=np.array(loss_history),
        )
        print(f"Saved checkpoint and model for loop {rep}")
        with open(log_path, 'a') as logf:
            logf.write(f"Saved model and checkpoint for loop {rep}\\n")
        
        t3 = time.time()
        with open(log_path, 'a') as logf:
            logf.write(f"Training model in {t3-t2:.2f} seconds \n")

        # gradients shape: (n_test_rows, n_features)
        # Now load dxdb, dxdm, dxds (these correspond to findb, findm, finds without sim_id,wd,h_quit)
        dxdb = findb.drop(columns=['sim_id','wd','h_quit']).astype(float).values
        dxdm = findm.drop(columns=['sim_id','wd','h_quit']).astype(float).values
        dxds = finds.drop(columns=['sim_id','wd','h_quit']).astype(float).values

        # ensure same shapes as gradients; if necessary take first N rows
        min_rows = min(gradients.shape[0], dxdb.shape[0], dxdm.shape[0], dxds.shape[0])
       
        # gradients returned is 2D (n_samples, n_features)
        grads = gradients[:min_rows,:]
        dxdb2 = dxdb[:min_rows,:]
        dxdm2 = dxdm[:min_rows,:]
        dxds2 = dxds[:min_rows,:]
        grads = np.clip(grads, -1e1, 10)
        dxdb2 = np.clip(dxdb2, -1e1, 10)
        dxdm2 = np.clip(dxdm2, -1e1, 10)
        dxds2 = np.clip(dxds2, -1e1, 10)

        print(np.nanmax(grads), np.nanmax(dxdb2), np.nanmax(dxdm2), np.nanmax(dxds2))

        dlossdb = grads * dxdb2
        dlossdm = grads * dxdm2
        dlossds = grads * dxds2

        gb = float(np.nanmean(dlossdb))
        gm = float(np.nanmean(dlossdm))
        gs = float(np.nanmean(dlossds))

        # ----- element-wise gradient update scaling -----
        def scale_grad(g, g_prev):
            if g_prev == 0:
                return g
            if np.sign(g) == np.sign(g_prev):
                return g * lf
            else:
                return g * lb

        gb = scale_grad(gb, prev_gb)
        gm = scale_grad(gm, prev_gm)
        gs = scale_grad(gs, prev_gs)

        # store for next iter
        prev_gb, prev_gm, prev_gs = gb, gm, gs
        # ------------------------------------------------

        print(f"grad_beta = {gb}, grad_mu = {gm}, grad_sigma = {gs}")
        print(f"new_beta = {c_beta - gb*params['learning.rate']}, new_mu = {c_mu - gm*params['learning.rate']}, new_sigma = {c_sig - gs*params['learning.rate']}")

        if np.isnan(gb) or np.isnan(gm) or np.isnan(gs): # or np.nanmean(dlossdb) < 0.001 or np.nanmean(dlossdm) < 0.001  or np.nanmean(dlossds) < 0.001 : # Limit the influence of interpolate
            gb = np.random.rand()
            gm = np.random.rand()
            gs = np.random.rand()
            print(f"new_beta (random) = {c_beta - gb*params['learning.rate']}, new_mu = {c_mu - gm*params['learning.rate']}, new_sigma = {c_sig - gs*params['learning.rate']}")
        else:
            if c_beta - gb*params['learning.rate'] >= 0.98:
                gb = 0

        ## write csv 
        row = pd.DataFrame([[c_beta, c_mu, c_sig, gb, gm, gs]])
        if created == 0:
            row.to_csv(csv_path, index=False, header=False)
            created = 1
        else:
            row.to_csv(csv_path, mode='a', index=False, header=False)

        c_beta = c_beta - gb*params['learning.rate']
        c_mu = c_mu - gm*params['learning.rate']
        c_sig = c_sig - gs*params['learning.rate']

        # write log
        with open(log_path, 'a') as logf:
            logf.write(f"[1] grad_beta = {gb}, grad_mu = {gm}, grad_sigma = {gs} \n")
        with open(log_path, 'a') as logf:
            logf.write(f"[2] new_beta = {c_beta}, new_mu = {c_mu}, new_sigma = {c_sig} \n")

        iter_time = time.time() - start_iter
        print(f"Iteration took {iter_time:.2f} seconds")
        with open(log_path, 'a') as logf:
            logf.write(f"Total iteration: {iter_time:.2f} seconds \n")

        # Delete large dataframe to avoid crushing
        del csimo, csm, fino, findb, findm, finds, train_data, test_data
        

        # Avoid too much loop
        if rep > 20:
            break
        else:
            rep += 1

    
    print("Loop finished")

    ## Graph save path
    loss_dir = "/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/GAN_bootstrap_result/loss"
    os.makedirs(loss_dir, exist_ok=True)
    loss_plot_path = os.path.join(loss_dir, "loss_curve_2.png")
    print(f"Loss history: {loss_history}")

    ## Plot and save
    plt.figure(figsize=(8,5))
    plt.plot(loss_history, marker='o')
    plt.xlabel("Iteration")
    plt.ylabel("Objective Loss (oloss)")
    plt.title("Adversarial Training Loss over Iterations")
    plt.savefig(loss_plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    tf.keras.backend.clear_session()
    gc.collect()
    os._exit(0)
    

if __name__ == '__main__':
    run_adversarial_loop()