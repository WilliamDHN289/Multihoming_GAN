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
    params['beta0'] = 0.94 # 0.93
    params['mu0'] = 0.75 # 0.5 # 
    params['sig0'] = 1.0
    params['c.beta'] = params['beta0']
    params['c.mu'] = params['mu0']
    params['c.sig'] = params['sig0']
    params['c.beta.m'] = 10
    params['beta.gap'] = 0.025
    params['mu.gap'] = 0.25
    params['learning.rate'] = 0.01 # 0.001
    params['gb'] = 100000
    params['gm'] = 100000
    params['gs'] = 100000
    params['min.mu'] = 0
    params['max.mu'] = 3
    params['n.sim'] = 100
    params['max.sim'] = 20
    params['via.cost'] = np.array([0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3.0])
    params['via.beta'] = np.array([0.825, 0.85, 0.875, 0.9, 0.925, 0.95, 0.975])
    return params


def is_float_integer(num):
    return num.is_integer()


def load_initial_data():
    # Load fdf0 and ddl 
    fdf0 = read_rds('/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/fdf0.Rds')
    ddl = read_rds('/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/ddwd_201707.Rds')
    drvlist = np.sort(ddl['drv_id'].unique())
    n_drivers = len(drvlist)
    return fdf0, ddl, drvlist, n_drivers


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


def pull_simulated_outcomes_for_betas(bv1, bv2, via_costs, max_sim, results_dir='/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/gan'):
    """Read and stack simulated results files 
    Returns a single pandas.DataFrame equivalent to 'csimo' 
    """
    csimo_list = []
    for c_sim in range(1, max_sim + 1):
        for mu in via_costs:
            if (is_float_integer(mu)):
                path1 = os.path.join(results_dir, f"simo_{bv1}_{int(mu)}_{c_sim}.Rds")
                path2 = os.path.join(results_dir, f"simo_{bv2}_{int(mu)}_{c_sim}.Rds")
            else:
                path1 = os.path.join(results_dir, f"simo_{bv1}_{mu}_{c_sim}.Rds")
                path2 = os.path.join(results_dir, f"simo_{bv2}_{mu}_{c_sim}.Rds")
            df1 = read_rds(path1)
            df1 = df1.sample(n=100, random_state=42) if len(df1) > 100 else df1   # prevent from large file for debugging
            csimo_list.append(df1)
            df2 = read_rds(path2)
            df2 = df2.sample(n=100, random_state=42) if len(df2) > 100 else df2   # prevent from large file for debugging
            csimo_list.append(df2)
    csimo = pd.concat(csimo_list, ignore_index=True)
    # csimo = csimo.dropna()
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
        c_dqdb.loc[small_mu_mask & (c_dqdb['beta'] == sb), 'weight'] = abs(-(c_dqdb.loc[small_mu_mask,'big.mu'] - c_dqdb.loc[small_mu_mask,'mui'])/(beta_gap*mu_gap))
        c_dqdb.loc[big_mu_mask & (c_dqdb['beta'] == sb), 'weight'] = abs(-(c_dqdb.loc[big_mu_mask,'mui'] - c_dqdb.loc[big_mu_mask,'small.mu'])/(beta_gap*mu_gap))
        c_dqdb.loc[small_mu_mask & (c_dqdb['beta'] == bb), 'weight'] = abs((c_dqdb.loc[small_mu_mask,'big.mu'] - c_dqdb.loc[small_mu_mask,'mui'])/(beta_gap*mu_gap))
        c_dqdb.loc[big_mu_mask & (c_dqdb['beta'] == bb), 'weight'] = abs((c_dqdb.loc[big_mu_mask,'mui'] - c_dqdb.loc[big_mu_mask,'small.mu'])/(beta_gap*mu_gap))

        # dq/dmu weights
        c_dqdm.loc[small_mu_mask & (c_dqdm['beta'] == sb), 'weight'] = abs(-(bb - cb)/(beta_gap*mu_gap))
        c_dqdm.loc[big_mu_mask & (c_dqdm['beta'] == sb), 'weight'] = abs((bb - cb)/(beta_gap*mu_gap))
        c_dqdm.loc[small_mu_mask & (c_dqdm['beta'] == bb), 'weight'] = abs(-(cb - sb)/(beta_gap*mu_gap))
        c_dqdm.loc[big_mu_mask & (c_dqdm['beta'] == bb), 'weight'] = abs((cb - sb)/(beta_gap*mu_gap))

        # dq/dsigma weights
        c_dqds.loc[small_mu_mask & (c_dqds['beta'] == sb), 'weight'] = abs(-(bb - cb)*c_dqds.loc[small_mu_mask,'dcds']/(beta_gap*mu_gap))
        c_dqds.loc[big_mu_mask & (c_dqds['beta'] == sb), 'weight'] = abs((bb - cb)*c_dqds.loc[big_mu_mask,'dcds']/(beta_gap*mu_gap))
        c_dqds.loc[small_mu_mask & (c_dqds['beta'] == bb), 'weight'] = abs(-(cb - sb)*c_dqds.loc[small_mu_mask,'dcds']/(beta_gap*mu_gap))
        c_dqds.loc[big_mu_mask & (c_dqds['beta'] == bb), 'weight'] = abs((cb - sb)*c_dqds.loc[big_mu_mask,'dcds']/(beta_gap*mu_gap))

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


# def train_and_compute_gradients(train_x, train_y, test_x, test_y, epochs=20, batch_size=120):
#     """Train the Keras model and compute gradients with respect to test_x using GradientTape.
#     Returns gradients (numpy array) and the loss tensor value.
#     """
#     n_features = train_x.shape[1]
#     model = keras.Sequential([
#         keras.layers.Dense(64, activation='relu', input_shape=(n_features,)),
#         keras.layers.Dropout(0.5),
#         keras.layers.Dense(32, activation='relu'),
#         keras.layers.Dropout(0.3),
#         keras.layers.Dense(16, activation='relu'),
#         keras.layers.Dense(1, activation='sigmoid')
#     ])
#     optimizer = keras.optimizers.Adam(learning_rate=0.0005)
#     model.compile(loss='binary_crossentropy', optimizer=optimizer, metrics=['accuracy'])

#     # class weights
#     unique, counts = np.unique(train_y, return_counts=True)
#     counts_map = dict(zip(unique, counts))
#     total = len(train_y)
#     class_weight = {
#         0: total / max(1, (total - counts_map.get(1,0))),
#         1: total / max(1, counts_map.get(1,1))
#     }

#     callbacks = [
#         keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
#     ]

#     model.fit(train_x, train_y, epochs=epochs, batch_size=batch_size,
#               class_weight=class_weight, validation_split=0.2,
#               callbacks=callbacks, verbose=1)

#     # compute gradients
#     tx = tf.Variable(test_x, dtype=tf.float32)
#     ty = tf.constant(test_y, dtype=tf.float32)

#     with tf.GradientTape() as tape:
#         tape.watch(tx)
#         preds = model(tx)
#         eps = 1e-7
#         ol1 = tf.multiply(-tf.math.log(preds + eps), ty)
#         ol2 = tf.multiply(-tf.math.log(1 - preds + eps), 1 - ty)
#         oloss = tf.reduce_sum(ol1) + tf.reduce_sum(ol2)
#     gradients = tape.gradient(oloss, tx)
#     return gradients.numpy(), oloss.numpy(), model


# Avoid large tensor: batch gradient
def train_and_compute_gradients(train_x, train_y, test_x, test_y, epochs=20, batch_size=120, grad_batch_size=512):
    # -------------------------
    # 1. 定义模型
    # -------------------------
    model = keras.Sequential([
        layers.Input(shape=(train_x.shape[1],)),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])

    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    # -------------------------
    # 2. 训练模型
    # -------------------------
    model.fit(train_x, train_y, epochs=epochs, batch_size=batch_size, verbose=1)

    # -------------------------
    # 3. 在 test_x 上分批计算梯度
    # -------------------------
    all_grads = []
    all_losses = []

    for i in range(0, len(test_x), grad_batch_size):
        x_batch = test_x[i:i+grad_batch_size]
        y_batch = test_y[i:i+grad_batch_size]

        tx = tf.Variable(x_batch, dtype=tf.float32)
        ty = tf.constant(y_batch, dtype=tf.float32)

        with tf.GradientTape() as tape:
            tape.watch(tx)
            preds = model(tx)
            eps = 1e-7
            ol1 = -tf.math.log(preds + eps) * ty
            ol2 = -tf.math.log(1 - preds + eps) * (1 - ty)
            oloss = tf.reduce_sum(ol1) + tf.reduce_sum(ol2)
           
        gradients = tape.gradient(oloss, tx)
        # gradients = gradients / grad_batch_size # Mean through each batch size

        all_grads.append(gradients.numpy())
        all_losses.append(oloss.numpy())

    grads = np.vstack(all_grads)  
    mean_loss = np.mean(all_losses)

    return grads, mean_loss


# -----------------------------
# High-level orchestration: main loop
# -----------------------------

def run_adversarial_loop():
    params = initialize_parameters()
    fdf0, ddl, drvlist, n_drivers = load_initial_data()
    costs0 = prepare_costs0(drvlist, params['n.sim'], seed=123)

    # Log file 
    log_path = os.path.join('/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/GAN1_result/log', f"adversarial_output_{params['beta0']}_{params['mu0']}_{params['sig0']}_{params['learning.rate']}.txt")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    # Csv file
    csv_path = os.path.join('/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/GAN1_result/csv', f"adversarial_{params['beta0']}_{params['mu0']}_{params['sig0']}_{params['learning.rate']}.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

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

    rep = 1
    while not (abs(gb) <= 0.001 and abs(gm) <= 0.001 and abs(gs) <= 0.001) and (c_beta > 0.83 and c_mu > 0 and c_sig > 0 and c_beta < 0.95 and c_mu < 3):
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
        fino = None; findb = None; findm = None; finds = None
        for c_sim in range(1, params['n.sim'] + 1):
            c_costs = costs[costs['sim_id'] == c_sim][['drv_id','sim_id','eps','mui','cv1','cv2','dcdb','dcdm','dcds']]
            # merge will be done inside interpolate function
            cc, cdb, cdm, cds = interpolate_and_compute_derivatives(csm, c_costs, bv1, bv2, c_beta, params)

            ## Check ##
            # print("p* 列均值:\n", cc[[f'p{i}' for i in range(1,21) if i!=7]].mean())
            # print("p* 列均值:\n", cdb[[f'p{i}' for i in range(1,21) if i!=7]].mean())
            # print("p* 列均值:\n", cdm[[f'p{i}' for i in range(1,21) if i!=7]].mean())
            # print("p* 列均值:\n", cds[[f'p{i}' for i in range(1,21) if i!=7]].mean())
            ## Check ##

            cc['sim_id'] = c_sim; cdb['sim_id'] = c_sim; cdm['sim_id'] = c_sim; cds['sim_id'] = c_sim
            # rename dhq -> h_quit and keep columns same as R's fino etc
            rename_map = { 'dhq':'h_quit' }
            cc = cc.rename(columns=rename_map)
            cdb = cdb.rename(columns=rename_map)
            cdm = cdm.rename(columns=rename_map)
            cds = cds.rename(columns=rename_map)
            # select columns ordering as R
            cols_keep = ['sim_id','wd','h_quit'] + [f'p{i}' for i in range(1,21) if i != 7]
            if fino is None:
                fino = cc[cols_keep].copy()
                findb = cdb[cols_keep].copy()
                findm = cdm[cols_keep].copy()
                finds = cds[cols_keep].copy()
            else:
                fino = pd.concat([fino, cc[cols_keep]], ignore_index=True)
                findb = pd.concat([findb, cdb[cols_keep]], ignore_index=True)
                findm = pd.concat([findm, cdm[cols_keep]], ignore_index=True)
                finds = pd.concat([finds, cds[cols_keep]], ignore_index=True)

        
        # mark simulated
        fino['status'] = 0

        # Stack actual fdf0 on top of simulated ones
        fdf = fdf0.copy()
        # rename columns 2:19 in original R to names(fino)[4:21]
        fdf.columns.values[1:19] = fino.columns[3:21]
        # Here we assume fdf0 columns align; otherwise user must ensure structure
        # Ensure p20 exists
        if 'p20' not in fdf.columns:
            fdf['p20'] = 0
        fdf = fdf[['wd','h_quit'] + [f'p{i}' for i in range(1,21) if i!=7] + ['status']]
        simonly = fino[['wd','h_quit'] + [f'p{i}' for i in range(1,21) if i!=7] + ['status']]

        # GAN training
        # prepare train/test sets
        t2 = time.time()
        print("Step 4: Starting GAN training")
        train_data = fdf.copy()
        test_data = simonly.copy()
        train_x = train_data.drop(columns=['status','wd','h_quit']).values
        train_y = train_data['status'].values
        test_x = test_data.drop(columns=['status','wd','h_quit']).values
        test_y = test_data['status'].values

        scaler = StandardScaler()
        train_x = scaler.fit_transform(train_x)
        test_x = scaler.transform(test_x)

        # gradients, oloss, model = train_and_compute_gradients( train_x, train_y, test_x, test_y, epochs=20, batch_size=120)
        gradients, oloss = train_and_compute_gradients(train_x, train_y, test_x, test_y, epochs=20, batch_size=120, grad_batch_size=512)
        
        ## check ##
        print("gradients mean:", np.mean(gradients))
        ##

        t3 = time.time()
        with open(log_path, 'a') as logf:
            logf.write(f"Training model in {t3-t2:.2f} seconds \n")

        # gradients shape: (n_test_rows, n_features)
        # Now load dxdb, dxdm, dxds (these correspond to findb, findm, finds without sim_id,wd,h_quit)
        dxdb = findb.drop(columns=['sim_id','wd','h_quit']).astype(float).values
        dxdm = findm.drop(columns=['sim_id','wd','h_quit']).astype(float).values
        dxds = finds.drop(columns=['sim_id','wd','h_quit']).astype(float).values

        ## check ##
        print("dxdb mean:", np.mean(dxdb))
        print("dxdm mean:", np.mean(dxdm))
        print("dxds mean:", np.mean(dxds))
        print("Cut!")
        ##

        # ensure same shapes as gradients; if necessary take first N rows
        min_rows = min(gradients.shape[0], dxdb.shape[0], dxdm.shape[0], dxds.shape[0])
        g_trunc = gradients[:min_rows,:,:] if gradients.ndim==3 else gradients[:min_rows,:]
        # gradients returned is 2D (n_samples, n_features)
        grads = gradients[:min_rows,:]
        dxdb2 = dxdb[:min_rows,:]
        dxdm2 = dxdm[:min_rows,:]
        dxds2 = dxds[:min_rows,:]

        ## check ##
        print("grads mean:", np.mean(grads))
        print("dxdb2 mean:", np.mean(dxdb2))
        print("dxdm2 mean:", np.mean(dxdm2))
        print("dxds2 mean:", np.mean(dxds2))
        ##

        dlossdb = grads * dxdb2
        dlossdm = grads * dxdm2
        dlossds = grads * dxds2

        gb = float(np.nanmean(dlossdb))
        gm = float(np.nanmean(dlossdm))
        gs = float(np.nanmean(dlossds))

        print(f"grad_beta = {gb}, grad_mu = {gm}, grad_sigma = {gs}")
        print(f"new_beta = {c_beta + gb*params['learning.rate']}, new_mu = {c_mu + gm*params['learning.rate']}, new_sigma = {c_sig + gs*params['learning.rate']}")

        if np.isnan(gb) or np.isnan(gm) or np.isnan(gs) or np.nanmean(dlossdb) < 0.001 or np.nanmean(dlossdm) < 0.001  or np.nanmean(dlossds) < 0.001 : # Limit the influence of interpolate
            gb = np.random.rand()
            gm = np.random.rand()
            gs = np.random.rand()
            print(f"new_beta (random) = {c_beta + gb*params['learning.rate']}, new_mu = {c_mu + gm*params['learning.rate']}, new_sigma = {c_sig + gs*params['learning.rate']}")
        else:
            if c_beta + gb*params['learning.rate'] >= 0.95:
                gb = 0

        # write csv 
        row = pd.DataFrame([[c_beta, c_mu, c_sig, gb, gm, gs]])
        if created == 0:
            row.to_csv(csv_path, index=False, header=False)
            created = 1
        else:
            row.to_csv(csv_path, mode='a', index=False, header=False)

        c_beta = c_beta + gb*params['learning.rate']
        c_mu = c_mu + gm*params['learning.rate']
        c_sig = c_sig + gs*params['learning.rate']

        # write log
        with open(log_path, 'a') as logf:
            logf.write(f"[1] grad_beta = {gb}, grad_mu = {gm}, grad_sigma = {gs} \n")
        with open(log_path, 'a') as logf:
            logf.write(f"[2] new_beta = {c_beta}, new_mu = {c_mu}, new_sigma = {c_sig} \n")

        iter_time = time.time() - start_iter
        print(f"Iteration took {iter_time:.2f} seconds")
        with open(log_path, 'a') as logf:
            logf.write(f"Total iteration: {iter_time:.2f} seconds \n")

        # Avoid too much loop
        if rep > 20:
            break
        else:
            rep += 1
    print("Loop finished")
    

if __name__ == '__main__':
    run_adversarial_loop()