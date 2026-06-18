import numpy as np
import pandas as pd
from scipy.stats import truncnorm
from scipy.special import logsumexp
import seaborn as sns
from sklearn.neighbors import NearestNeighbors
import pyreadr
import time
import os
from tqdm import tqdm
from scipy.spatial.distance import cdist

# ============================================================
# === 1. Unique grids (from vuber)
# ============================================================
UNIQUE_CI = np.array([
    0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
    0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95,
    1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40, 1.45,
    1.50, 1.55, 1.60, 1.65, 1.70, 1.75, 1.80, 1.85, 1.90, 1.95,
    2.00, 2.05, 2.10, 2.15, 2.20, 2.25, 2.30, 2.35, 2.40, 2.45,
    2.50, 2.55, 2.60, 2.65, 2.70, 2.75, 2.80, 2.85, 2.90, 2.95,
    3.00, 3.05, 3.10, 3.15, 3.20, 3.25, 3.30, 3.35, 3.40, 3.45,
    3.50, 3.55, 3.60, 3.65, 3.70, 3.75, 3.80, 3.85, 3.90, 3.95,
    4.00, 4.05, 4.10, 4.15, 4.20, 4.25, 4.30, 4.35, 4.40, 4.45,
    4.50, 4.55, 4.60, 4.65, 4.70, 4.75, 4.80, 4.85, 4.90, 4.95,
    5.00, 5.05, 5.10, 5.15, 5.20, 5.25, 5.30, 5.35, 5.40, 5.45,
    5.50, 5.55, 5.60, 5.65, 5.70, 5.75, 5.80, 5.85, 5.90, 5.95,
    6.00, 6.05, 6.10, 6.15, 6.20, 6.25, 6.30, 6.35, 6.40, 6.45,
    6.50, 6.55, 6.60, 6.65, 6.70, 6.75, 6.80, 6.85, 6.90, 6.95,
    7.00, 7.05, 7.10, 7.15, 7.20, 7.25, 7.30, 7.35, 7.40, 7.45,
    7.50
])
UNIQUE_DELTA = np.array([0.800, 0.825, 0.850, 0.875, 0.900, 0.925, 0.950, 0.975, 0.980])

# ============================================================
# === 2. Utility Functions
# ============================================================
def read_rds(path):
    return pyreadr.read_r(path)[None]

def get_timeblock(hour):
    if hour < 9: return 1
    elif hour < 12: return 2
    elif hour < 14: return 3
    elif hour < 17: return 4
    elif hour < 20: return 5
    elif hour < 21: return 6
    else: return 7

def interpolate_vuber(vuber, c_we, delta, cost_i):
    """Interpolate Uber value function over delta and cost using inverse distance weights."""
    Dlist = UNIQUE_DELTA
    Clist = UNIQUE_CI

    knn_d = NearestNeighbors(n_neighbors=2).fit(Dlist.reshape(-1, 1))
    dist_d, idx_d = knn_d.kneighbors([[delta]])
    d1, d2 = Dlist[idx_d[0]]
    wd1, wd2 = 1 / (dist_d[0] + 1e-6)
    wd1 /= (wd1 + wd2)
    wd2 = 1 - wd1

    knn_c = NearestNeighbors(n_neighbors=2).fit(Clist.reshape(-1, 1))
    dist_c, idx_c = knn_c.kneighbors([[cost_i]])
    c1, c2 = Clist[idx_c[0]]
    wc1, wc2 = 1 / (dist_c[0] + 1e-6)
    wc1 /= (wc1 + wc2)
    wc2 = 1 - wc1

    sub = vuber[
        (vuber["Ci"].isin([c1, c2])) &
        (vuber["delta"].isin([d1, d2])) &
        (vuber["we"] == c_we)
    ]
    return sub, (c1, c2, d1, d2, wc1, wc2, wd1, wd2)

# calculates the next time slot given the current hour, minute, and duration of the task (tau)
def next_time(c_h, c_m, c_tau):
    if c_tau == 1:
        if c_m == 40:
            n_h = c_h + 1
            n_m = 0
        else:
            n_m = c_m + 20
            n_h = c_h
    elif c_tau == 2:
        if c_m > 0:
            n_h = c_h + 1
            n_m = 0 if c_m == 20 else 20
        else:
            n_m = c_m + 40
            n_h = c_h
    else:  # tau == 3
        n_m = c_m
        n_h = c_h + 1

    return n_h, n_m


# ============================================================
# === 3. Compute Vowrk Matrix
# ============================================================
def compute_via_value(i, ddl, offers, decisions, vuber, NL, tau, Pi, R, cost_i, delta):
    c_ddl = ddl.iloc[i, 0]
    off_i = offers[offers["dd"] == c_ddl]
    dec_i = decisions[decisions["dd"] == c_ddl]

    if len(dec_i) == 0:
        return None

    id_i = dec_i["drv_id"].iloc[0]
    date_t = dec_i["date"].iloc[0]
    c_we = "weekday" if dec_i["wd"].iloc[0] < 6 else "weekend"

    vsub, interp_params = interpolate_vuber(vuber, c_we, delta, cost_i)
    c1, c2, d1, d2, wc1, wc2, wd1, wd2 = interp_params

    hjoin_i = dec_i["h_join"].iloc[0]
    n_hours = 24 - hjoin_i
    N = int(n_hours * 3)
    Vwork = np.zeros((NL, N))   # V^A
    Vquit = np.zeros((NL, N))   # V^q = 0

    def index_to_hour(h_idx):
        """Map column index (0..N-1) → hour (hjoin_i .. 23)"""
        return hjoin_i + h_idx // 3

    # iterate backward: from N-2 down to start_idx (inclusive)
    for h_t in reversed(range(N)):
        hour_t = index_to_hour(h_t)
        tb_t = get_timeblock(hour_t)
        offer_t = off_i.loc[off_i["h"] == hour_t, "offer"].mean()
        offer_t = 0.0 if (np.isnan(offer_t) or not np.isfinite(offer_t)) else offer_t

        # iterate over current location l
        for cur_l in range(1, NL + 1):
            EVR = 0.0
            tau_l = tau[(tau["nb.pu"] == cur_l) & (tau["timeblock"] == tb_t) & (tau["we"] == c_we)]
            Pi_l = Pi[(Pi["timeblock"] == tb_t) & (Pi["nb.pu"] == cur_l) & (Pi["we"] == c_we)]

            # Now loop over destination k
            for cur_k in range(1, NL + 1):
                tau_row = tau_l.loc[tau_l["nb.do"] == cur_k, "tau"]
                if len(tau_row) == 0:
                    continue
                tau_lk = tau_row.iloc[0]

                future_idx = int(h_t + tau_lk)
                if future_idx >= N:
                    log_future = 0.0
                else:
                    hour_tau = index_to_hour(future_idx)
                    tb_tau = get_timeblock(hour_tau)

                    # weighted sum over 4 surrounding grid points (d1/d2 x c1/c2) to calculate vuber
                    VU = 0.0
                    for (d, c, wd, wc) in [(d1, c1, wd1, wc1), (d1, c2, wd1, wc2), (d2, c1, wd2, wc1), (d2, c2, wd2, wc2)]:
                        val = vsub[
                            (vsub["nbid"] == cur_k) &
                            (vsub["timeblock"] == tb_tau) &
                            (vsub["delta"] == d) &
                            (vsub["Ci"] == c)
                        ]["vwork"]
                        if len(val):
                            VU += wd * wc * val.iloc[0]

                    v_w_future = Vwork[cur_k - 1, future_idx] if future_idx < N else 0.0
                    log_future = logsumexp([v_w_future, VU, 0.0])

                immediate_trip_pay = (tau_lk - 1) * (offer_t / 3 - cost_i)

                # get pi_{l,k} for this (timeblock, we)
                pi_row = Pi_l.loc[Pi_l["nb.do"] == cur_k, "p"]
                if len(pi_row) == 0:
                    pi_val = 0.0
                else:
                    pi_val = float(pi_row.iloc[0])

                EVR += pi_val * (delta ** tau_lk) * (immediate_trip_pay + log_future)

            # get R_t for current location/timeblock
            R_t = R.loc[
                (R["timeblock"] == tb_t) &
                (R["nbid"] == cur_l) &
                (R["we"] == c_we),
                "r"
            ].iloc[0]

            # Now compute the V^B (VU) used inside the no-match continuation term:
            # this is the value of switching to B in the same location cur_l at next time (t+1)
            next_idx = h_t + 1
            if next_idx >= N:
                VU_next = 0.0
            else:
                hour_next = index_to_hour(next_idx)
                tb_next = get_timeblock(hour_next)
                VU_next = 0.0
                for (d, c, wd, wc) in [
                    (d1, c1, wd1, wc1),
                    (d1, c2, wd1, wc2),
                    (d2, c1, wd2, wc1),
                    (d2, c2, wd2, wc2),
                ]:
                    sel = vsub[
                        (vsub["nbid"] == cur_l) &
                        (vsub["timeblock"] == tb_next) &
                        (vsub["delta"] == d) &
                        (vsub["Ci"] == c)
                    ]["vwork"]
                    if len(sel):
                        VU_next += wd * wc * sel.iloc[0]

            # Values for logsumexp at t+1 for stay/work/switch/quit:
            v_w_next = Vwork[cur_l - 1, next_idx] if next_idx < N else 0.0
            v_q_next = 0.0  # Vquit is zero
            # logsumexp over (work, switch, quit) at t+1
            cont_no_match = logsumexp([v_w_next, VU_next, v_q_next])

            Vwork[cur_l - 1, h_t] = (offer_t / 3 - cost_i) + \
                R_t * EVR + \
                (1 - R_t) * delta * cont_no_match
            
    return Vwork


# ============================================================
# === 4. Compute Simulated Decision
# ============================================================
def simulate_driver_day(i, ddl, decisions, vuber, tau, Pi, R, cost_i, delta, Vwork):
    """Simulate one driver's day; record only when/where they leave VIA."""

    # === Step 1. Setup ===
    c_ddl = ddl.iloc[i, 0]
    decisions['date'] = pd.to_datetime(decisions['date']).dt.date
    dec_i = decisions[decisions["dd"] == c_ddl]
    if len(dec_i) == 0:
        return None

    id_i = dec_i["drv_id"].iloc[0]
    date_t = dec_i["date"].iloc[0]
    c_we = "weekday" if dec_i["wd"].iloc[0] < 6 else "weekend"
    hjoin_i = dec_i["h_join"].iloc[0]
    nbjoin_i = dec_i["nb_join"].iloc[0]

    # interpolate Uber value
    vsub, interp_params = interpolate_vuber(vuber, c_we, delta, cost_i)
    c1, c2, d1, d2, wc1, wc2, wd1, wd2 = interp_params

    hour_t = int(hjoin_i)
    min_t = 0
    cur_l = int(nbjoin_i)
    c_quit = False
    sim_outcome = None

    # === Step 2. Simulation Loop ===
    while (hour_t < 24) and (not c_quit):
        tb_t = get_timeblock(hour_t)
        R_t = R.loc[(R["timeblock"] == tb_t) &
                    (R["nbid"] == cur_l) &
                    (R["we"] == c_we), "r"].iloc[0]
        got_ride = np.random.rand() <= R_t

        # === Step 3. Update state ===
        if got_ride:
            Pi_l = Pi[(Pi["timeblock"] == tb_t) &
                      (Pi["nb.pu"] == cur_l) &
                      (Pi["we"] == c_we)]
            if len(Pi_l) == 0:
                break

            next_l = np.random.choice(Pi_l["nb.do"], p=Pi_l["p"])
            tau_l = tau.loc[
                (tau["nb.pu"] == cur_l) &
                (tau["timeblock"] == tb_t) &
                (tau["we"] == c_we) &
                (tau["nb.do"] == next_l),
                "tau"
            ].iloc[0]
            hour_t, min_t = next_time(hour_t, min_t, tau_l)
            cur_l = int(next_l)
        else:
            hour_t, min_t = next_time(hour_t, min_t, 1)

        # === Step 4. Decision (only if still daytime) ===
        if hour_t >= 24:
            choice = "quit"
            c_quit = True

        else:
            tb_t = get_timeblock(hour_t)

            # VIA value
            step_per_hour = 3  # 3 time slots per hour (20 min)
            # time since join, in 20-min increments
            steps_since_join = int((hour_t - hjoin_i) * step_per_hour)
            h_idx = np.clip(steps_since_join, 0, Vwork.shape[1] - 1)
            V_via = Vwork[cur_l - 1, h_idx]

            # Uber value
            V_uber = 0.0
            for (d, c, wd, wc) in [(d1, c1, wd1, wc1), (d1, c2, wd1, wc2),
                                   (d2, c1, wd2, wc1), (d2, c2, wd2, wc2)]:
                val = vsub[
                    (vsub["nbid"] == cur_l) &
                    (vsub["timeblock"] == tb_t) &
                    (vsub["delta"] == d) &
                    (vsub["Ci"] == c)
                ]["vwork"]
                if len(val):
                    V_uber += wd * wc * val.iloc[0]

            V_quit = 0.0
            vals = np.array([V_via, V_uber, V_quit])
            probs = np.exp(vals - logsumexp(vals))
            choice = np.random.choice(["via", "uber", "quit"], p=probs)
            # print(f"Hour: {hour_t}; Location: {cur_l}; Vvia: {V_via}; Vuber: {V_uber}")

            if choice in ["quit", "uber"]:
                c_quit = True

        if c_quit:
            sim_outcome = {
                "drv_id": id_i,
                "date": date_t,
                "dhq": hour_t,
                "dlq": cur_l,
                "decision": choice
            }
            break
     
    return sim_outcome

# ============================================================
# === 5. Recover drivers' Cost
# ============================================================
def recover_driver_costs(i,
                         decisions,
                         sim_outcome1, sim_outcome2, sim_outcome3,
                         cost_i1, cost_i2, cost_i3):

    # ---------------------------------------------------------------
    # 1. Extract the driver's true decision data
    # ---------------------------------------------------------------
    c_ddl = ddl.iloc[i, 0]
    decisions['date'] = pd.to_datetime(decisions['date']).dt.date
    df_driver = decisions[decisions["dd"] == c_ddl]
    
    if df_driver.empty:
        return {
            "task_id": i,
            "cost_hat": np.nan,
            "note": "no decision data"
        }

    driver_id = df_driver["drv_id"].iloc[0]
    true_hq = df_driver["h_quit"].iloc[0]
    true_lq = df_driver["nb_quit"].iloc[0]

    # ---------------------------------------------------------------
    # 2. Collect simulation results
    # ---------------------------------------------------------------
    sim_list = [sim_outcome1, sim_outcome2, sim_outcome3]
    cost_list = [cost_i1, cost_i2, cost_i3]
    

    sim_hours, sim_locs, sim_costs = [], [], []

    for sim_df, c_val in zip(sim_list, cost_list):
        sim_hours.append(sim_df["dhq"])
        sim_locs.append(sim_df["dlq"])
        sim_costs.append(c_val)

    print(sim_hours, sim_locs, sim_costs)
    if len(sim_costs) < 2:
        return {
            "drv_id": driver_id,
            "cost_hat": np.nan,
            "note": "insufficient simulation results"
        }

    sim_hours = np.array(sim_hours)
    sim_locs = np.array(sim_locs)
    sim_costs = np.array(sim_costs)

    # ---------------------------------------------------------------
    # 3. Compute normalized distance between sim and real quits
    # ---------------------------------------------------------------
    hq_diff = np.abs(sim_hours - true_hq)
    lq_diff = np.abs(sim_locs - true_lq)

    # Normalize to avoid scaling issues
    hq_norm = hq_diff / (np.std(sim_hours) + 1e-6)
    lq_norm = lq_diff / (np.std(sim_locs) + 1e-6)
    dist = np.sqrt(hq_norm**2 + lq_norm**2)

    # ---------------------------------------------------------------
    # 4. Convert distances to weights
    # ---------------------------------------------------------------
    weights = np.exp(-dist / (np.mean(dist) + 1e-6))
    weights /= weights.sum()

    # ---------------------------------------------------------------
    # 5. Weighted average cost estimate
    # ---------------------------------------------------------------
    cost_hat = np.sum(weights * sim_costs)
    print(f"cost_hat: {cost_hat}")

    # ---------------------------------------------------------------
    # 6. Return result
    # ---------------------------------------------------------------
    return {
        "drv_id": driver_id,
        "cost_hat": cost_hat,
        "w1": weights[0] if len(weights) > 0 else np.nan,
        "w2": weights[1] if len(weights) > 1 else np.nan,
        "w3": weights[2] if len(weights) > 2 else np.nan,
        "c1": cost_i1,
        "c2": cost_i2,
        "c3": cost_i3,
        "hq_true": true_hq,
        "lq_true": true_lq,
        "hq_sim": list(sim_hours),
        "lq_sim": list(sim_locs)
    }

# ============================================================
# === 6. Loop Run
# ============================================================
if __name__ == "__main__":
    # Hyperparameters
    NL = 20  # number of locations
    delta = 0.927
    mu_cost_i = 0.499
    sigma_cost_i = 0.969
    
    # Load all data
    offers = read_rds("/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/via/offers_201707.Rds")
    decisions = read_rds("/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/via/decisions_201707.Rds")
    ddl = read_rds("/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/via/dd_201707.Rds")
    R = read_rds("/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/via/rnb_201707_webl.Rds")
    Pi = read_rds("/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/via/pinb_201707_web.Rds")
    tau = read_rds("/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/via/taunb_201707_web.Rds")
    vuber = read_rds("/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/uber/vwnb_wef.Rds")

    # Normalize Pi
    Pi["sump"] = Pi.groupby(["we", "timeblock", "nb.pu"])["p"].transform("sum")
    Pi.loc[Pi["sump"] > 0, "p"] /= Pi["sump"]
    Pi.loc[Pi["sump"] == 0, "p"] = 1 / NL

    all_cost_estimates = []
    output_path = "driver_cost_estimates.csv"
    save_every = 10

    # Iteration through tasks
    for task_id in tqdm(range(1, 10932, 100), desc="Estimating driver costs"):
        print(f"\n=== Processing driver/task_id: {task_id} ===")

        cost_i1 = truncnorm.rvs((0 - mu_cost_i) / sigma_cost_i, (5 - mu_cost_i) / sigma_cost_i,
                        loc=mu_cost_i, scale=sigma_cost_i)
        cost_i2 = truncnorm.rvs((0 - mu_cost_i) / sigma_cost_i, (5 - mu_cost_i) / sigma_cost_i,
                            loc=mu_cost_i, scale=sigma_cost_i)
        cost_i3 = truncnorm.rvs((0 - mu_cost_i) / sigma_cost_i, (5 - mu_cost_i) / sigma_cost_i,
                            loc=mu_cost_i, scale=sigma_cost_i)

        try:
            # ----------------------------------------------------------
            # 1. Compute value functions for each cost level
            # ----------------------------------------------------------
            Vwork1 = compute_via_value(task_id, ddl, offers, decisions, vuber, NL, tau, Pi, R, cost_i1, delta)
            Vwork2 = compute_via_value(task_id, ddl, offers, decisions, vuber, NL, tau, Pi, R, cost_i2, delta)
            Vwork3 = compute_via_value(task_id, ddl, offers, decisions, vuber, NL, tau, Pi, R, cost_i3, delta)

            # ----------------------------------------------------------
            # 2. Simulate quitting behavior for each cost level
            # ----------------------------------------------------------
            sim_outcome1 = simulate_driver_day(task_id, ddl, decisions, vuber, tau, Pi, R, cost_i1, delta, Vwork1)
            sim_outcome2 = simulate_driver_day(task_id, ddl, decisions, vuber, tau, Pi, R, cost_i2, delta, Vwork2)
            sim_outcome3 = simulate_driver_day(task_id, ddl, decisions, vuber, tau, Pi, R, cost_i3, delta, Vwork3)

            # ----------------------------------------------------------
            # 3. Recover driver cost (single driver version)
            # ----------------------------------------------------------
            cost_est = recover_driver_costs(
                i=task_id,
                decisions=decisions,
                sim_outcome1=sim_outcome1,
                sim_outcome2=sim_outcome2,
                sim_outcome3=sim_outcome3,
                cost_i1=cost_i1,
                cost_i2=cost_i2,
                cost_i3=cost_i3
            )

            # ----------------------------------------------------------
            # 4. Store results
            # ----------------------------------------------------------
            all_cost_estimates.append(cost_est)

            # ----------------------------------------------------------
            # 5. Periodic autosave
            # ----------------------------------------------------------
            if len(all_cost_estimates) % save_every == 0:
                df_all = pd.DataFrame(all_cost_estimates)
                df_all.to_csv(output_path, index=False)
                print(f"Intermediate save: {len(df_all)} drivers processed.")

        except Exception as e:
            print(f"Error processing driver {task_id}: {e}")
            continue

    # ==========================================================
    # FINAL SAVE
    # ==========================================================
    df_final = pd.DataFrame(all_cost_estimates)
    df_final.to_csv(output_path, index=False)
    print(f"\n All done! Saved {len(df_final)} driver cost estimates to {output_path}")