import os
import sys
import math
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from scipy.stats import truncnorm


def read_rds(path):
    """Read an RDS file using pyreadr and return the contained object."""
    import pyreadr
    result = pyreadr.read_r(path)
    return list(result.values())[0]


def run_simulation(delta=0.9, mu_cost_i=2.0, sigma_cost_i=1.0, task_id=1):
    # -------------------------------
    # Basic parameters
    # -------------------------------
    NL = 20
    a, b = (0 - mu_cost_i) / sigma_cost_i, (5 - mu_cost_i) / sigma_cost_i
    cost_i = truncnorm.rvs(a, b, loc=mu_cost_i, scale=sigma_cost_i)

    # -------------------------------
    # Loading data
    # -------------------------------
    offers = read_rds("/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/via/offers_201707.Rds")
    decisions = read_rds("/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/via/decisions_201707.Rds")
    ddl = read_rds("/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/via/dd_201707.Rds")

    c_ddl = ddl.iloc[task_id - 1, 0]
    offers = offers[offers["dd"] == c_ddl]
    decisions = decisions[decisions["dd"] == c_ddl]

    id_i = decisions["drv_id"].iloc[0]
    date_t = decisions["date"].iloc[0]
    c_we = "weekday" if decisions["wd"].iloc[0] < 6 else "weekend"

    # Supporting data
    R = read_rds("/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/via/rnb_201707_webl.Rds")
    Pi = read_rds("/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/via/pinb_201707_web.Rds")
    Pi["sump"] = Pi.groupby(["we", "timeblock", "nb.pu"])["p"].transform("sum")
    Pi.loc[Pi["sump"] > 0, "p"] = Pi["p"] / Pi["sump"]
    Pi.loc[Pi["sump"] == 0, "p"] = 1 / 20
    tau = read_rds("/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/via/taunb_201707_web.Rds")
    vuber = read_rds("/Users/denghaonan/Desktop/BobaLab/Multihome/William_attempt/uber/vwnb_wef.Rds")

    # -------------------------------
    # Interporlation
    # -------------------------------
    # delta
    Dlist = np.sort(vuber["delta"].unique())
    if delta in Dlist:
        d1, d2 = delta, delta
        wd1, wd2 = 1, 0
    else:
        nn = NearestNeighbors(n_neighbors=2).fit(Dlist.reshape(-1, 1))
        dist, idx = nn.kneighbors([[delta]])
        d1, d2 = Dlist[idx[0][0]], Dlist[idx[0][1]]
        wd1, wd2 = 1 / (dist[0][0] + 1e-6), 1 / (dist[0][1] + 1e-6)
        s = wd1 + wd2
        wd1, wd2 = wd1 / s, wd2 / s

    # cost
    Clist = np.sort(vuber["Ci"].unique())
    if cost_i in Clist:
        c1, c2 = cost_i, cost_i
        wc1, wc2 = 1, 0
    else:
        nn = NearestNeighbors(n_neighbors=2).fit(Clist.reshape(-1, 1))
        dist, idx = nn.kneighbors([[cost_i]])
        c1, c2 = Clist[idx[0][0]], Clist[idx[0][1]]
        wc1, wc2 = 1 / (dist[0][0] + 1e-6), 1 / (dist[0][1] + 1e-6)
        s = wc1 + wc2
        wc1, wc2 = wc1 / s, wc2 / s

    vuber = vuber[
        (vuber["Ci"].isin([c1, c2])) &
        (vuber["delta"].isin([d1, d2])) &
        (vuber["we"] == c_we)
    ]

    def interpolate_vuber(nbid, tb):
        VU = 0
        VU += wc1 * vuber.loc[(vuber["nbid"] == nbid) &
                              (vuber["timeblock"] == tb) &
                              (vuber["delta"] == d1) &
                              (vuber["Ci"] == c1), "vwork"].mean()
        if wc2 > 0:
            VU += wc2 * vuber.loc[(vuber["nbid"] == nbid) &
                                  (vuber["timeblock"] == tb) &
                                  (vuber["delta"] == d1) &
                                  (vuber["Ci"] == c2), "vwork"].mean()
        if wd2 > 0:
            VU = wd1 * VU + wd2 * (
                wc1 * vuber.loc[(vuber["nbid"] == nbid) &
                                (vuber["timeblock"] == tb) &
                                (vuber["delta"] == d2) &
                                (vuber["Ci"] == c1), "vwork"].mean()
                + wc2 * vuber.loc[(vuber["nbid"] == nbid) &
                                  (vuber["timeblock"] == tb) &
                                  (vuber["delta"] == d2) &
                                  (vuber["Ci"] == c2), "vwork"].mean()
            )
        return VU

    # -------------------------------
    # Compute Vwork
    # -------------------------------
    hjoin_i = decisions["h_join"].iloc[0]
    ljoin_i = decisions["nb_join"].iloc[0]

    N = 2 + (24 - hjoin_i) * 3
    Vwork = np.full((NL, N), -1.0)
    Vquit = np.zeros((NL, N))

    for h_t in range(3, N):
        hour_t = 24 - math.ceil((h_t - 3) / 3)
        tb_t = 1 if hour_t < 9 else (2 if hour_t < 12 else (3 if hour_t < 14 else
                (4 if hour_t < 17 else (5 if hour_t < 20 else (6 if hour_t < 21 else 7)))))
        offer_t = offers.loc[offers["h"] == hour_t, "offer"].mean()

        for cur_l in range(1, NL + 1):
            EVR = 0
            tau_l = tau[(tau["nb.pu"] == cur_l) & (tau["timeblock"] == tb_t) & (tau["we"] == c_we)]
            Pi_l = Pi[(Pi["timeblock"] == tb_t) & (Pi["nb.pu"] == cur_l) & (Pi["we"] == c_we)]

            for cur_k in range(1, NL + 1):
                tau_lk = tau_l.loc[tau_l["nb.do"] == cur_k, "tau"].mean()
                if pd.isna(tau_lk):
                    continue
                hour_tau = 24 - math.ceil((h_t - tau_lk - 3) / 3)
                tb_tau = 1 if hour_tau < 9 else (2 if hour_tau < 12 else (3 if hour_tau < 14 else
                        (4 if hour_tau < 17 else (5 if hour_tau < 20 else (6 if hour_tau < 21 else 7)))))
                VU = interpolate_vuber(cur_k, tb_tau)

                prob = Pi_l.loc[Pi_l["nb.do"] == cur_k, "p"].mean()
                if pd.isna(prob):
                    prob = 0
                EVR += prob * (delta ** tau_lk) * (
                    (tau_lk - 1) * (offer_t / 3 - cost_i)
                    + math.log(
                        np.exp(Vwork[cur_k - 1, int(h_t - tau_lk)]) +
                        np.exp(Vquit[cur_k - 1, int(h_t - tau_lk)]) +
                        np.exp(VU)
                    )
                )

            R_t = R.loc[(R["timeblock"] == tb_t) & (R["nbid"] == cur_l) & (R["we"] == c_we), "r"].mean()
            hour_tau = 24 - math.ceil((h_t - 1 - 3) / 3)
            tb_tau = 1 if hour_tau < 9 else (2 if hour_tau < 12 else (3 if hour_tau < 14 else
                    (4 if hour_tau < 17 else (5 if hour_tau < 20 else (6 if hour_tau < 21 else 7)))))
            VU = interpolate_vuber(cur_l, tb_tau)

            Vwork[cur_l - 1, h_t] = -cost_i + offer_t / 3 + R_t * EVR + (1 - R_t) * delta * math.log(
                np.exp(Vwork[cur_l - 1, h_t - 1]) +
                np.exp(Vquit[cur_l - 1, h_t - 1]) +
                np.exp(VU)
            )

    # -------------------------------
    # Simulating Path
    # -------------------------------
    simulated_path = []
    cur_l = ljoin_i
    for h_idx in range(3, Vwork.shape[1]):
        v_work = Vwork[cur_l - 1, h_idx]
        v_quit = Vquit[cur_l - 1, h_idx]
        hour_t = 24 - math.ceil((h_idx - 3 + 1) / 3)
        tb_t = 1 if hour_t < 9 else (2 if hour_t < 12 else (3 if hour_t < 14 else
                (4 if hour_t < 17 else (5 if hour_t < 20 else (6 if hour_t < 21 else 7)))))
        vu_val = interpolate_vuber(cur_l, tb_t)

        decisions_dict = {"stay_via": v_work, "quit": v_quit, "uber": vu_val}
        best_action = max(decisions_dict, key=decisions_dict.get)
        simulated_path.append({
            "time_index": h_idx,
            "hour": hour_t,
            "location": cur_l,
            "decision": best_action
        })

        if best_action == "quit":
            break

    simulated_df = pd.DataFrame(simulated_path)

    # -------------------------------
    # Compare with real path and calculate accuracy
    # -------------------------------
    real_decision = decisions[["h_join", "nb_join", "h_quit", "nb_quit"]].iloc[0]

    real_path = []
    for h_idx in simulated_df["time_index"]:
        hour_t = simulated_df.loc[simulated_df["time_index"] == h_idx, "hour"].iloc[0]
        quit_idx = (real_decision["h_quit"] - hjoin_i) * 3 if not pd.isna(real_decision["h_quit"]) else Vwork.shape[1]
        act = "stay_via" if h_idx < quit_idx else "quit"
        real_path.append({
            "time_index": h_idx,
            "hour": hour_t,
            "location": real_decision["nb_join"],
            "decision": act
        })
    real_df = pd.DataFrame(real_path)

    compare_df = pd.merge(simulated_df, real_df, on=["time_index", "hour"], how="outer", suffixes=("_sim", "_real"))
    compare_df["match"] = compare_df["decision_sim"] == compare_df["decision_real"]

    return compare_df["match"].mean()


if __name__ == "__main__":
    accuracy_list = []
    for i in range(1, 5001, 100):
        accuracy = run_simulation(delta=1.0008103097573287, mu_cost_i=0.5716010195323931, sigma_cost_i=1.0681209256143749, task_id=i)
        accuracy_list.append(accuracy)
    mean_accuracy = np.mean(accuracy_list)
    print(f"{mean_accuracy:.4f}")
