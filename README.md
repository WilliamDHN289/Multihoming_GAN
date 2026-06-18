# Multihome Simulation

Adversarial (GAN-based) estimation of gig-economy driver **multihoming** behavior.

The goal is to recover the structural parameters that govern how drivers split their
labor across competing platforms — a discount/persistence factor `delta` and the cost
distribution parameters `mu_cost` and `sigma_cost` — by training a discriminator/critic
to tell *real* platform data apart from *simulated* outcomes, and adjusting the structural
parameters until the simulation matches reality. The project also contains backtracking
validation, bootstrap inference, and driver-cost recovery analyses.

> Source comments and scripts use a `delta` / `mu_cost` / `sigma_cost` parameterization
> over simulated outcome files (`simo_*.Rds`) drawn from real platform offer/decision data.

---

## Setup

The environment is defined in [multihome.yml](multihome.yml) (conda, Python 3.10,
TensorFlow on Apple Silicon via `tensorflow-macos` / `tensorflow-metal`):

```bash
conda env create -f multihome.yml
conda activate multihome
```

Key dependencies: `numpy`, `pandas`, `scikit-learn`, `scipy`, `pyreadr`
(reads R `.Rds` files), `tensorflow-macos`, `tensorflow-metal`, `matplotlib`.

---

## Repository layout

### Core scripts

| File | Purpose |
|------|---------|
| [GAN_attempt_5.py](GAN_attempt_5.py) | **Current** adversarial training loop (`run_adversarial_loop`). Latest iteration. |
| [GAN_attempt_4.py](GAN_attempt_4.py) | Earlier GAN iteration (re-initializes the model each round). |
| [GAN_attempt_3.py](GAN_attempt_3.py) | Earlier GAN iteration. |
| [GAN_attempt_2.py](GAN_attempt_2.py) / [GAN_attempt_2_cpuSupport.py](GAN_attempt_2_cpuSupport.py) | Earlier GAN iteration + a CPU-only variant. |
| [GAN_attempt_1.py](GAN_attempt_1.py) | First GAN iteration. |
| [GAN_bootstrap.py](GAN_bootstrap.py) | Bootstrap version of the adversarial loop for parameter confidence intervals. |
| [BacktrackViaValues.py](BacktrackViaValues.py) | Backtracking validation: re-simulates driver quit decisions from recovered `delta`/`mu_cost`/`sigma_cost` and reports accuracy. |

The GAN scripts are run, not imported:

```bash
python GAN_attempt_5.py        # current adversarial loop
python GAN_bootstrap.py        # bootstrap variant
python BacktrackViaValues.py   # backtracking accuracy check
```

`run_attempt.sh` / `run_backtrack.sh` are convenience launchers (background `nohup`
runs); paths in them are from the original Linux training host and need editing for local use.

### Notebooks

| Notebook | Purpose |
|----------|---------|
| [data_test.ipynb](data_test.ipynb) | Data inspection / sanity checks over the `.Rds` inputs. |
| [gradient_test.ipynb](gradient_test.ipynb) | Gradient / interpolation experiments for the critic. |
| [BktkFraction_stepByStep.ipynb](BktkFraction_stepByStep.ipynb) | Step-by-step walkthrough of the backtracking-fraction analysis. |

### Input data

| Path | Contents |
|------|----------|
| [gan/](gan/) | ~2,900 simulated-outcome files (`simo_<delta>_<mu>_<c>_<rep>.Rds`, ≈109 MB) consumed by the GAN loop. |
| [via/](via/) | Real platform data for 2017-07: decisions, offers, distributions (`dd`, `decisions`, `offers`, `pinb`, `rnb`, `taunb`). |
| [uber/](uber/) | `vwnb_wef.Rds` reference data. |
| `ddwd_201707.Rds`, `fdf0.Rds` | Top-level real-data inputs. |

### Results

| Path | Contents |
|------|----------|
| [GAN1_result/](GAN1_result/) | Output from the first attempt (csv + log). |
| [GAN2_BCE_inside/](GAN2_BCE_inside/) … [GAN5_BCE_outside/](GAN5_BCE_outside/) | Run outputs for each loss/variant combination (BCE vs. WGAN, "inside" vs. "outside"), each with `checkpoints_*`, `model_*`, `csv`, `log`, `loss`. |
| [GAN_bootstrap_result/](GAN_bootstrap_result/) | Bootstrap run outputs. |
| [multihoming_convergence_results/](multihoming_convergence_results/) | Convergence plots of `delta`/`mu`/`sigma` for each variant (`BCE_inside`, `BCE_outside`, `WGAN_inside`, `WGAN_outside`). |

### Validation / supporting analyses

| Path | Contents |
|------|----------|
| [BacktrackFraction_recover/](BacktrackFraction_recover/) | Backtracking-fraction recovery (`BackSimulation.py`, comparison notebooks, quit-decision plots). |
| [Original_BTF_check/](Original_BTF_check/) | Backtracking check against original simulated outcomes. |
| [recover_cost/](recover_cost/) | Driver-cost recovery (`get_individual_cost.py`, R script, `driver_cost_estimates.csv`, `plot.ipynb`). |
| [Bootstrap_Analysis/](Bootstrap_Analysis/) | Bootstrap post-processing (`bootstrap.py`). |

---

## Naming conventions

- Result/CSV file names encode the run parameters, e.g.
  `adversarial_<delta>_<mu>_<sigma>_<epochs>.csv` and
  `simo_<delta>_<mu>_<c>_<rep>.Rds`.
- Result-folder suffixes: **BCE** vs. **WGAN** = discriminator loss; **inside** vs.
  **outside** = where the parameter update step is applied relative to the training loop.

---

## Notes

- This is a research codebase: `GAN_attempt_1`–`4` are kept as iteration history;
  `GAN_attempt_5.py` is the current entry point.
- Several scripts contain **hard-coded absolute paths** (e.g.
  `/Users/denghaonan/.../gan` in `GAN_attempt_5.py`, and Linux host paths in the
  `run_*.sh` launchers). Update these to your local paths before running.
- The repository is not under version control — keep your own backups before re-running
  jobs that overwrite result folders.
