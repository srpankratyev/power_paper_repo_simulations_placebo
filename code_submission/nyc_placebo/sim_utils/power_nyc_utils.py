POWER_NYC_UTILS_VERSION = "1.0"

import os
import time
import pickle
import numpy as np
import pandas as pd
from dataclasses import dataclass
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant


RESULTS_DIR = './output/sim_results/'


@dataclass
class EstimateResult:
    method: str
    ate_hat: float
    se: float
    ci_lo: float
    ci_hi: float
    pval: float
    rejected: bool


def theoretical_var(J, H, n_bar, cv, S_cl, S_time, S_int, S_res, total_std):
    """Closed-form Var(tau_hat) from the power paper."""
    macro = S_cl + S_time + S_int
    cluster_component = macro * (1.0 / n_bar + 1.0 + cv ** 2)
    residual_component = S_res / n_bar
    return 4.0 * total_std ** 2 / (J * H) * (cluster_component + residual_component)


def variance_decomposition(df, metric, cluster_col='PULocationID', time_col='time_slot'):
    """Variance shares at the (cluster, time) partition."""
    grand_mean = df[metric].mean()
    total_ss = ((df[metric] - grand_mean) ** 2).sum()
    if total_ss <= 0:
        raise ValueError('Total sum of squares is zero; cannot decompose variance.')

    agg_cl = df.groupby(cluster_col, observed=True)[metric].agg(['mean', 'count'])
    ss_cl = (agg_cl['count'] * (agg_cl['mean'] - grand_mean) ** 2).sum()

    agg_time = df.groupby(time_col, observed=True)[metric].agg(['mean', 'count'])
    ss_time = (agg_time['count'] * (agg_time['mean'] - grand_mean) ** 2).sum()

    cell = df.groupby([cluster_col, time_col], observed=True)[metric].agg(['mean', 'count'])
    ss_cell = (cell['count'] * (cell['mean'] - grand_mean) ** 2).sum()
    ss_int = ss_cell - ss_cl - ss_time
    ss_res = total_ss - ss_cell

    return {
        'S_cl': float(ss_cl / total_ss),
        'S_time': float(ss_time / total_ss),
        'S_int': float(ss_int / total_ss),
        'S_res': float(ss_res / total_ss),
        'total_std': float(np.sqrt(total_ss / (len(df) - 1))),
    }


def compute_design_stats(df, cluster_col='PULocationID', time_col='time_slot',
                         min_cell_count=1):
    counts = df.groupby([cluster_col, time_col], observed=True).size()
    counts = counts[counts >= min_cell_count]
    if len(counts) == 0:
        raise ValueError('No cells remain after min_cell_count filter.')

    J = df[cluster_col].nunique()
    H = df[time_col].nunique()
    n_bar = counts.mean()
    cv = counts.std(ddof=0) / n_bar if n_bar > 0 else np.nan
    return {
        'J': int(J),
        'H': int(H),
        'n_cells': int(len(counts)),
        'n_bar': float(n_bar),
        'cv': float(cv),
    }


def assign_placebo_treatment(df, seed, cluster_col='PULocationID', time_col='time_slot',
                             tau=0.0, treatment_prob=0.5):
    df = df.copy()
    rng = np.random.default_rng(seed)
    cells = df[[cluster_col, time_col]].drop_duplicates()
    cells['treatment'] = rng.binomial(1, treatment_prob, size=len(cells))
    df = df.merge(cells, on=[cluster_col, time_col], how='left')
    df['y_obs'] = df['metric'] + tau * df['treatment']
    return df


def _ols_cluster_robust(y, treatment, clusters):
    X = add_constant(treatment)
    results = OLS(y, X).fit(cov_type='cluster', cov_kwds={'groups': clusters})
    ci = results.conf_int(alpha=0.05)
    return EstimateResult(
        method='raw',
        ate_hat=results.params[1],
        se=results.bse[1],
        ci_lo=ci[1, 0],
        ci_hi=ci[1, 1],
        pval=results.pvalues[1],
        rejected=results.pvalues[1] < 0.05,
    )


def estimate_raw(df, cluster_col='PULocationID'):
    return _ols_cluster_robust(
        df['y_obs'].values,
        df['treatment'].values,
        df[cluster_col].values,
    )


def summarize_month_params(df, cluster_col='PULocationID', time_col='time_slot',
                           min_cell_count=10):
    shares = variance_decomposition(
        df, metric='metric', cluster_col=cluster_col, time_col=time_col,
    )
    design = compute_design_stats(
        df, cluster_col=cluster_col, time_col=time_col, min_cell_count=min_cell_count,
    )
    theo_var = theoretical_var(
        J=design['J'], H=design['H'], n_bar=design['n_bar'], cv=design['cv'],
        S_cl=shares['S_cl'], S_time=shares['S_time'], S_int=shares['S_int'],
        S_res=shares['S_res'], total_std=shares['total_std'],
    )
    return {**shares, **design, 'theoretical_var': theo_var, 'theoretical_se': np.sqrt(theo_var)}


def _checkpoint_path(regime_key, method='raw', results_dir=None):
    d = results_dir if results_dir is not None else RESULTS_DIR
    return os.path.join(d, f'{regime_key}_{method}.pkl')


def _load_checkpoint(path):
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
    return None


def _save_checkpoint(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(data, f)


def run_placebo_mc(regime_key, df_month, month_params, n_sims=10, regime_index=0,
                   seed_base=0, tau=0.0, min_cell_count=10,
                   save_every=5, print_every=5, results_dir=None, force_restart=False):
    rd = results_dir if results_dir is not None else RESULTS_DIR
    os.makedirs(rd, exist_ok=True)
    ckpt_path = _checkpoint_path(regime_key, 'raw', rd)

    if force_restart and os.path.exists(ckpt_path):
        os.remove(ckpt_path)
        print(f'[{regime_key}] Force restart — deleted existing checkpoint.')

    ckpt = _load_checkpoint(ckpt_path)
    if ckpt is not None:
        records = ckpt['results'].to_dict('records')
        done = len(records)
        if done >= n_sims:
            print(f'[{regime_key}] Already complete ({done}/{n_sims}). Skipping.')
            return ckpt['results']
        print(f'[{regime_key}] Resuming from sim {done}/{n_sims}')
    else:
        records = []
        done = 0
        print(f'[{regime_key}] Starting {n_sims} placebo sims (tau={tau})')

    t0 = time.time()
    for i in range(done, n_sims):
        seed = seed_base + regime_index * n_sims + i
        t_sim = time.time()
        df_sim = assign_placebo_treatment(
            df_month, seed=seed, tau=tau, cluster_col='PULocationID', time_col='time_slot',
        )
        counts = df_sim.groupby(['PULocationID', 'time_slot'], observed=True).size()
        keep = counts[counts >= min_cell_count].index
        df_sim = df_sim.set_index(['PULocationID', 'time_slot']).loc[
            df_sim.set_index(['PULocationID', 'time_slot']).index.isin(keep)
        ].reset_index()

        r = estimate_raw(df_sim)
        t_est = time.time() - t_sim

        records.append({
            'sim_id': i,
            'seed': seed,
            'method': r.method,
            'ate_hat': r.ate_hat,
            'se': r.se,
            'ci_lo': r.ci_lo,
            'ci_hi': r.ci_hi,
            'pval': r.pval,
            'rejected': r.rejected,
            't_est': round(t_est, 4),
        })

        if (i + 1) % save_every == 0 or (i + 1) == n_sims:
            _save_checkpoint(ckpt_path, {
                'regime_key': regime_key,
                'month_params': month_params,
                'tau': tau,
                'n_sims_target': n_sims,
                'results': pd.DataFrame(records),
            })

        if (i + 1) % print_every == 0 or (i + 1) == n_sims:
            elapsed = time.time() - t0
            rate = (i + 1 - done) / elapsed if elapsed > 0 else 0
            eta = (n_sims - i - 1) / rate if rate > 0 else 0
            print(f'  [{regime_key}] {i + 1}/{n_sims}  ({rate:.1f} sims/sec, ETA {eta:.0f}s)')

    return pd.DataFrame(records)


def make_month_result_row(month, month_params, mc):
    tau_hats = mc['ate_hat'].values
    emp_var = np.var(tau_hats, ddof=1) if len(tau_hats) > 1 else np.nan
    emp_se = np.sqrt(emp_var) if np.isfinite(emp_var) else np.nan
    theo_se = month_params['theoretical_se']
    error_pct = 100.0 * abs(emp_se - theo_se) / theo_se if theo_se > 0 else np.nan
    return {
        'month': month,
        'n_sims': len(tau_hats),
        'J': month_params['J'],
        'H': month_params['H'],
        'n_bar': month_params['n_bar'],
        'cv': month_params['cv'],
        'S_cl': month_params['S_cl'],
        'S_time': month_params['S_time'],
        'S_int': month_params['S_int'],
        'S_res': month_params['S_res'],
        'total_std': month_params['total_std'],
        'theoretical_se': theo_se,
        'empirical_se': emp_se,
        'error_pct': error_pct,
        'mean_ate_hat': float(np.mean(tau_hats)),
        'mean_model_se': float(mc['se'].mean()),
    }


def load_regime_results(regime_key, results_dir=None):
    ckpt = _load_checkpoint(_checkpoint_path(regime_key, 'raw', results_dir))
    if ckpt is None:
        raise FileNotFoundError(f'No results found for regime {regime_key}')
    return ckpt['results']


print(f'power_nyc_utils loaded (v{POWER_NYC_UTILS_VERSION}).')
