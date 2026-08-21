NYC_POWER_SIM_VERSION = "1.3"

import os
import time
import pickle
import numpy as np
import pandas as pd
from dataclasses import dataclass

try:
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools import add_constant
except ImportError as e:
    raise ImportError(
        "statsmodels is required. Run `%pip install statsmodels` in the notebook first."
    ) from e


CACHE_DIR = './output/data_cache/'
METRIC = 'trip_duration_sec'
MIN_CELL_COUNT = 10
SWITCH_HOURS = 1
BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"
RESULTS_DIR = './output/sim_results/'


def _clean_taxi_data(df, label=""):
    n_start = len(df)
    df = df[['tpep_pickup_datetime', 'tpep_dropoff_datetime',
             'PULocationID', 'DOLocationID',
             'trip_distance', 'passenger_count']].copy()

    df['trip_duration_sec'] = (
        df['tpep_dropoff_datetime'] - df['tpep_pickup_datetime']
    ).dt.total_seconds()

    mask = (
        df['trip_duration_sec'].between(60, 7200) &
        df['PULocationID'].notna() &
        df['DOLocationID'].notna() &
        df['trip_distance'].between(0.1, 100) &
        (df['PULocationID'] != 264) &
        (df['PULocationID'] != 265) &
        (df['DOLocationID'] != 264) &
        (df['DOLocationID'] != 265)
    )
    df = df.loc[mask].reset_index(drop=True)

    df['PULocationID'] = df['PULocationID'].astype(int)
    df['pickup_hour'] = df['tpep_pickup_datetime'].dt.hour
    df['pickup_date'] = df['tpep_pickup_datetime'].dt.date

    n_end = len(df)
    print(f"  {label}: {n_start:,} -> {n_end:,} rows ({n_start - n_end:,} dropped, "
          f"{(n_start - n_end) / n_start:.1%})")
    return df


def _slot_index(df, switch_hours, origin=None):
    date = pd.to_datetime(pd.Series(df['pickup_date'].values))
    origin = pd.Timestamp(origin) if origin is not None else date.min()
    day = (date - origin).dt.days.to_numpy()
    return (day * (24 // switch_hours) + df['pickup_hour'].to_numpy() // switch_hours).astype(np.int64)


def download_month(month, cache_dir=CACHE_DIR, force_redownload=False):
    """Download and clean one month of NYC yellow taxi data."""
    path = os.path.join(cache_dir, f'df_month_clean_{month}.parquet') if cache_dir else None
    if not force_redownload and path:
        try:
            df = pd.read_parquet(path)
            print(f"Loaded {month} from cache ({cache_dir}): {len(df):,} rows")
            return df
        except (FileNotFoundError, OSError):
            pass

    print(f"Downloading {month}...")
    df_raw = pd.read_parquet(f"{BASE_URL}/yellow_tripdata_{month}.parquet")
    df = _clean_taxi_data(df_raw, month)
    del df_raw

    month_lo = pd.Timestamp(month + '-01').date()
    month_hi = (pd.Timestamp(month + '-01') + pd.offsets.MonthEnd(1)).date()
    df = df.loc[(df['pickup_date'] >= month_lo) & (df['pickup_date'] <= month_hi)].reset_index(drop=True)

    if path:
        os.makedirs(cache_dir, exist_ok=True)
        df.to_parquet(path, index=False)
        print(f"Cached {month} to {cache_dir}")
    return df


def _filter_sparse_cells(df, min_cell_count):
    counts = df.groupby(['PULocationID', 'time_slot'], observed=True).size()
    keep = counts[counts >= min_cell_count].index
    idx = pd.MultiIndex.from_frame(df[['PULocationID', 'time_slot']])
    return df.loc[idx.isin(keep)].reset_index(drop=True)


def prepare_power_month(df, metric=METRIC, switch_hours=SWITCH_HOURS, min_cell_count=MIN_CELL_COUNT):
    """Prepare one month for placebo switchback validation."""
    df = df.copy()
    df['metric'] = df[metric].astype(float)
    exp_dates = sorted(df['pickup_date'].unique())
    df['time_slot'] = _slot_index(df, switch_hours=switch_hours, origin=exp_dates[0])

    n_cells_before = df.groupby(['PULocationID', 'time_slot'], observed=True).ngroups
    df = _filter_sparse_cells(df, min_cell_count)

    n_b = df.groupby(['PULocationID', 'time_slot'], observed=True).size().to_numpy()
    nbar = n_b.mean() if len(n_b) else float('nan')
    cv = n_b.std(ddof=0) / nbar if len(n_b) and nbar > 0 else float('nan')
    print(f"Prepared month: {len(df):,} obs, {len(n_b):,} cells "
          f"(of {n_cells_before:,}, n_b>={min_cell_count}), n_bar={nbar:.1f}, cv={cv:.3f}")
    return df


@dataclass
class EstimateResult:
    method: str
    ate_hat: float
    se: float
    ci_lo: float
    ci_hi: float
    pval: float
    rejected: bool


def theoretical_var(J, H, n_bar, cv, S_cl, S_time, S_int, S_res, total_std, n_units=None):
    """Closed-form Var(tau_hat) from the power paper."""
    units = J * H if n_units is None else n_units
    macro = S_cl + S_time + S_int
    cluster_component = macro * (1.0 / n_bar + 1.0 + cv ** 2)
    residual_component = S_res / n_bar
    return 4.0 * total_std ** 2 / units * (cluster_component + residual_component)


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

    n_obs, n_cells = len(df), len(cell)
    sigma_res2 = ss_res / max(n_obs - n_cells, 1)
    ss_macro_debiased = max(float(ss_cell - (n_cells - 1) * sigma_res2), 0.0)

    return {
        'S_cl': float(ss_cl / total_ss),
        'S_time': float(ss_time / total_ss),
        'S_int': float(ss_int / total_ss),
        'S_res': float(ss_res / total_ss),
        'S_macro_debiased': float(ss_macro_debiased / total_ss),
        'total_std': float(np.sqrt(total_ss / (n_obs - 1))),
    }


def design_based_diagnostics(df, metric='metric', cluster_col='PULocationID',
                             time_col='time_slot'):
    """Placebo variance and size-shock dependence ratio R."""
    cell = df.groupby([cluster_col, time_col], observed=True)[metric].agg(['mean', 'count'])
    n_b = cell['count'].to_numpy(dtype=float)
    mean_b = cell['mean'].to_numpy(dtype=float)

    N = n_b.sum()
    B = len(n_b)
    grand_mean = (n_b * mean_b).sum() / N
    omega2 = (mean_b - grand_mean) ** 2

    sum_n2 = (n_b ** 2).sum()
    sum_n2_w2 = (n_b ** 2 * omega2).sum()
    sum_w2 = omega2.sum()

    var_design = 4.0 * sum_n2_w2 / N ** 2
    var_factorized = 4.0 * sum_n2 * (sum_w2 / B) / N ** 2
    R = (sum_n2_w2 / sum_n2) / (sum_w2 / B) if sum_w2 > 0 else np.nan

    return {
        'se_design': float(np.sqrt(var_design)),
        'se_factorized': float(np.sqrt(var_factorized)),
        'R_size_shock': float(R),
        'corr_n_omega2': float(np.corrcoef(n_b, omega2)[0, 1]) if B > 2 else np.nan,
    }


def compute_design_stats(df, cluster_col='PULocationID', time_col='time_slot', min_cell_count=1):
    counts = df.groupby([cluster_col, time_col], observed=True).size()
    counts = counts[counts >= min_cell_count]
    if len(counts) == 0:
        raise ValueError('No cells remain after min_cell_count filter.')

    return {
        'J': int(df[cluster_col].nunique()),
        'H': int(df[time_col].nunique()),
        'n_cells': int(len(counts)),
        'n_bar': float(counts.mean()),
        'cv': float(counts.std(ddof=0) / counts.mean()) if counts.mean() > 0 else np.nan,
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
    return _ols_cluster_robust(df['y_obs'].values, df['treatment'].values, df[cluster_col].values)


def summarize_month_params(df, cluster_col='PULocationID', time_col='time_slot', min_cell_count=10):
    shares = variance_decomposition(df, metric='metric', cluster_col=cluster_col, time_col=time_col)
    design = compute_design_stats(df, cluster_col=cluster_col, time_col=time_col, min_cell_count=min_cell_count)
    diag = design_based_diagnostics(df, cluster_col=cluster_col, time_col=time_col)

    units = design['n_cells']
    common = dict(
        J=design['J'], H=design['H'], n_bar=design['n_bar'], cv=design['cv'],
        total_std=shares['total_std'], n_units=units,
    )
    theo_var = theoretical_var(
        S_cl=shares['S_cl'], S_time=shares['S_time'], S_int=shares['S_int'],
        S_res=shares['S_res'], **common,
    )
    theo_var_grid = theoretical_var(
        S_cl=shares['S_cl'], S_time=shares['S_time'], S_int=shares['S_int'],
        S_res=shares['S_res'], **{**common, 'n_units': None},
    )
    macro_db = shares['S_macro_debiased']
    theo_var_debiased = theoretical_var(
        S_cl=macro_db, S_time=0.0, S_int=0.0, S_res=1.0 - macro_db, **common,
    )

    return {
        **shares, **design, **diag,
        'grid_fill_rate': units / (design['J'] * design['H']),
        'theoretical_var': theo_var,
        'theoretical_se': float(np.sqrt(theo_var)),
        'theoretical_se_grid': float(np.sqrt(theo_var_grid)),
        'theoretical_se_debiased': float(np.sqrt(theo_var_debiased)),
    }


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
        df_sim = assign_placebo_treatment(df_month, seed=seed, tau=tau)
        df_sim = _filter_sparse_cells(df_sim, min_cell_count)
        r = estimate_raw(df_sim)
        t_est = time.time() - t_sim

        records.append({
            'sim_id': i, 'seed': seed, 'method': r.method,
            'ate_hat': r.ate_hat, 'se': r.se, 'ci_lo': r.ci_lo, 'ci_hi': r.ci_hi,
            'pval': r.pval, 'rejected': r.rejected, 't_est': round(t_est, 4),
        })

        if (i + 1) % save_every == 0 or (i + 1) == n_sims:
            _save_checkpoint(ckpt_path, {
                'regime_key': regime_key, 'month_params': month_params,
                'tau': tau, 'n_sims_target': n_sims, 'results': pd.DataFrame(records),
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

    def _err(pred):
        return 100.0 * abs(emp_se - pred) / pred if pred and pred > 0 else np.nan

    return {
        'month': month, 'n_sims': len(tau_hats),
        'J': month_params['J'], 'H': month_params['H'],
        'n_cells': month_params['n_cells'], 'grid_fill_rate': month_params['grid_fill_rate'],
        'n_bar': month_params['n_bar'], 'cv': month_params['cv'],
        'S_cl': month_params['S_cl'], 'S_time': month_params['S_time'],
        'S_int': month_params['S_int'], 'S_res': month_params['S_res'],
        'S_macro_debiased': month_params['S_macro_debiased'],
        'total_std': month_params['total_std'],
        'theoretical_se': theo_se,
        'theoretical_se_grid': month_params['theoretical_se_grid'],
        'theoretical_se_debiased': month_params['theoretical_se_debiased'],
        'se_design': month_params['se_design'],
        'se_factorized': month_params['se_factorized'],
        'R_size_shock': month_params['R_size_shock'],
        'corr_n_omega2': month_params['corr_n_omega2'],
        'empirical_se': emp_se,
        'error_pct': _err(theo_se),
        'error_pct_grid': _err(month_params['theoretical_se_grid']),
        'error_pct_design': _err(month_params['se_design']),
        'mc_se_pct': 100.0 / np.sqrt(2 * (len(tau_hats) - 1)) if len(tau_hats) > 1 else np.nan,
        'mean_ate_hat': float(np.mean(tau_hats)), 'mean_model_se': float(mc['se'].mean()),
    }


REQUIRED_NAMES = [
    'download_month', 'prepare_power_month', 'summarize_month_params',
    'run_placebo_mc', 'make_month_result_row', 'design_based_diagnostics',
]

print(f'nyc_power_sim loaded (v{NYC_POWER_SIM_VERSION}).')
