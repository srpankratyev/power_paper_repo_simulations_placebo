DATA_PREP_VERSION = "2.0-true-switchback-four-windows"

import os
import numpy as np
import pandas as pd

CACHE_DIR = './output/data_cache/'

SEED = 42
TAU = -30.0
METRIC = 'trip_duration_sec'
CLUSTER = 'PULocationID'
TIME = 'pickup_hour'
TRAIN_FRAC = 0.6
MIN_PAIR_COUNT = 5
MIN_CELL_COUNT = 10

BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"

PRE_MONTHS = ['2023-12']
EXP_MONTHS = ['2024-01', '2024-02']

SWITCH_HOURS = 1
WINDOW_DAYS = {
    'train': 28,
    'val': 7,
    'test': 7,
    'ate': 14,
}


def download_and_clean(cache_dir=CACHE_DIR, force_redownload=False):
    """Download and clean pre-period and experiment NYC yellow taxi data."""
    _pre_tag, _exp_tag = '_'.join(PRE_MONTHS), '_'.join(EXP_MONTHS)
    pre_path = os.path.join(cache_dir, f'df_pre_clean_{_pre_tag}.parquet') if cache_dir else None
    exp_path = os.path.join(cache_dir, f'df_exp_clean_{_exp_tag}.parquet') if cache_dir else None

    if not force_redownload and pre_path and exp_path:
        try:
            df_pre = pd.read_parquet(pre_path)
            df_exp = pd.read_parquet(exp_path)
            print(f"Loaded from cache ({cache_dir}): "
                  f"pre={len(df_pre):,} rows, exp={len(df_exp):,} rows")
            return df_pre, df_exp
        except (FileNotFoundError, OSError):
            pass

    def _fetch(months, label):
        parts = []
        for m in months:
            print(f"Downloading {m} ({label})...")
            part = pd.read_parquet(f"{BASE_URL}/yellow_tripdata_{m}.parquet")
            print(f"  {m}: {len(part):,} rows")
            parts.append(part)
        return pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]

    df_pre_raw = _fetch(PRE_MONTHS, "pre-period")
    df_exp_raw = _fetch(EXP_MONTHS, "experiment period")

    df_pre = _clean_taxi_data(df_pre_raw, f"{'+'.join(PRE_MONTHS)} (pre)")
    df_exp = _clean_taxi_data(df_exp_raw, f"{'+'.join(EXP_MONTHS)} (exp)")
    del df_pre_raw, df_exp_raw

    exp_lo = pd.Timestamp(min(EXP_MONTHS) + '-01').date()
    exp_hi = (pd.Timestamp(max(EXP_MONTHS) + '-01') + pd.offsets.MonthEnd(1)).date()
    df_exp = df_exp.loc[(df_exp['pickup_date'] >= exp_lo)
                        & (df_exp['pickup_date'] <= exp_hi)].reset_index(drop=True)

    print(f"\nPre-period: {len(df_pre):,}")
    print(f"Experiment: {len(df_exp):,}")
    print(f"Unique zones (exp): {df_exp['PULocationID'].nunique()}")

    if pre_path and exp_path:
        os.makedirs(cache_dir, exist_ok=True)
        df_pre.to_parquet(pre_path, index=False)
        df_exp.to_parquet(exp_path, index=False)
        print(f"Cached cleaned data to {cache_dir} for next run")

    return df_pre, df_exp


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
    df['DOLocationID'] = df['DOLocationID'].astype(int)
    df['pickup_hour'] = df['tpep_pickup_datetime'].dt.hour
    df['pickup_date'] = df['tpep_pickup_datetime'].dt.date
    df['day_of_week'] = df['tpep_pickup_datetime'].dt.dayofweek
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['week_of_month'] = (df['tpep_pickup_datetime'].dt.day - 1) // 7

    n_end = len(df)
    print(f"  {label}: {n_start:,} -> {n_end:,} rows ({n_start - n_end:,} dropped, "
          f"{(n_start - n_end) / n_start:.1%})")
    return df


def build_features(df_pre, df_exp):
    """Join pre-period aggregates and cyclical hour features onto experiment data."""
    global_mean_pre = df_pre[METRIC].mean()

    zone_agg = df_pre.groupby('PULocationID')[METRIC].agg(
        zone_mean_pre='mean', zone_median_pre='median',
        zone_std_pre='std', zone_count_pre='count',
    ).reset_index()

    zone_hour_agg = df_pre.groupby(['PULocationID', 'pickup_hour'])[METRIC].agg(
        zone_hour_mean_pre='mean', zone_hour_count_pre='count',
    ).reset_index()

    zone_dow_agg = df_pre.groupby(['PULocationID', 'day_of_week'])[METRIC].agg(
        zone_dow_mean_pre='mean',
    ).reset_index()

    dozone_agg = df_pre.groupby('DOLocationID')[METRIC].agg(
        do_zone_mean_pre='mean',
    ).reset_index()

    pair_agg = df_pre.groupby(['PULocationID', 'DOLocationID'])[METRIC].agg(
        zone_pair_mean_raw='mean', zone_pair_count_pre='count',
    ).reset_index()

    df_exp = df_exp.merge(zone_agg, on='PULocationID', how='left')
    df_exp = df_exp.merge(zone_hour_agg, on=['PULocationID', 'pickup_hour'], how='left')
    df_exp = df_exp.merge(zone_dow_agg, on=['PULocationID', 'day_of_week'], how='left')
    df_exp = df_exp.merge(dozone_agg, on='DOLocationID', how='left')
    df_exp = df_exp.merge(pair_agg, on=['PULocationID', 'DOLocationID'], how='left')

    for col in ['zone_mean_pre', 'zone_median_pre', 'zone_std_pre',
                'zone_hour_mean_pre', 'zone_dow_mean_pre', 'do_zone_mean_pre',
                'zone_pair_mean_raw']:
        df_exp[col] = df_exp[col].fillna(global_mean_pre)
    df_exp['zone_std_pre'] = df_exp['zone_std_pre'].replace(0, np.nan).fillna(df_pre[METRIC].std())
    df_exp['zone_count_pre'] = df_exp['zone_count_pre'].fillna(0)
    df_exp['zone_hour_count_pre'] = df_exp['zone_hour_count_pre'].fillna(0)
    df_exp['zone_pair_count_pre'] = df_exp['zone_pair_count_pre'].fillna(0)

    thin_pair = df_exp['zone_pair_count_pre'] < MIN_PAIR_COUNT
    df_exp['zone_pair_mean_pre'] = np.where(
        thin_pair, df_exp['zone_mean_pre'], df_exp['zone_pair_mean_raw'])
    n_thin = thin_pair.mean()
    print(f"zone_pair_mean_pre: {n_thin:.1%} of rows fell back to zone_mean_pre "
          f"(pair count < {MIN_PAIR_COUNT})")

    df_exp['hour_sin'] = np.sin(2 * np.pi * df_exp['pickup_hour'] / 24)
    df_exp['hour_cos'] = np.cos(2 * np.pi * df_exp['pickup_hour'] / 24)

    df_exp['passenger_count'] = df_exp['passenger_count'].fillna(1).clip(1, 6).astype(int)

    num_features = [
        'trip_distance', 'passenger_count',
        'zone_mean_pre', 'zone_median_pre', 'zone_std_pre', 'zone_count_pre',
        'zone_hour_mean_pre', 'zone_hour_count_pre', 'zone_dow_mean_pre',
        'do_zone_mean_pre', 'zone_pair_mean_pre', 'zone_pair_count_pre',
        'hour_sin', 'hour_cos',
    ]
    cat_features = [
        'PULocationID', 'DOLocationID', 'pickup_hour',
        'day_of_week', 'is_weekend', 'week_of_month',
    ]

    print(f"\nExperiment data with features: {len(df_exp):,} rows, {len(df_exp.columns)} columns")
    print(f"Feature sets: {len(num_features)} numeric, {len(cat_features)} categorical")
    return df_exp, num_features, cat_features


def _slot_index(df, switch_hours, origin=None):
    """Calendar-aware switchback slot index."""
    date = pd.to_datetime(pd.Series(df['pickup_date'].values))
    origin = pd.Timestamp(origin) if origin is not None else date.min()
    day = (date - origin).dt.days.to_numpy()
    return (day * (24 // switch_hours) + df['pickup_hour'].to_numpy() // switch_hours).astype(np.int64)


def assign_switchback_and_split(df_exp, cat_features, seed=SEED, tau=TAU,
                                switch_hours=SWITCH_HOURS, window_days=None,
                                min_cell_count=MIN_CELL_COUNT):
    """Assign hourly switchback treatment and split into train/val/test/ate windows."""
    window_days = window_days or WINDOW_DAYS
    rng = np.random.default_rng(seed)

    exp_dates = sorted(df_exp['pickup_date'].unique())
    needed = sum(window_days.values())
    if len(exp_dates) < needed:
        raise ValueError(
            f"{needed} days requested across {list(window_days)} but the experiment "
            f"period has only {len(exp_dates)}. Add months to EXP_MONTHS.")

    df_exp = df_exp.copy()
    df_exp['time_slot'] = _slot_index(df_exp, switch_hours, origin=exp_dates[0])

    slots = df_exp[['PULocationID', 'time_slot']].drop_duplicates()
    slots['treatment'] = rng.binomial(1, 0.5, size=len(slots))
    df_exp = df_exp.merge(slots, on=['PULocationID', 'time_slot'], how='left')
    df_exp['y_obs'] = df_exp[METRIC] + tau * df_exp['treatment']

    bounds, start = {}, 0
    for name, n_days in window_days.items():
        bounds[name] = set(exp_dates[start:start + n_days])
        start += n_days

    for col in cat_features:
        df_exp[col] = df_exp[col].astype('category')

    print(f"Switchback: {switch_hours}h slots, one Bernoulli(0.5) draw per "
          f"(zone, slot) -- {len(slots):,} randomization units")
    print(f"Treatment rate: {df_exp['treatment'].mean():.3f}   true tau: {tau}")

    out = {}
    for name, dates in bounds.items():
        w = df_exp.loc[df_exp['pickup_date'].isin(dates)]
        counts = w.groupby(['PULocationID', 'time_slot'], observed=True).size()
        keep = counts[counts >= min_cell_count].index
        n_cells_before = len(counts)
        w = w.set_index(['PULocationID', 'time_slot']).loc[
            w.set_index(['PULocationID', 'time_slot']).index.isin(keep)].reset_index()
        n_b = w.groupby(['PULocationID', 'time_slot'], observed=True).size().to_numpy()
        nbar = n_b.mean() if len(n_b) else float('nan')
        cv = n_b.std() / nbar if len(n_b) and nbar > 0 else float('nan')
        out[name] = w.reset_index(drop=True)
        print(f"  {name:<5} {len(dates):>3} days  {len(w):>10,} obs  "
              f"{len(n_b):>7,} cells (of {n_cells_before:,}, n_b>={min_cell_count})  "
              f"n_bar={nbar:7.1f}  cv={cv:5.3f}  "
              f"kappa={1 + nbar * (1 + cv ** 2):8.1f}")

    return out['train'], out['val'], out['test'], out['ate']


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


def slot_index(df, switch_hours=1, origin=None):
    return _slot_index(df, switch_hours=switch_hours, origin=origin)


def prepare_power_month(df, metric=METRIC, switch_hours=SWITCH_HOURS, min_cell_count=MIN_CELL_COUNT):
    """Prepare one month for placebo switchback validation."""
    df = df.copy()
    df['metric'] = df[metric].astype(float)
    exp_dates = sorted(df['pickup_date'].unique())
    df['time_slot'] = slot_index(df, switch_hours=switch_hours, origin=exp_dates[0])

    counts = df.groupby(['PULocationID', 'time_slot'], observed=True).size()
    keep = counts[counts >= min_cell_count].index
    n_cells_before = len(counts)
    df = df.set_index(['PULocationID', 'time_slot']).loc[
        df.set_index(['PULocationID', 'time_slot']).index.isin(keep)
    ].reset_index()

    n_b = df.groupby(['PULocationID', 'time_slot'], observed=True).size().to_numpy()
    nbar = n_b.mean() if len(n_b) else float('nan')
    cv = n_b.std(ddof=0) / nbar if len(n_b) and nbar > 0 else float('nan')
    print(f"Prepared month: {len(df):,} obs, {len(n_b):,} cells "
          f"(of {n_cells_before:,}, n_b>={min_cell_count}), n_bar={nbar:.1f}, cv={cv:.3f}")
    return df


print(f'data_prep loaded (v{DATA_PREP_VERSION}).')
