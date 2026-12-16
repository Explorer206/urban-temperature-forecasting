"""Regular 30-minute series and exploratory diagnostics (not backtesting)."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

FREQUENCY = "30min"
DAILY_PERIOD = 48


@dataclass
class PreparedSeries:
    observed: pd.Series
    regular: pd.Series
    imputed: pd.Series
    analysis: pd.Series


def prepare_station_series(df, station, max_gap=4):
    """Fill bounded short gaps for EDA and select the longest complete segment.

    Interpolation uses both adjacent observations; call on training data only
    when evaluating a forecast. Never interpolate targets in a test set.
    """
    if not isinstance(max_gap, int) or max_gap < 0:
        raise ValueError("max_gap must be a nonnegative integer.")
    rows = df.loc[df["station"].eq(station), ["time", "ta"]].copy()
    if rows.empty:
        raise ValueError("No observations for this station.")
    rows["time"] = pd.to_datetime(rows["time"], errors="raise")
    if rows["time"].isna().any() or rows["time"].duplicated().any():
        raise ValueError("Missing or duplicate timestamps: run Data Quality first.")
    rows = rows.sort_values("time")
    values = pd.to_numeric(rows["ta"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    indexed = pd.Series(values.to_numpy(dtype=float), index=pd.DatetimeIndex(rows["time"]),
                        name="temperature")
    step = pd.Timedelta(FREQUENCY)
    if ((indexed.index - indexed.index[0]) % step != pd.Timedelta(0)).any():
        raise ValueError("Off-grid timestamps: expected one observation every 30 minutes.")
    if (indexed.index[-1] - indexed.index[0]) / step > 1_000_000:
        raise ValueError("Time range too large for a 30-minute grid.")
    observed = indexed.asfreq(FREQUENCY)
    missing = observed.isna()
    group = missing.ne(missing.shift(fill_value=False)).cumsum()
    complete_gap_size = missing.groupby(group).transform("sum")
    candidate = observed.interpolate(method="time", limit_area="inside")
    imputed = missing & complete_gap_size.le(max_gap) & candidate.notna()
    regular = observed.where(~imputed, candidate)
    # Do not drop NaNs and concatenate across a long gap.
    valid = regular.notna()
    if not valid.any():
        raise ValueError("No valid temperature observations.")
    block = valid.ne(valid.shift(fill_value=False)).cumsum()
    blocks = [part for _, part in regular[valid].groupby(block[valid])]
    analysis = max(blocks, key=len).asfreq(FREQUENCY)
    return PreparedSeries(observed, regular, imputed, analysis)


def adf_summary(series):
    """ADF with an intercept and AIC-selected lag, up to 48 lags."""
    from statsmodels.tsa.stattools import adfuller
    if len(series) < 20 or series.isna().any() or series.nunique() < 2:
        raise ValueError("ADF needs at least 20 consecutive nonconstant observations.")
    result = adfuller(series.to_numpy(), regression="c", autolag="AIC",
                     maxlag=min(DAILY_PERIOD, len(series) // 2 - 2))
    return {"statistic": float(result[0]), "p_value": float(result[1]),
            "lags": int(result[2]), "observations": int(result[3]),
            "critical_5pct": float(result[4]["5%"])}


def decompose_daily(series):
    """Robust STL with the daily cycle (48 half-hour observations)."""
    from statsmodels.tsa.seasonal import STL
    if len(series) < 2 * DAILY_PERIOD or series.isna().any():
        raise ValueError("STL requires at least two complete daily cycles.")
    result = STL(series, period=DAILY_PERIOD, robust=True).fit()
    return pd.DataFrame({"Observed": series, "Trend": result.trend,
                         "Seasonal": result.seasonal, "Residual": result.resid})
