"""Chronological model fitting and rolling-origin evaluation."""
from dataclasses import dataclass
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from time_series import prepare_station_series, DAILY_PERIOD, FREQUENCY

MODELS = ("Naive", "Seasonal Naive", "ARMA", "SARIMA")
ARMA_ORDERS = ((0,0), (1,0), (2,0), (1,1))
SARIMA_ORDER = (1,0,0)
SARIMA_SEASONAL = (0,1,0,DAILY_PERIOD)

@dataclass
class Forecast:
    mean: pd.Series
    lower: pd.Series | None = None
    upper: pd.Series | None = None
    specification: str = ""
    aic: float | None = None

def observed_grid(df, station):
    # This is solely timestamp alignment; no target values are filled.
    return prepare_station_series(df, station, max_gap=0).observed

def training_segment(train, max_gap=4):
    """Fill short internal gaps using only the supplied training window.
    Select the latest uninterrupted segment, ending exactly at the origin.
    """
    if train.empty or pd.isna(train.iloc[-1]):
        raise ValueError("Forecast origin has no observed temperature.")
    data = pd.DataFrame({"station": "train", "time": train.index, "ta": train.values})
    prepared = prepare_station_series(data, "train", max_gap)
    regular = prepared.regular
    missing = np.flatnonzero(regular.isna().to_numpy())
    segment = regular.iloc[missing[-1]+1:] if len(missing) else regular
    if len(segment) < 3 * DAILY_PERIOD:
        raise ValueError("At least three consecutive days of training data are required.")
    return segment

def fit_arma(train, order):
    p,q = order
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        result = ARIMA(train, order=(p,0,q)).fit(method_kwargs={"maxiter": 60})
    if not result.mle_retvals.get("converged", True) or not np.isfinite(result.aic):
        raise ValueError(f"ARMA({p},{q}) did not converge.")
    return result

def select_arma(train):
    results = []
    for order in ARMA_ORDERS:
        try:
            results.append((order, fit_arma(train, order)))
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
    if not results:
        raise ValueError("No ARMA candidate converged.")
    return min(results, key=lambda x: x[1].aic)

def forecast_model(train, model, horizon):
    if horizon < 1:
        raise ValueError("Forecast horizon must be positive.")
    if train.isna().any() or len(train) < 1 or train.index.freq is None:
        raise ValueError("A complete regular training series is required.")
    index = pd.date_range(train.index[-1]+pd.Timedelta(FREQUENCY),
                          periods=horizon, freq=FREQUENCY)
    if model == "Naive":
        return Forecast(pd.Series(train.iloc[-1], index=index), specification="Last observation")
    if model == "Seasonal Naive":
        if len(train) < DAILY_PERIOD:
            raise ValueError("Seasonal Naive needs 48 observations.")
        vals = np.resize(train.iloc[-DAILY_PERIOD:].to_numpy(), horizon)
        return Forecast(pd.Series(vals, index=index), specification="Repeat last 24 hours")
    if model == "ARMA":
        order, fit = select_arma(train)
        spec = f"ARMA({order[0]},{order[1]}) — training AIC"
    elif model == "SARIMA":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            fit = ARIMA(train, order=SARIMA_ORDER, seasonal_order=SARIMA_SEASONAL,
                        trend="n").fit(method_kwargs={"maxiter": 60})
        if not fit.mle_retvals.get("converged", True):
            raise ValueError("SARIMA did not converge.")
        spec = "SARIMA(1,0,0)(0,1,0)[48]"
    else:
        raise ValueError(f"Unknown model: {model}")
    prediction = fit.get_forecast(steps=horizon)
    interval = prediction.conf_int(alpha=.05)
    return Forecast(pd.Series(np.asarray(prediction.predicted_mean),index=index),
                    pd.Series(interval.iloc[:,0].to_numpy(),index=index),
                    pd.Series(interval.iloc[:,1].to_numpy(),index=index),
                    spec, float(fit.aic))

def backtest(grid, horizon=48, folds=3, train_days=14, models=MODELS):
    """Non-overlapping final windows; model selection and interpolation train-only.
    All models must succeed on a fold for that fold to enter the comparison.
    """
    if horizon < 1 or folds < 1 or train_days < 3:
        raise ValueError("Positive horizon/folds and at least three training days required.")
    if len(grid) < folds*horizon + 3*DAILY_PERIOD:
        raise ValueError("Not enough data for requested evaluation.")
    rows, logs = [], []
    for fold in range(1, folds+1):
        split = len(grid)-(folds-fold+1)*horizon
        raw_train = grid.iloc[max(0,split-train_days*DAILY_PERIOD):split]
        actual = grid.iloc[split:split+horizon]
        log = {"fold":fold, "origin":raw_train.index[-1], "test_start":actual.index[0],
               "test_end":actual.index[-1], "observed_targets":int(actual.notna().sum())}
        try:
            if not actual.notna().any():
                raise ValueError("No observed test targets.")
            train = training_segment(raw_train)
            log["train_rows"]=len(train)
            predictions = {model:forecast_model(train, model, horizon) for model in models}
            for model,pred in predictions.items():
                if not pred.mean.index.equals(actual.index) or not np.isfinite(pred.mean).all():
                    raise ValueError(f"Invalid forecast from {model}.")
            for model,pred in predictions.items():
                for t in actual.index:
                    rows.append({"fold":fold,"time":t,"model":model,
                                 "actual":actual.loc[t],"prediction":pred.mean.loc[t],
                                 "specification":pred.specification})
            log["status"]="OK"
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            log["status"]=f"Skipped: {exc}"
        logs.append(log)
    return pd.DataFrame(rows, columns=["fold","time","model","actual","prediction","specification"]),pd.DataFrame(logs)

def score_predictions(predictions, by_fold=False):
    valid = predictions.dropna(subset=["actual","prediction"]).copy()
    if valid.empty:
        return pd.DataFrame(columns=["model","MAE","RMSE","n"])
    valid["absolute_error"] = (valid.actual-valid.prediction).abs()
    valid["squared_error"] = (valid.actual-valid.prediction)**2
    group = ["model","fold"] if by_fold else ["model"]
    scores=valid.groupby(group,as_index=False).agg(MAE=("absolute_error","mean"),
        RMSE=("squared_error","mean"),n=("actual","size"))
    scores["RMSE"]=np.sqrt(scores.RMSE)
    return scores.sort_values("MAE").reset_index(drop=True)
