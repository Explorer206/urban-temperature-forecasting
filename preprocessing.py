"""Audit and clean 30-minute station observations without inventing measurements."""
import numpy as np
import pandas as pd

REQUIRED = ["time", "station", "ta", "lat", "lon", "lcz", "humidity"]
FREQ = "30min"

def audit_and_clean(raw):
    missing = set(REQUIRED) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    df = raw.copy()
    df["time"] = pd.to_datetime(df["time"], format="%d.%m.%Y %H:%M", errors="coerce")
    df["station"] = df["station"].astype("string").str.strip().replace("", pd.NA)
    for col in ["ta", "lat", "lon", "humidity"]:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ".", regex=False),
                                errors="coerce").replace([np.inf, -np.inf], np.nan)
    invalid_key = df[["station", "time"]].isna().any(axis=1)
    valid = df.loc[~invalid_key].copy()
    # Deduplicate on the observation key, not all columns. Keep first occurrence.
    duplicates = valid.duplicated(["station", "time"])
    unique = valid.loc[~duplicates].sort_values(["station", "time"]).copy()
    unique["missing_temperature"] = unique["ta"].isna()
    unique["invalid_temperature"] = unique["ta"].notna() & ~unique["ta"].between(-40, 45)
    unique["invalid_humidity"] = unique["humidity"].notna() & ~unique["humidity"].between(0, 100)
    unique["invalid_coordinates"] = ~unique["lat"].between(-90, 90) | ~unique["lon"].between(-180, 180)
    # Detect isolated spikes only when immediate observations exist on both sides.
    g = unique.groupby("station", sort=False)
    prev, nxt = g["ta"].shift(1), g["ta"].shift(-1)
    dt_prev = unique["time"] - g["time"].shift(1)
    dt_next = g["time"].shift(-1) - unique["time"]
    delta = pd.Timedelta(FREQ)
    unique["suspected_spike"] = (
        dt_prev.eq(delta) & dt_next.eq(delta)
        & ((prev - nxt).abs() <= 3)
        & ((unique["ta"] - prev).abs() >= 6)
        & ((unique["ta"] - nxt).abs() >= 6)
        & ((unique["ta"] - prev) * (unique["ta"] - nxt) > 0)
        & ~unique["invalid_temperature"]
    )
    flags = ["missing_temperature", "invalid_temperature", "invalid_humidity",
             "invalid_coordinates", "suspected_spike"]
    # Flag spikes for review; do not silently discard plausible weather events.
    rejected = unique[flags[:-1]].any(axis=1)
    cleaned = unique.loc[~rejected, df.columns].copy()
    report_rows = []
    for station, group in unique.groupby("station"):
        observed = pd.DatetimeIndex(group["time"])
        # Station-specific observed span; no assumptions about missing edge dates.
        expected = pd.date_range(observed.min(), observed.max(), freq=FREQ)
        report_rows.append({
            "station": station,
            "records": len(group),
            "missing_intervals": len(expected.difference(observed)),
            "off_grid": len(observed.difference(expected)),
            **{flag: int(group[flag].sum()) for flag in flags},
            "rows_rejected": int(rejected.loc[group.index].sum()),
        })
    station_report = pd.DataFrame(report_rows, columns=["station", "records",
        "missing_intervals", "off_grid", *flags, "rows_rejected"])
    summary = {"raw_rows": len(raw), "clean_rows": len(cleaned),
               "invalid_keys": int(invalid_key.sum()), "duplicates": int(duplicates.sum()),
               **{col: int(station_report[col].sum()) for col in
                  ["missing_intervals", "off_grid", *flags, "rows_rejected"]}}
    return cleaned.reset_index(drop=True), summary, station_report, unique.loc[unique[flags].any(axis=1)].copy()
