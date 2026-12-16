import unittest
import numpy as np
import pandas as pd
from time_series import prepare_station_series, adf_summary, decompose_daily

class TimeSeriesTests(unittest.TestCase):
    def make_data(self, values):
        return pd.DataFrame({"station": "A", "time": pd.date_range("2025-06-01", periods=len(values), freq="30min"), "ta": values})

    def test_short_gap_reconstructed_long_gap_not_filled(self):
        df = self.make_data([10, np.nan, 12, 13, np.nan, np.nan, np.nan, 17, 18])
        p = prepare_station_series(df, "A", max_gap=1)
        self.assertEqual(p.regular.iloc[1], 11)
        self.assertEqual(p.imputed.sum(), 1)
        self.assertEqual(p.regular.isna().sum(), 3)
        self.assertEqual(len(p.analysis), 4)

    def test_absent_timestamp_reinserted(self):
        df = self.make_data([10, 11, 12]).drop(index=1)
        p = prepare_station_series(df, "A")
        self.assertTrue(pd.isna(p.observed.iloc[1]))
        self.assertEqual(p.regular.iloc[1], 11)

    def test_off_grid_rejected(self):
        df = self.make_data([10, 11, 12])
        df.loc[1, "time"] += pd.Timedelta(minutes=2)
        with self.assertRaises(ValueError):
            prepare_station_series(df, "A")

    def test_adf_and_stl(self):
        rng = np.random.default_rng(42)
        y = 20 + 4*np.sin(np.arange(480)*2*np.pi/48) + rng.normal(0, .4, 480)
        s = prepare_station_series(self.make_data(y), "A").analysis
        self.assertTrue(0 <= adf_summary(s)["p_value"] <= 1)
        c = decompose_daily(s)
        np.testing.assert_allclose(c.Observed, c.Trend+c.Seasonal+c.Residual)

    def test_boundary_missing_never_extrapolated(self):
        p = prepare_station_series(self.make_data([np.nan, 11, 12, np.nan]), "A")
        self.assertEqual(p.imputed.sum(), 0)
        self.assertEqual(len(p.analysis), 2)
