import unittest
import numpy as np
import pandas as pd
from forecasting import backtest, training_segment, forecast_model, score_predictions

class ForecastingTests(unittest.TestCase):
    def series(self,n=480):
        idx=pd.date_range("2025-06-01",periods=n,freq="30min")
        return pd.Series(20+3*np.sin(np.arange(n)*2*np.pi/48),index=idx)

    def test_baselines_and_alignment(self):
        s=self.series()
        naive=forecast_model(s,"Naive",60)
        seasonal=forecast_model(s,"Seasonal Naive",60)
        np.testing.assert_allclose(naive.mean,s.iloc[-1])
        np.testing.assert_allclose(seasonal.mean,np.resize(s.iloc[-48:],60))
        self.assertEqual(naive.mean.index[0],s.index[-1]+pd.Timedelta(minutes=30))

    def test_future_changes_do_not_change_first_fold_predictions(self):
        s=self.series()
        p1,_=backtest(s,48,3,7,models=("Naive","Seasonal Naive"))
        s2=s.copy()
        s2.iloc[-144:]+=100
        p2,_=backtest(s2,48,3,7,models=("Naive","Seasonal Naive"))
        np.testing.assert_allclose(p1[p1.fold.eq(1)].prediction,p2[p2.fold.eq(1)].prediction)

    def test_missing_targets_not_filled(self):
        s=self.series()
        s.iloc[-10]=np.nan
        p,logs=backtest(s,48,2,7,models=("Naive","Seasonal Naive"))
        self.assertTrue(logs.status.eq("OK").all())
        self.assertEqual(p.actual.isna().sum(),2)
        self.assertTrue(score_predictions(p).n.eq(95).all())

    def test_missing_origin_skips_fold(self):
        s=self.series()
        s.iloc[-49]=np.nan
        p,logs=backtest(s,48,1,7,models=("Naive","Seasonal Naive"))
        self.assertTrue(p.empty)
        self.assertIn("origin",logs.status.iloc[0])

    def test_long_gap_uses_latest_segment(self):
        s=self.series()
        s.iloc[100:120]=np.nan
        out=training_segment(s)
        self.assertEqual(out.index[0],s.index[120])

    def test_statistical_models(self):
        s=self.series()+np.random.default_rng(42).normal(0,.3,480)
        for model in ["ARMA","SARIMA"]:
            f=forecast_model(s,model,48)
            self.assertTrue(np.isfinite(f.mean).all())
            self.assertTrue((f.lower<=f.mean).all())
            self.assertTrue((f.upper>=f.mean).all())
