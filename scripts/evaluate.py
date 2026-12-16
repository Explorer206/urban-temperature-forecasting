"""Reproduce the example evaluation on either synthetic dataset."""
import argparse
from pathlib import Path
import sys
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from preprocessing import audit_and_clean
from forecasting import observed_grid,backtest,score_predictions

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--dataset",choices=["synthetic_weather","synthetic_weather_quality"],default="synthetic_weather")
    parser.add_argument("--station",default="Synthetic Urban 01")
    parser.add_argument("--horizon-hours",type=int,default=24)
    parser.add_argument("--folds",type=int,default=3)
    parser.add_argument("--train-days",type=int,default=14)
    parser.add_argument("--output",type=Path,default=ROOT/"results"/"run")
    args=parser.parse_args()
    df,*_=audit_and_clean(pd.read_csv(ROOT/"data"/(args.dataset+".csv"),sep=";"))
    pred,logs=backtest(observed_grid(df,args.station),args.horizon_hours*2,args.folds,args.train_days)
    scores=score_predictions(pred)
    args.output.mkdir(parents=True,exist_ok=True)
    for name,table in [("predictions",pred),("metrics",scores),("folds",logs)]:
        table.to_csv(args.output/(name+".csv"),index=False)
    print(logs.to_string(index=False))
    print(scores.to_string(index=False))
    if not logs.status.eq("OK").all():
        raise SystemExit("Some folds failed; see folds.csv.")
if __name__=="__main__":
    main()
