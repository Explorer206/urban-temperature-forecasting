"""Plot the measured example backtest results, not mock data."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
metrics=pd.read_csv(ROOT/"results/clean/metrics.csv")
p=pd.read_csv(ROOT/"results/clean/predictions.csv",parse_dates=["time"])
last=p[p.fold.eq(p.fold.max())]
wide=last.pivot(index="time",columns="model",values="prediction")
wide["Actual"]=last.drop_duplicates("time").set_index("time").actual
fig,axes=plt.subplots(2,1,figsize=(11,8),layout="constrained")
metrics.set_index("model")[["MAE","RMSE"]].plot.bar(ax=axes[0],rot=0,color=["#3184a0","#e6ab55"])
axes[0].set(title="Rolling-origin evaluation: 3 × 24 hours",ylabel="Error (°C)",xlabel="")
axes[0].grid(axis="y",alpha=.2)
for i,series in enumerate(["Actual","Naive","Seasonal Naive","ARMA","SARIMA"]):
    axes[1].plot(wide.index,wide[series],label=series,linewidth=2.7 if series=="Actual" else 1.4,color=["#1d2939","#aab0b8","#d69445","#8d75b6","#278a78"][i])
axes[1].set(title="Final held-out window — 29 August 2025",ylabel="Temperature (°C)",xlabel="Time")
axes[1].legend(ncol=3,loc="best")
axes[1].grid(alpha=.2)
fig.suptitle("Synthetic Urban 01 | simulated observations",fontsize=15,fontweight="bold")
(ROOT/"figures").mkdir(exist_ok=True)
fig.savefig(ROOT/"figures/model_evaluation.png",dpi=160)
plt.close(fig)
