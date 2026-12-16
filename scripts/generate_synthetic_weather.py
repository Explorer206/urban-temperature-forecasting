"""Generate fictional station readings and deliberately corrupted copies."""
from pathlib import Path
import numpy as np
import pandas as pd

def generate(seed=42):
    rng = np.random.default_rng(seed)
    time = pd.date_range('2025-06-01 00:15', periods=90*48, freq='30min')
    n = len(time)
    day = np.arange(n)/48
    hour = time.hour.to_numpy() + time.minute.to_numpy()/60
    def ar_noise(scale, phi):
        x = np.zeros(n)
        for i in range(1,n):
            x[i] = phi*x[i-1] + rng.normal(0,scale)
        return x
    weather = ar_noise(.23,.98)
    heat = 5*np.exp(-((day-35)/4)**2) + 4*np.exp(-((day-72)/5)**2)
    base = 20 + 2*np.sin(2*np.pi*(day-12)/180) + heat + weather
    frames=[]
    for i in range(12):
        zone = i//4
        angle = 2*np.pi*(i%4)/4 + zone*.45
        radius = [.008,.025,.048][zone]
        lat = 49.891 + radius*np.sin(angle)
        lon = 10.886 + radius*1.5*np.cos(angle)
        daily = np.cos(2*np.pi*(hour-15)/24)
        temp = base + [1.8,.7,0][zone] + [4.6,5.5,6.2][zone]*daily + rng.normal(0,.35) + ar_noise(.22,.85)
        humidity = np.clip(76-2.5*(temp-15)+ar_noise(1.3,.85),25,100)
        frame=pd.DataFrame({'p_id':i+1,'time':time.strftime('%d.%m.%Y %H:%M'),'station':f'Synthetic { ["Urban","Suburban","Rural"][zone] } {i%4+1:02d}','ta':temp.round(1),'lon':round(lon,6),'lat':round(lat,6),'lcz':['2','6','D'][zone],'humidity':humidity.round(1)})
        frames.append(frame)
    return pd.concat(frames,ignore_index=True)

def corrupt(clean):
    rng=np.random.default_rng(43)
    dirty=clean.copy()
    missing=rng.choice(dirty.index, size=259, replace=False)
    dirty.loc[missing,'ta']=np.nan
    remaining=dirty.index.difference(missing)
    spikes=rng.choice(remaining,size=36,replace=False)
    dirty.loc[spikes,'ta']=(dirty.loc[spikes,'ta']+rng.choice([-9,9],size=36)).round(1)
    gaps=rng.choice(dirty.index.difference(np.r_[missing,spikes]),size=120,replace=False)
    dirty=dirty.drop(gaps)
    return pd.concat([dirty,dirty.sample(24,random_state=42)]).sort_values(['p_id','time'],key=lambda s: pd.to_datetime(s,format='%d.%m.%Y %H:%M') if s.name=='time' else s,kind='stable')

if __name__ == '__main__':
    dest=Path(__file__).resolve().parents[1]/"data"
    dest.mkdir(exist_ok=True)
    clean=generate()
    clean.to_csv(dest/'synthetic_weather.csv',sep=';',index=False)
    corrupt(clean).to_csv(dest/'synthetic_weather_quality.csv',sep=';',index=False)
