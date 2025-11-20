"""Simple synthetic multivariate time series generator.

Produces a CSV with columns: timestamp, series_0, series_1, ...
Each series is a sum of sinusoids + trend + noise, with different periods and phases.
"""
import numpy as np
import pandas as pd
import argparse
from datetime import datetime, timedelta
import os

def generate(n_series=3, n_steps=2000, freq_minutes=60, seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps)
    data = {}
    for i in range(n_series):
        period = rng.integers(6, 200)  # different periodicities
        phase = rng.random() * 2*np.pi
        amplitude = rng.uniform(0.5, 3.0)
        trend = 0.0005 * (i+1) * t
        seasonal = amplitude * np.sin(2*np.pi*t/period + phase)
        noise = rng.normal(scale=0.5, size=n_steps)
        data[f'series_{i}'] = seasonal + trend + noise
    start = datetime(2020,1,1)
    timestamps = [start + timedelta(minutes=freq_minutes*i) for i in range(n_steps)]
    df = pd.DataFrame({'timestamp': timestamps})
    for k,v in data.items():
        df[k] = v
    return df

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='data/synthetic.csv')
    parser.add_argument('--n_series', type=int, default=3)
    parser.add_argument('--n_steps', type=int, default=2000)
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    df = generate(n_series=args.n_series, n_steps=args.n_steps)
    df.to_csv(args.out, index=False)
    print(f"Saved synthetic data to {args.out}")
