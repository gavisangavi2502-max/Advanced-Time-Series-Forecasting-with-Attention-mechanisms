import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import os

def load_csv_series(path, target_cols=None):
    df = pd.read_csv(path, parse_dates=['timestamp'])
    if target_cols is None:
        target_cols = [c for c in df.columns if c!='timestamp']
    return df, target_cols

def create_windows(values, input_len, output_len):
    # values: numpy array shape (T, features)
    T = values.shape[0]
    X, Y = [], []
    for i in range(T - input_len - output_len + 1):
        X.append(values[i:i+input_len])
        Y.append(values[i+input_len:i+input_len+output_len])
    return np.array(X), np.array(Y)

def train_test_split_series(values, val_frac=0.1, test_frac=0.1):
    T = values.shape[0]
    test_n = int(T * test_frac)
    val_n = int(T * val_frac)
    train = values[:T - val_n - test_n]
    val = values[T - val_n - test_n:T - test_n]
    test = values[T - test_n:]
    return train, val, test

def plot_forecast(ts, input_idx, preds, targets=None, out_path=None, series_idx=0):
    plt.figure(figsize=(10,4))
    # plot observed
    plt.plot(range(len(ts)), ts[:, series_idx], label='series')
    # input window
    inp_start = input_idx
    inp_end = input_idx + preds.shape[0]
    plt.plot(range(inp_start, inp_end), preds[:, series_idx], linestyle='--', label='predicted')
    if targets is not None:
        plt.plot(range(inp_end, inp_end + targets.shape[0]), targets[:, series_idx], label='true future')
    plt.legend()
    if out_path:
        os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
        plt.savefig(out_path)
    else:
        plt.show()
