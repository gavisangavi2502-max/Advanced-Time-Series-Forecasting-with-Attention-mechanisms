"""Training & evaluation script.

By default this script will:
- load CSV data (timestamp + series columns)
- standardize series by train set
- build windows and dataloaders
- instantiate model, optimizer, loss
- run training loop and save checkpoint
"""
import argparse
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from model import TimeSeriesTransformer
from utils import load_csv_series, create_windows, train_test_split_series
from sklearn.preprocessing import StandardScaler
from tqdm import trange

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/synthetic.csv')
    p.add_argument('--input_len', type=int, default=64)
    p.add_argument('--output_len', type=int, default=24)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--save_dir', default='outputs')
    p.add_argument('--evaluate_only', action='store_true')
    return p.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    df, cols = load_csv_series(args.data)
    values = df[cols].values.astype(float)

    train, val, test = train_test_split_series(values, val_frac=0.1, test_frac=0.1)
    scaler = StandardScaler()
    train_s = scaler.fit_transform(train)
    val_s = scaler.transform(val)
    test_s = scaler.transform(test)

    input_len = args.input_len
    output_len = args.output_len

    X_train, Y_train = create_windows(train_s, input_len, output_len)
    X_val, Y_val = create_windows(val_s, input_len, output_len)
    X_test, Y_test = create_windows(test_s, input_len, output_len)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TimeSeriesTransformer(input_size=len(cols)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.MSELoss()

    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(Y_train, dtype=torch.float32))
    val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(Y_val, dtype=torch.float32))
    test_ds = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(Y_test, dtype=torch.float32))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    if args.evaluate_only:
        ckpt_path = os.path.join(args.save_dir, 'model.pth')
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print('Loaded checkpoint and evaluating...')
        evaluate(model, test_ds, device)
        return

    best_val = float('inf')
    for epoch in range(args.epochs):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            # decoder input: teacher forcing with zeros shifted right by one
            decoder_input = torch.zeros_like(yb).to(device)
            yb = yb.to(device)
            preds = model(xb, decoder_input)
            loss = loss_fn(preds, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            train_losses.append(loss.item())
        val_loss = validate(model, val_loader, loss_fn, device)
        print(f"Epoch {epoch+1}/{args.epochs} train_loss={np.mean(train_losses):.6f} val_loss={val_loss:.6f}")
        # save best
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), os.path.join(args.save_dir, 'model.pth'))
    print('Training complete.')
    evaluate(model, test_ds, device)

def validate(model, loader, loss_fn, device):
    model.eval()
    losses = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            decoder_input = torch.zeros_like(yb).to(device)
            yb = yb.to(device)
            preds = model(xb, decoder_input)
            losses.append(loss_fn(preds, yb).item())
    return float(np.mean(losses))

def evaluate(model, test_ds, device):
    from torch.utils.data import DataLoader
    model.eval()
    loader = DataLoader(test_ds, batch_size=64, shuffle=False)
    preds_all, y_all = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            decoder_input = torch.zeros_like(yb).to(device)
            out = model(xb, decoder_input).cpu().numpy()
            preds_all.append(out)
            y_all.append(yb.numpy())
    preds_all = np.concatenate(preds_all, axis=0)
    y_all = np.concatenate(y_all, axis=0)
    # simple metrics
    mae = np.mean(np.abs(preds_all - y_all))
    rmse = np.sqrt(np.mean((preds_all - y_all)**2))
    print(f"Test MAE: {mae:.6f}, RMSE: {rmse:.6f}")
    # save small sample
    np.savez(os.path.join('outputs','sample_preds.npz'), preds=preds_all, y=y_all)
    return

if __name__ == '__main__':
    main()
