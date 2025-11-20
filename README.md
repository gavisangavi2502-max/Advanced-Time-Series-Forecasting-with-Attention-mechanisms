# Advanced Time Series Forecasting — Attention-based Models

This project contains a complete starter package for building, training, and evaluating
attention-based time series forecasting models (Transformer-style) in PyTorch.

## Contents
- `data_generator.py` — creates synthetic multivariate time series data for experiments.
- `model.py` — Transformer encoder-decoder forecasting model (PyTorch).
- `train.py` — training & evaluation loop with checkpoints and plots.
- `utils.py` — helper functions (data loaders, metrics, plotting).
- `requirements.txt` — Python package requirements.
- `EXAMPLE_RUN.md` — step-by-step instructions to run experiments.
- `notebook_example.py` — runnable script with an end-to-end example (data -> train -> eval).
- `LICENSE` — MIT license.

## Quick start (local)
1. Create a virtual environment and install requirements:
   ```
   python -m venv venv
   source venv/bin/activate   # or venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```
2. Generate data:
   ```
   python data_generator.py --out data/synthetic.csv --n_series 3 --n_steps 2000
   ```
3. Train model:
   ```
   python train.py --data data/synthetic.csv --save_dir outputs
   ```
4. Check `outputs` for model checkpoints and evaluation plots.

## Project goals
- Provide a compact, readable Transformer-style forecasting pipeline.
- Be easy to adapt to real datasets (electricity, traffic, retail).
- Include metrics (MAE, RMSE) and visualization utilities.

## Notes
- This package is designed to be a starting point. For production use, consider:
  - using larger datasets, hyperparameter search, advanced schedulers, mixed precision.
  - investigating Temporal Fusion Transformer, Informer, Autoformer, or N-BEATS approaches.
