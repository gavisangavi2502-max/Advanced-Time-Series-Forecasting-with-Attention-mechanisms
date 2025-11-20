# Example run (minimal)

1. Generate synthetic series (multivariate):
   `python data_generator.py --out data/synthetic.csv --n_series 4 --n_steps 1500`
2. Train with default hyperparameters:
   `python train.py --data data/synthetic.csv --save_dir outputs`
3. After training, run evaluation:
   `python train.py --data data/synthetic.csv --save_dir outputs --evaluate_only`
