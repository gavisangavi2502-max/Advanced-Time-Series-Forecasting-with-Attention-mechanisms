# End-to-end example script
# 1) generate data, 2) run training for 1 epoch, 3) evaluate
import os
from data_generator import generate
import pandas as pd
if __name__ == '__main__':
    os.makedirs('data', exist_ok=True)
    df = generate(n_series=3, n_steps=1000)
    df.to_csv('data/synthetic.csv', index=False)
    print('Data saved to data/synthetic.csv. Now run: python train.py --data data/synthetic.csv --epochs 1')
