from pathlib import Path
import pandas as pd
from gensim.models import FastText

dataset_path = Path(__file__).parent / 'gold-ds.csv' if (Path(__file__).parent / 'gold-ds.csv').exists() else Path(__file__).parent.parent / 'fine-tuning' / 'model' / 'unl_pred.csv'
dataset = pd.read_csv(dataset_path, sep='|', low_memory=False)
print(f"Loaded {len(dataset)} rows from {dataset_path.name}")
print(dataset.head(2))