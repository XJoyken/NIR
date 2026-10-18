from gensim.models import FastText
import pandas as pd
from pathlib import Path

dataset = pd.read_csv(Path(__file__).parent.parent / 'fine-tuning' / 'model' / 'unl_pred.csv')
dataset.head()