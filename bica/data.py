"""Use patient labels and two filenames only. No keyword columns are required."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluation import LABELS


def load_data(csv, split_file):
    split = json.loads(Path(split_file).read_text())
    df = pd.read_csv(csv,encoding='gb18030', usecols=['ID','Left-Fundus','Right-Fundus',*LABELS]).dropna(subset=['ID','Left-Fundus','Right-Fundus'])
    names = df[['Left-Fundus','Right-Fundus']].to_numpy().ravel()
    if len(set(names)) != len(names) or any(Path(name).name != name for name in names):
        raise ValueError('Image references must be unique filenames.')
    df = df.copy()
    df.ID = df.ID.astype(int)
    df = df.set_index('ID',verify_integrity=True)
    ids = [i for part in ('train','val','test') for i in split[part+'_ids']]
    if len(ids)!=len(set(ids)) or set(ids)!=set(df.index):
        raise ValueError('Patient split missing, duplicated or incompatible with CSV')
    y = df[LABELS].values
    if not np.isin(y,[0,1]).all() or not np.array_equal(y[:,0],~y[:,1:].any(1)):
        raise ValueError('Expected binary labels with N iff no disease')
    parts={}
    for part in ['train','val','test']:
        cols=['Left-Fundus','Right-Fundus',*LABELS]
        parts[part] = df.loc[split[part+'_ids'],cols].copy()
    return parts
