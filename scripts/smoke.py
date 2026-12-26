"""End-to-end synthetic CPU test. Temporary inputs and outputs are discarded."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import subprocess
import sys

import numpy as np
import pandas as pd
from PIL import Image


def smoke(work):
    runner = Path(__file__).resolve().parents[1] / 'bica' / 'run.py'
    meta = work / 'synthetic.csv'
    labels = list('NDGCAHMO')
    rng = np.random.default_rng(17)
    splits = {}
    with meta.open('w', newline='') as f:
        rows = csv.writer(f)
        rows.writerow(['ID', 'Left-Fundus', 'Right-Fundus', *labels])
        for j, part in enumerate(['train', 'val', 'test']):
            ids = list(range(j * 9, (j + 1) * 9))
            splits[part + '_ids'] = ids
            for k, index in enumerate(ids):
                files = [f'synthetic_{index}_{eye}.png' for eye in 'LR']
                for name in files:
                    pixels = rng.integers(0, 256, size=(50, 70, 3), dtype='uint8')
                    Image.fromarray(pixels).save(work / name)
                y = np.eye(8, dtype='int64')[k] if k < 8 else [0,1,0,1,0,0,0,0]
                rows.writerow([index, *files, *y])
    split = work / 'split.json'
    split.write_text(json.dumps(splits))
    base = [sys.executable, str(runner), '--csv', str(meta), '--images', str(work), '--device', 'cpu',
            '--split', str(split), '--workers', '0', '--batch', '3', '--seeds', '42']
    train, test = work / 'train', work / 'infer'
    subprocess.run([*base, '--out', str(train), '--backbone', 'debug', '--epochs', '1', '--freeze', '0'],
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run([*base, '--out', str(test), '--source', str(train), '--test', '--robust'],
                   check=True, stdout=subprocess.DEVNULL)
    val = 'seed_42/val_predictions.csv'
    pd.testing.assert_frame_equal(pd.read_csv(train / val), pd.read_csv(test / val))
    for part in ['test', 'val_blur_left', 'val_mask_right']:
        f = pd.read_csv(test / 'seed_42' / (part + '_predictions.csv'))
        assert len(f) == 9 and f.ID.is_unique
        p = f[['Prob_' + c for c in labels]].to_numpy()
        assert ((p >= 0) & (p <= 1)).all()
        q = f[['Constrained_' + c for c in labels]].to_numpy()
        assert np.array_equal(q[:, 0], ~q[:, 1:].any(1))
    print('PASS: CPU synthetic training, checkpoint reload, validation, testing and perturbations.')


if __name__ == '__main__':
    with TemporaryDirectory() as d:
        smoke(Path(d))
