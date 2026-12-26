"""Recreate the locked patient split locally. Only cohort-level counts are shareable."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
LABELS = list('NDGCAHMO')
EYES = ['Left-Fundus', 'Right-Fundus']
SPLITS = ['train', 'val', 'test']
EXPECTED_SPLIT = '692faed5a909d7e363dd0a7410a306344488946b9dc2797ef7db8932baa1bf2f'
EXPECTED_LABELS = 'f661dcc9877c7c2335b388a6bc487ed629c8296035e7ca428bd247c57be97a22'


def recreate(frame):
    def partition(y, fraction, seed):
        obj = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
        return next(obj.split(np.zeros(len(y)), y))

    y = frame[LABELS].to_numpy('float32')
    dev, test = partition(y, 0.15, 42)
    train, val = partition(y[dev], 0.15 / (0.70 + 0.15), 43)
    ids = [frame.index[i].tolist() for i in (dev[train], dev[val], test)]
    flat = sum(ids, [])
    digest = sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()
    if digest != EXPECTED_SPLIT or len(flat) != len(set(flat)) or set(flat) != set(frame.index):
        raise ValueError('Split mismatch. Keep original CSV order and use the specified package versions.')
    return dict(zip(SPLITS, ids))


def load(root):
    table = root / 'Traning_Dataset.csv'  # Original spelling.
    images = root / 'Training_Dataset'
    data = pd.read_csv(table, encoding='gb18030', dtype=str, keep_default_na=False,
                       skip_blank_lines=False)
    empty = (data == '').all(axis=1)
    frame = data.loc[~empty, ['ID', *EYES, *LABELS]].copy()
    if (frame == '').any().any() or not frame[LABELS].isin(['0', '1']).all().all():
        raise ValueError('Incomplete rows or invalid binary labels.')
    frame = frame.astype({k: int for k in ['ID', *LABELS]})
    if not frame.ID.is_unique:
        raise ValueError('Duplicate patient identifiers.')
    frame = frame.set_index('ID')
    if not np.array_equal(frame.N.to_numpy(), ~frame[LABELS[1:]].to_numpy().any(axis=1)):
        raise ValueError('Expected N if and only if all disease labels are negative.')
    label_text = frame[LABELS].sort_index().to_csv(lineterminator='\n')
    if sha256(label_text.encode()).hexdigest() != EXPECTED_LABELS:
        raise ValueError('Patient-label matrix differs from the experimental cohort.')
    names = frame[EYES].to_numpy().ravel().tolist()
    if len(set(names)) != len(names) or any(Path(n).name != n for n in names):
        raise ValueError('Repeated or invalid image filenames.')
    if any(not (images / n).is_file() for n in names):
        raise ValueError('At least one referenced image is absent.')
    return frame, int(empty.sum()), images


def image_info(path):
    raw = path.read_bytes()
    with Image.open(BytesIO(raw)) as im:
        if im.format != 'JPEG':
            raise ValueError('Unexpected image format.')
        # Compare the original dimensions and exact RGB bytes before augmentation.
        rgb = sha256(im.convert('RGB').tobytes()).digest()
        return im.size, sha256(raw).digest(), (im.size, rgb)


def summarize(frame, groups, images, empty, workers, pixels):
    rows, all_info, resolutions = [], [], []
    for split, ids in [*groups.items(), ('total', frame.index)]:
        f = frame.loc[ids]
        n = len(f)
        counts = Counter(f[LABELS[1:]].sum(axis=1))
        row = dict(split='validation' if split == 'val' else split, patients=n, images=n * 2,
                   normal=counts[0], one=counts[1], two=counts[2], three=counts[3],
                   multi=n-counts[0]-counts[1], **f[LABELS].sum().to_dict())
        if sum(counts[j] for j in range(4)) != n:
            raise ValueError('Unexpected label cardinality.')
        rows.append(row)
        if not pixels:
            continue
        if split == 'total':
            info = all_info
        else:
            print('Checking JPEG files and RGB content:', split, flush=True)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                info = list(pool.map(image_info, (images / name for name in f[EYES].to_numpy().ravel())))
            all_info.extend(info)
        sizes = [r[0] for r in info]
        widths, heights = zip(*sizes)
        fmt = lambda s: f'{s[0]}x{s[1]}'
        area = lambda s: s[0] * s[1]
        resolutions.append(dict(split=row['split'], images=len(info), distinct_sizes=len(set(sizes)),
            min_width=min(widths), max_width=max(widths), min_height=min(heights), max_height=max(heights),
            smallest_by_area=fmt(min(sizes, key=area)), largest_by_area=fmt(max(sizes, key=area)),
            repeated_files=len(info)-len({r[1] for r in info}),
            repeated_rgb=len(info)-len({r[2] for r in info})))
    meta = dict(csv_records=len(frame)+empty, empty_records=empty, distinct_patient_ids=len(frame),
                distinct_referenced_files=int(frame[EYES].size),
                split_seed=42, second_stage_seed=43, target_fractions=[.70, .15, .15],
                input_pixels_per_eye=[384, 384], labels=LABELS)
    return pd.DataFrame(rows), pd.DataFrame(resolutions), meta


def prepare(root, work, workers=4, pixels=True):
    if workers < 1:
        raise ValueError('workers must be positive.')
    frame, empty, images = load(root)
    parts = recreate(frame)
    table, sizes, meta = summarize(frame, parts, images, empty, workers, pixels)
    out = work / 'cohort'
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / 'cohort.csv', index=False)
    (out / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    if pixels:
        sizes.to_csv(out / 'resolution.csv', index=False)
        if sizes.iloc[-1].repeated_files or sizes.iloc[-1].repeated_rgb:
            raise ValueError('Repeated image content detected. Inspect the private data before proceeding.')
    refs = ROOT / 'results' / 'cohort'
    for name, df in [('cohort.csv', table), ('resolution.csv', sizes)]:
        if not df.empty and (refs / name).is_file():
            pd.testing.assert_frame_equal(pd.read_csv(refs / name), df)
    split = dict(seed=42, **{k + '_ids': v for k, v in parts.items()})
    dest = work / 'split_seed_42.json'
    if dest.exists():
        if json.loads(dest.read_text()) != split:
            raise ValueError('Existing split differs. Choose a new private working directory.')
    else:
        with dest.open('x') as f:
            json.dump(split, f)
    print(table.to_string(index=False))
    if pixels:
        print(sizes.to_string(index=False))
    print('Locked split confirmed. Keep the entire working directory private.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=os.getenv('BICA_DATA', ROOT / 'data'))
    p.add_argument('--work', type=Path, default=os.getenv('BICA_WORK', ROOT / 'runs'))
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--skip-pixels', action='store_true', help='Only verify labels, split and image paths.')
    args = p.parse_args()
    os.umask(0o077)
    prepare(args.data.expanduser(), args.work.expanduser(), args.workers, not args.skip_pixels)
