"""Check the published result files and cohort accounting without extra packages."""
import csv
import hashlib
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / 'results'


def read(name):
    with (BASE / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def check():
    lines = (BASE / 'SHA256SUMS').read_text().splitlines()
    for line in lines:
        digest, name = line.split('  ', 1)
        path = BASE / name
        if not path.resolve().is_relative_to(BASE) or path.is_symlink():
            raise ValueError('Unexpected reference path.')
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('Checksum mismatch for ' + name)

    cohort = read('cohort/cohort.csv')
    sizes = read('cohort/resolution.csv')
    if [r['split'] for r in cohort] != ['train', 'validation', 'test', 'total']:
        raise ValueError('Unexpected partitions.')
    for row, size in zip(cohort, sizes, strict=True):
        c = {k: int(v) for k, v in row.items() if k != 'split'}
        if not (row['split'] == size['split'] and c['images'] == 2*c['patients'] == int(size['images'])
                and c['normal'] == c['N'] and c['two'] + c['three'] == c['multi']
                and c['N'] + c['one'] + c['multi'] == c['patients']
                and sum(c[k] for k in 'DGCAHMO') == c['one'] + 2*c['two'] + 3*c['three']):
            raise ValueError('Invalid cohort counts.')
    for key in cohort[0]:
        if key != 'split' and sum(int(r[key]) for r in cohort[:3]) != int(cohort[-1][key]):
            raise ValueError('Inconsistent cohort totals for ' + key)
    for r in read('source/primary/classes.csv'):
        g = cohort[1 if r['split'] == 'val' else 2]
        if int(r['n']) != int(g[r['label']]):
            raise ValueError('Inconsistent label count in class metrics.')
    print(f'OK: {len(lines)} result files, cohort counts and per-class denominators.')


if __name__ == '__main__':
    check()
