"""Rebuild the paper tables and plots from the shareable aggregate inputs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results' / 'source'
INPUTS = {
    'primary': ('baseline_8models_tables.zip', 'all_metrics.csv classes.csv epochs.csv paired_mAP.csv '
                'protocol.json settings.csv test_logit.csv test_single_mean_sd.csv training.csv'),
    'internal': ('internal_v6_tables.zip', 'control_means.csv labels.csv paired.csv protocol.json summary.csv test_controls.csv'),
    'secondary': ('secondary_8models.zip', 'notes.txt paired_counts.csv secondary_intervals.csv'),
}


def rebuild(source, out):
    if not __debug__ or os.getenv('PYTHONOPTIMIZE'):
        raise RuntimeError('Keep Python assertions enabled for the audits.')
    import pandas as pd
    with TemporaryDirectory() as temp:
        # The original audit programs take ZIP files. Track readable CSVs in Git.
        paths = {}
        for key, (name, files) in INPUTS.items():
            paths[key] = Path(temp) / name
            with ZipFile(paths[key], 'x') as z:
                for file in files.split():
                    z.writestr(ZipInfo(file), (source / key / file).read_bytes())

        env = dict(os.environ, XDG_CACHE_HOME=temp, MPLCONFIGDIR=temp, MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1')
        subprocess.run([sys.executable, ROOT / 'analysis/review8.py', paths['primary'],
                        '--previous', paths['internal'], '--out', out / 'primary'], env=env, check=True)
        subprocess.run([sys.executable, ROOT / 'analysis/audit.py', paths['primary'],
                        paths['secondary'], '--out', out / 'paired'], env=env, check=True)

    # Compare all derived numeric tables, allowing for floating point round-off.
    count = 0
    for sub in ['primary', 'paired']:
        for ref in sorted((ROOT / 'results' / sub).glob('*.csv')):
            actual = out / sub / ref.name
            pd.testing.assert_frame_equal(pd.read_csv(actual), pd.read_csv(ref),
                                          rtol=1e-9, atol=1e-10, check_dtype=False)
            count += 1
    if count != 15:
        raise RuntimeError('Expected all 15 published reference CSVs.')
    print(f'Checked {count} derived CSVs against the published results. Output: {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'runs' / 'rebuilt')
    args = parser.parse_args()
    if (ROOT / 'results') in [args.out.resolve(), *args.out.resolve().parents]:
        parser.error('Use a separate output folder to preserve the released tables.')
    rebuild(SOURCE, args.out)
