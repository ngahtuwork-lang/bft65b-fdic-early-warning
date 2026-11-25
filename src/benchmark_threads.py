"""Compare feature engines and thread budgets in fresh worker processes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import pandas as pd

from supervision_benchmark import assert_parity


def run(work, output):
    variants = [('Pandas', 1), ('Polars', 1), ('Polars', 4)]
    worker = Path(__file__).with_name('supervision_benchmark.py')
    trials = []
    with TemporaryDirectory(dir=output.parent) as folder:
        for trial in range(3):
            paths = []
            for engine, threads in variants[trial:] + variants[:trial]:
                path = Path(folder) / f'{engine}-{threads}.parquet'
                env = os.environ.copy()
                env.update({key: str(threads) for key in [
                    'POLARS_MAX_THREADS', 'ARROW_NUM_THREADS', 'OMP_NUM_THREADS',
                    'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']})
                stdout = subprocess.check_output(
                    [sys.executable, str(worker), engine, str(work), '20250630', str(path)],
                    env=env, encoding='utf8',
                )
                trials.append(dict(engine=engine, threads=threads, trial=trial + 1,
                                   **json.loads(stdout)))
                paths.append(path)
            for path in paths[1:]:
                assert_parity(paths[0], path)
    pd.DataFrame(trials).to_csv(output, index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.work, args.output)
