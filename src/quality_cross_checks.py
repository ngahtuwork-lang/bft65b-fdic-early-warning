"""Audit raw bank-quarter values and interior reporting gaps."""
import argparse
from pathlib import Path

import polars as pl


def audit(raw):
    columns = ['CERT', 'REPDTE', 'BRO', 'DEP', 'NCLNLS', 'LNLSGR']
    files = sorted((raw / 'financials').glob('REPDTE=*.parquet'))
    reports = pl.concat([
        pl.scan_parquet(path).select(
            pl.col('CERT').cast(pl.Int64), pl.col('REPDTE').cast(pl.String),
            pl.col(columns[2:]).cast(pl.Float64),
        )
        for path in files
    ]).collect()
    records = []
    for left, right in [('BRO', 'DEP'), ('NCLNLS', 'LNLSGR')]:
        usable = reports.filter(
            pl.col(left).is_finite() & pl.col(right).is_finite() &
            (pl.col(left) >= 0) & (pl.col(right) > 0)
        )
        records.append(dict(check=f'{left} > {right}', assessed=usable.height,
                            excluded=reports.height - usable.height,
                            flagged=usable.filter(pl.col(left) > pl.col(right)).height))
    quarters = reports.select('CERT', 'REPDTE').unique().with_columns(
        pl.col('REPDTE').str.to_date('%Y%m%d').alias('date')
    ).with_columns(
        (pl.col('date').dt.year() * 4 + pl.col('date').dt.quarter()).alias('quarter')
    ).group_by('CERT').agg(pl.col('quarter').sort().diff().max().alias('max_gap'))
    histories = quarters.filter(pl.col('max_gap').is_not_null())
    records.append(dict(check='Banks with an interior report gap', assessed=histories.height,
                        excluded=quarters.height - histories.height,
                        flagged=histories.filter(pl.col('max_gap') > 1).height))
    return pl.DataFrame(records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    audit(args.raw).write_csv(args.output)
