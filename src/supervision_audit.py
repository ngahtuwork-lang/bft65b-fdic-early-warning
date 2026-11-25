"""Count the effect of data quality decisions on reports and failure events."""
import json

import numpy as np
import pandas as pd

from pipeline import NUM

KEYS = ['CERT', 'REPDTE']


def run_quality_audit(raw, work, output):
    output.mkdir(parents=True, exist_ok=True)
    clean = pd.read_parquet(work / 'financials.parquet', columns=KEYS)
    clean['report_on'] = pd.to_datetime(clean.REPDTE, format='%Y%m%d')
    events = pd.read_parquet(work / 'failure_events.parquet', columns=['CERT', 'failed_on'])
    failures = pd.read_parquet(raw / 'failures.parquet')
    failures['event_on'] = pd.to_datetime(failures.FAILDATE, format='%m/%d/%Y', errors='coerce')
    institutions = pd.read_parquet(raw / 'institutions.parquet')
    exits = pd.read_parquet(work / 'exits.parquet', columns=['CERT', 'exit_on'])
    data = clean.merge(events, on='CERT', how='left', validate='many_to_one')
    data = data.merge(exits, on='CERT', how='left', validate='many_to_one')
    data['label'] = (data.failed_on.gt(data.report_on)
                     & data.failed_on.le(data.report_on + pd.DateOffset(years=1)))
    data['metadata_present'] = data.CERT.isin(institutions.CERT)
    data['inactive_undated'] = data.CERT.isin(
        institutions.loc[institutions.ACTIVE.eq(0), 'CERT']) & data.exit_on.isna()
    failed = data.failed_on.le(data.report_on)
    exited = data.exit_on.lt(data.report_on)
    supervised = ~failed & ~exited & data.REPDTE.le('20250630')
    decision = data.report_on + pd.Timedelta(days=45)
    eligible = ~data.failed_on.le(decision) & ~data.exit_on.le(decision)
    masks = {
        'Financials sau chuẩn hóa kiểu và giá trị': np.ones(len(data), dtype=bool),
        'Sau khi loại báo cáo tại/sau ngày phá sản': ~failed,
        'Sau khi loại báo cáo sau ngày thoát': ~failed & ~exited,
        'Đủ thời gian quan sát nhãn 4 quý': supervised,
        'Đủ điều kiện xét cảnh báo tại ngày +45': supervised & eligible,
    }

    def counts(mask):
        group = data.loc[mask]
        positive = group.loc[group.label]
        return dict(reports=len(group), banks=group.CERT.nunique(),
                    positive_reports=len(positive), failure_events=positive.CERT.nunique())

    flow = pd.DataFrame([dict(stage=stage, **counts(mask)) for stage, mask in masks.items()])
    for metric in ('reports', 'banks', 'positive_reports', 'failure_events'):
        flow[f'change_{metric}'] = flow[metric].diff().fillna(0).astype(int)
    flow.to_csv(output / 'quality_flow.csv', index=False)
    panel = pd.read_parquet(work / 'bank_quarter_panel.parquet', columns=KEYS)
    features = pd.read_parquet(work / 'model_features.parquet', columns=KEYS + ['label'])
    assert len(panel) == flow.reports.iloc[2]
    assert len(features) == flow.reports.iloc[3]
    assert int(features.label.sum()) == flow.positive_reports.iloc[3]

    bounds = clean.groupby('CERT').report_on.agg(['min', 'max'])
    unmatched = events.loc[~events.CERT.isin(bounds.index)].copy()
    unmatched['reason'] = np.select(
        [unmatched.failed_on.lt(clean.report_on.min()), unmatched.failed_on.gt(clean.report_on.max())],
        ['Trước quý đầu tiên', 'Sau quý cuối cùng'], default='Trong phạm vi, không có CERT trong Financials')
    unmatched.to_csv(output / 'unmatched_failures_detail.csv', index=False)
    failure_counts = unmatched.groupby('reason').size().rename('events').reset_index()
    failure_counts.to_csv(output / 'unmatched_failures.csv', index=False)
    joins = pd.DataFrame([
        dict(rule='Không khớp Institutions · toàn kỳ', **counts(~data.metadata_present)),
        dict(rule='Không khớp Institutions · mẫu có nhãn', **counts(~data.metadata_present & supervised)),
        dict(rule='Inactive nhưng thiếu ngày thoát · toàn kỳ', **counts(data.inactive_undated)),
        dict(rule='Inactive nhưng thiếu ngày thoát · mẫu có nhãn', **counts(data.inactive_undated & supervised)),
        dict(rule='Tại/sau phá sản và sau ngày thoát', **counts(failed & exited)),
    ])
    joins.to_csv(output / 'join_rules.csv', index=False)
    (data.loc[~data.metadata_present].groupby('CERT')
     .agg(first=('REPDTE','min'), last=('REPDTE','max'), reports=('REPDTE','size'),
          positive=('label','sum')).reset_index().to_csv(output / 'unmatched_institutions_detail.csv', index=False))
    (failures.assign(has_cert=failures.CERT.notna(), has_date=failures.event_on.notna())
     .groupby(['RESTYPE', 'has_cert', 'has_date'], dropna=False).size().rename('rows')
     .reset_index().to_csv(output / 'event_raw_audit.csv', index=False))

    missing = pd.read_csv(work / 'evidence' / 'missing_by_quarter.csv', dtype={'REPDTE': str})
    columns = [c for c in NUM if c + '_null' in missing]
    table = []
    for field in columns:
        count = missing[field + '_null']
        first = missing.loc[count.lt(missing.rows), 'REPDTE']
        table.append(dict(field=field, missing=int(count.sum()), share=count.sum() / missing.rows.sum(),
                          all_missing_quarters=int(count.eq(missing.rows).sum()),
                          partially_missing_quarters=int((count.gt(0) & count.lt(missing.rows)).sum()),
                          first_observed=first.iloc[0] if len(first) else None))
    pd.DataFrame(table).sort_values('share', ascending=False).to_csv(output / 'missing_profile.csv', index=False)
    clean_quality = pd.read_parquet(work / 'financials.parquet', columns=KEYS + ['P3ASSET', 'EQ', 'ROA'])
    data = data.merge(clean_quality, on=KEYS, how='left', validate='one_to_one')
    data = data.merge(institutions[['CERT', 'BKCLASS']], on='CERT', how='left', validate='many_to_one')
    development = data.loc[supervised & data.REPDTE.le('20051231')].copy()
    development['decade'] = development.REPDTE.str[:3] + '0s'
    development['bank_class'] = development.BKCLASS.fillna('Không rõ')
    development['missing_p3asset'] = development.P3ASSET.isna()
    (development.groupby(['decade', 'bank_class']).missing_p3asset.agg(['size', 'sum', 'mean'])
     .reset_index().to_csv(output / 'p3asset_by_class.csv', index=False))
    scenarios = [
        ('Giả sử bỏ các dòng thiếu P3ASSET', development.P3ASSET.isna()),
        ('Giả sử bỏ các dòng vốn âm', development.EQ.lt(0)),
        ('Giả sử bỏ các dòng |ROA| > 20%', development.ROA.abs().gt(20)),
        ('Giả sử bỏ các CERT không khớp Institutions', ~development.metadata_present),
    ]
    impact = []
    for rule, dropped in scenarios:
        before = development.loc[development.label, 'CERT'].nunique()
        after = development.loc[~dropped & development.label, 'CERT'].nunique()
        impact.append(dict(rule=rule, reports_removed=int(dropped.sum()),
                           positive_reports_removed=int((dropped & development.label).sum()),
                           banks_lost=development.CERT.nunique() - development.loc[~dropped, 'CERT'].nunique(),
                           failure_events_lost=before - after))
    pd.DataFrame(impact).to_csv(output / 'quality_sensitivity.csv', index=False)
    audit = dict(raw_rows=len(clean), panel_rows=len(panel), supervised_rows=len(features),
                 operational_rows=int(flow.reports.iloc[4]), unlinked_events=len(unmatched),
                 p3asset_missing=int(missing.P3ASSET_null.sum()), p3asset_ratio=missing.P3ASSET_null.sum()/len(clean))
    (output / 'quality.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(f'Quality audit: {len(clean):,} reports, {len(features):,} supervised', flush=True)
    return audit
