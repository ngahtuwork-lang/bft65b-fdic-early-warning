"""Development fold boundaries and financial feature definitions."""

UP_FOLDS = (
    ('19851231', '19870331', '19881231'),
    ('19881231', '19900331', '19931231'),
    ('19951231', '19970331', '20001231'),
    ('20001231', '20020331', '20051231'),
)
UP_CORE = 'log_assets capital deposits liquidity loans noncurrent reserves roa growth_assets growth_deposits'.split()
UP_RAW = {
    'brokered_share': ('BRO', 'DEP'),
    'domestic_deposit_share': ('DEPDOM', 'DEP'),
    'securities_to_assets': ('SC', 'ASSET'),
    'cash_to_assets': ('CHBAL', 'ASSET'),
    'net_loans_to_assets': ('LNLSNET', 'ASSET'),
    'real_estate_share': ('LNRE', 'LNLSGR'),
    'commercial_loan_share': ('LNCI', 'LNLSGR'),
    'consumer_loan_share': ('LNCON', 'LNLSGR'),
    'repossessed_to_assets': ('ORE', 'ASSET'),
    'past_due_30_89_to_assets': ('P3ASSET', 'ASSET'),
    'past_due_90_to_assets': ('P9ASSET', 'ASSET'),
    'nonaccrual_to_assets': ('NAASSET', 'ASSET'),
}
UP_LEVELS = {'nim': 'NIMY', 'tier1_leverage': 'RBC1AAJ', 'total_risk_capital': 'RBCRWAJ'}
UP_LAGS = ['capital', 'liquidity', 'noncurrent', 'roa', 'log_assets', 'brokered_share', 'nim']
UP_EXPANDED = [*UP_CORE, *UP_RAW, *UP_LEVELS, 'capital_brokered_interaction',
               *[f'{name}_change_{q}q' for q in (1, 4) for name in UP_LAGS]]
