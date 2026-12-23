"""Rank 90-day departures with features available at the client snapshot."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

CATS = 'city sector legal_form company_size contract_type service_package'.split()
NUM = ('annual_revenue_mad employee_count tenure_months monthly_fee_mad late_payments_6m '
       'outstanding_balance_mad complaints_6m accounting_errors_6m late_document_submissions_6m '
       'avg_response_hours_6m satisfaction_score client_contacts_6m monthly_document_count '
       'fee_increase_pct_12m revenue_growth_pct_yoy days_since_last_contact uses_client_portal '
       'months_until_renewal').split()
FEATURES = NUM + CATS
TARGET = 'churn_90d'

def prepare(raw):
    d = raw.copy()
    d['snapshot_date'] = pd.to_datetime(d.snapshot_date, errors='raise')
    for c in NUM + [TARGET]:
        d[c] = pd.to_numeric(d[c], errors='coerce').astype(float)
    d = d.dropna(subset=['avg_response_hours_6m']).sort_values(['snapshot_date','client_id']).reset_index(drop=True)
    if len(d) != d.client_id.nunique() or d.snapshot_date.isna().any() or not d[TARGET].isin([0,1]).all():
        raise ValueError('Expected one dated snapshot per client and complete binary labels')
    for c in CATS:
        d[c] = d[c].fillna('Unknown').astype(str)
    return d

def fit(name, data):
    prep = ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), NUM),
        ('cat', OneHotEncoder(handle_unknown='ignore'), CATS)])
    models = {
        'logistic': LogisticRegression(max_iter=1500, C=0.3, random_state=42),
        'forest': RandomForestClassifier(n_estimators=200, min_samples_leaf=8, random_state=42, n_jobs=2)}
    return make_pipeline(prep, models[name]).fit(data[FEATURES], data[TARGET].astype(int))

def evaluate(data, prob):
    y = data[TARGET].to_numpy(dtype=int)
    k = int(np.ceil(len(data)*.10))
    hits = int(y[np.argsort(-prob,kind='stable')[:k]].sum())
    return dict(n=len(y), departures=int(y.sum()), prevalence=float(y.mean()),
                average_precision=float(average_precision_score(y,prob)),
                roc_auc=float(roc_auc_score(y,prob)), brier=float(brier_score_loss(y,prob)),
                reviewed=k, found=hits, precision_at_10pct=hits/k,
                recall_at_10pct=hits/int(y.sum()), lift_at_10pct=float((hits/k)/y.mean()))

def run(raw):
    data = prepare(raw)
    dt = data.snapshot_date
    train = data[dt < '2025-01-01']
    valid = data[(dt >= '2025-04-01') & (dt < '2025-10-01')]
    refit = data[dt < '2025-10-01']
    test = data[(dt >= '2026-01-01') & (dt < '2026-08-01')]
    for earlier, later in [(train,valid),(refit,test)]:
        assert earlier.snapshot_date.max()+pd.Timedelta(days=90) < later.snapshot_date.min()
        assert earlier[TARGET].nunique()==later[TARGET].nunique()==2
    validation = {}
    for name in ['logistic','forest']:
        candidate = fit(name, train)
        validation[name] = evaluate(valid, candidate.predict_proba(valid[FEATURES])[:,1])
    best = max(validation, key=lambda name:validation[name]['average_precision'])
    model = fit(best,refit)
    prob = model.predict_proba(test[FEATURES])[:,1]
    results = dict(selected=best, sklearn_version=sklearn.__version__, rows=len(data),
                   train_rows=len(train), refit_rows=len(refit), validation=validation,
                   test=evaluate(test, prob))
    scores = test[['client_id','snapshot_date']].copy()
    scores['risk_score'] = prob
    scores['observed_churn_90d'] = test[TARGET].astype(int)
    scores = scores.sort_values('risk_score',ascending=False,kind='stable').reset_index(drop=True)
    scores['review_top_decile'] = scores.index < results['test']['reviewed']
    return model,results,scores

if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    raw = pd.read_csv(root/'data/fiduciary_churn.csv')
    model,results,scores = run(raw)
    out = root/'results'
    out.mkdir(exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(results,indent=2))
    scores.to_csv(out/'historical_scores.csv',index=False)
    print(json.dumps(results,indent=2))
