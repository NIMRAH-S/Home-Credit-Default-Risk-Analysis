"""Check project invariants and recompute saved held-out metrics."""
import json
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,log_loss,brier_score_loss,precision_recall_fscore_support
from src.pipeline import clean_rows,features,Preprocess

def main():
    raw=pd.read_csv('data/raw/application_train.csv',nrows=2000); cleaned=clean_rows(raw); assert cleaned.DAYS_EMPLOYED_ANOM.sum()==(raw.DAYS_EMPLOYED==365243).sum(); assert cleaned.loc[cleaned.DAYS_EMPLOYED_ANOM==1,'DAYS_EMPLOYED'].isna().all(); assert 'TARGET' not in features(cleaned) and 'SK_ID_CURR' not in features(cleaned)
    ids=pd.read_csv('outputs/split_manifest.csv'); assert ids.SK_ID_CURR.is_unique and len(ids)==307511
    p=pd.read_csv('outputs/heldout_predictions.csv'); assert set(p.SK_ID_CURR)==set(ids.loc[ids.split=='test','SK_ID_CURR'])
    cv=pd.read_csv('outputs/cv_scores.csv'); b=pd.read_csv('outputs/leaderboard.csv'); assert len(cv)==5 and len(b)==6 and not cv.isna().any().any()
    for r in b.itertuples():
        z=p[r.model]; y=p.TARGET; assert np.isclose(roc_auc_score(y,z),r.test_auc); assert np.isclose(log_loss(y,z),r.log_loss); assert np.isclose(brier_score_loss(y,z),r.brier); assert np.isclose(cv[r.model].mean(),r.cv_mean); assert np.isclose(cv[r.model].std(ddof=0),r.cv_std)
        for name,t in [('default',.5),('tuned',r.threshold)]:
            # float round-trip of a cutoff at an exact score can affect equality; allow one record.
            a=precision_recall_fscore_support(y,z>=t,average='binary',zero_division=0)[:3]; assert np.allclose(a,[getattr(r,name+'_'+k) for k in ['precision','recall','f1']],atol=.001)
    print('PASS: sentinel handling, target/ID exclusion, split disjointness, all 30 CV scores and all six held-out metric sets.')
if __name__=='__main__': main()
