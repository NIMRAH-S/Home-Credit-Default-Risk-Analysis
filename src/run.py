"""Execute from project root: python -m src.run."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'; os.environ['MKL_NUM_THREADS']='2'
from pathlib import Path
import json, hashlib, gc
import numpy as np,pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency,mannwhitneyu
from sklearn.model_selection import train_test_split,StratifiedKFold
from sklearn.linear_model import LogisticRegression,LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score,roc_curve,precision_recall_curve,average_precision_score,precision_recall_fscore_support,log_loss,brier_score_loss,confusion_matrix
from lightgbm import LGBMClassifier
from joblib import dump
from src.pipeline import Preprocess,clean_rows,features
P=Path('outputs'); F=Path('reports/figures'); P.mkdir(exist_ok=True); F.mkdir(parents=True,exist_ok=True)
def fig(n): plt.tight_layout(); plt.savefig(F/(n+'.png'),dpi=140,bbox_inches='tight'); plt.close()
def js(n,d): (P/(n+'.json')).write_text(json.dumps(d,indent=2))
def log(*a): print(*a,flush=True)
def factory(n,C=1):
    if n=='Weak logistic': return LogisticRegression(C=100,solver='lbfgs',max_iter=200,tol=.001)
    if n=='Ridge logistic': return LogisticRegression(C=C,solver='lbfgs',max_iter=200,tol=.001)
    if n=='Lasso logistic': return LogisticRegression(C=.03,l1_ratio=1,solver='liblinear',max_iter=150,tol=.001,random_state=42)
    if n=='Decision tree': return DecisionTreeClassifier(max_depth=6,min_samples_leaf=100,class_weight='balanced',random_state=42)
    if n=='Random forest': return RandomForestClassifier(n_estimators=25,max_depth=10,min_samples_leaf=30,max_features='sqrt',n_jobs=2,random_state=42)
    return LGBMClassifier(n_estimators=80,num_leaves=31,learning_rate=.07,n_jobs=2,verbosity=-1,random_state=42)
def main():
    raw=pd.read_csv('data/raw/application_train.csv'); ext=pd.read_csv('data/raw/application_test.csv'); dd=pd.read_csv('data/raw/HomeCredit_columns_description.csv',encoding='latin1')
    assert raw.shape==(307511,122) and ext.shape==(48744,121); assert raw.SK_ID_CURR.is_unique and ext.SK_ID_CURR.is_unique and not set(raw.SK_ID_CURR)&set(ext.SK_ID_CURR); assert set(raw.TARGET)=={0,1} and set(raw.columns)-{'TARGET'}==set(ext.columns)
    ids=raw.SK_ID_CURR.to_numpy(); eid=ext.SK_ID_CURR.to_numpy(); y=raw.TARGET.to_numpy(); tr,rest=train_test_split(np.arange(len(raw)),test_size=.3,stratify=y,random_state=42); va,te=train_test_split(rest,test_size=.5,stratify=y[rest],random_state=42)
    split=np.full(len(raw),'train',dtype=object); split[va]='validation'; split[te]='test'; pd.DataFrame({'SK_ID_CURR':ids,'split':split}).to_csv(P/'split_manifest.csv',index=False)
    audit={'train_shape':list(raw.shape),'unlabelled_shape':list(ext.shape),'dictionary_shape':list(dd.shape),'splits':{k:{'n':len(i),'positives':int(y[i].sum())} for k,i in [('train',tr),('validation',va),('test',te)]},'target_counts':{str(k):int(v) for k,v in raw.TARGET.value_counts().items()},'duplicates':int(raw.duplicated().sum()),'sentinel':int((raw.DAYS_EMPLOYED==365243).sum()),'xna_gender':int((raw.CODE_GENDER=='XNA').sum()),'outliers':{},'sha256':{p.name:hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in Path('data/raw').glob('*.csv')}}
    miss=pd.DataFrame({'column':raw.columns,'missing_count':raw.isna().sum().values,'missing_pct':raw.isna().mean().values*100}).sort_values('missing_pct',ascending=False); miss.to_csv(P/'missingness.csv',index=False)
    d=raw.iloc[tr];
    for c in ['AMT_INCOME_TOTAL','AMT_CREDIT']:
        s=d[c]; q=s.quantile([.25,.75,.99]); lim=q[.75]+1.5*(q[.75]-q[.25]); audit['outliers'][c]={'q1':float(q[.25]),'q3':float(q[.75]),'p99':float(q[.99]),'upper_iqr':float(lim),'above_upper':int((s>lim).sum()),'max':float(s.max())}
    plt.figure(figsize=(5,3)); plt.bar(['0: no difficulty','1: difficulty'],d.TARGET.value_counts().sort_index()); plt.ylabel('Applications'); fig('target')
    plt.figure(figsize=(7,4)); m=miss.head(15).sort_values('missing_pct'); plt.barh(m.column,m.missing_pct); plt.xlabel('Missing (%)'); fig('missingness')
    _,ax=plt.subplots(1,3,figsize=(10,3));
    for a,c in zip(ax,['AMT_INCOME_TOTAL','AMT_CREDIT','DAYS_BIRTH']):
        z=np.log1p(d[c]) if c!='DAYS_BIRTH' else -d[c]/365.25
        for t in [0,1]: a.hist(z[d.TARGET==t],bins=35,density=True,histtype='step',label=str(t))
        a.set_title(c,fontsize=9); a.set_xlabel('log(1+x)' if c!='DAYS_BIRTH' else 'Years'); a.legend()
    fig('distributions'); tabs=[]; stats=[]
    for c in ['NAME_CONTRACT_TYPE','NAME_INCOME_TYPE','NAME_EDUCATION_TYPE','CODE_GENDER']:
        tab=d.groupby(c,dropna=False).TARGET.agg(['size','mean','sum']).reset_index().rename(columns={c:'category','size':'n','mean':'default_rate','sum':'defaults'}); tab.insert(0,'feature',c); tabs.append(tab); ct=pd.crosstab(d[c],d.TARGET); chi,p,_,_=chi2_contingency(ct); stats.append({'feature':c,'test':'chi-square','statistic':chi,'p':p,'effect':np.sqrt(chi/ct.to_numpy().sum())})
    cats=pd.concat(tabs); cats.to_csv(P/'categorical_risk.csv',index=False); _,ax=plt.subplots(1,2,figsize=(10,4));
    for a,c in zip(ax,['NAME_EDUCATION_TYPE','NAME_CONTRACT_TYPE']):
        z=cats[cats.feature==c].sort_values('default_rate'); a.barh([f'{v} (n={n:,})' for v,n in zip(z.category,z.n)],z.default_rate*100); a.set_xlabel('Payment difficulty (%)'); a.set_title(c,fontsize=9)
    fig('categorical_risk')
    for c in ['AMT_INCOME_TOTAL','AMT_CREDIT','DAYS_BIRTH']:
        a=d.loc[d.TARGET==1,c].dropna(); b=d.loc[d.TARGET==0,c].dropna(); u,p=mannwhitneyu(a,b); stats.append({'feature':c,'test':'Mann-Whitney U','statistic':u,'p':p,'effect':2*u/(len(a)*len(b))-1})
    st=pd.DataFrame(stats); st['p_bonferroni']=np.minimum(st.p*len(st),1); st.to_csv(P/'statistical_tests.csv',index=False)
    income=d.AMT_INCOME_TOTAL.to_numpy().reshape(-1,1); labels=d.TARGET.to_numpy(); keep=income[:,0]<=np.quantile(income[:,0],.99); income_diag={'income_slope_all_per_100k':float(LinearRegression().fit(income,labels).coef_[0]*1e5),'income_slope_trim_per_100k':float(LinearRegression().fit(income[keep],labels[keep]).coef_[0]*1e5)}; del d
    x=clean_rows(raw); ex=clean_rows(ext); del raw,ext; X=features(x); E=features(ex)
    cor=x.iloc[tr].drop(columns=['SK_ID_CURR','TARGET']).select_dtypes(include='number').corrwith(pd.Series(y[tr],index=tr)).dropna().sort_values(); cor.to_csv(P/'target_correlations.csv',header=['pearson_r']); top=list(cor.head(5).index)+list(cor.tail(5).index); co=x.iloc[tr][top].corr(); co.to_csv(P/'correlation_matrix.csv'); plt.figure(figsize=(8,6)); plt.imshow(co,vmin=-1,vmax=1,cmap='coolwarm'); plt.xticks(range(len(top)),top,rotation=75,ha='right',fontsize=7); plt.yticks(range(len(top)),top,fontsize=7); plt.colorbar(); fig('correlation')
    # Save cleaned row-local data; imputation deliberately deferred to fold fit.
    x['SPLIT']=split; x.to_csv('data/cleaned/application_train_cleaned.csv.gz',index=False,compression={'method':'gzip','compresslevel':1}); ex.to_csv('data/cleaned/application_test_cleaned.csv.gz',index=False,compression={'method':'gzip','compresslevel':1}); del x,ex; gc.collect()
    pp=Preprocess().fit(X.iloc[tr]); A=pp.transform(X.iloc[tr]); V=pp.transform(X.iloc[va]); T=pp.transform(X.iloc[te]); audit['dropped_columns']=pp.drop_; audit['encoded_features']=A.shape[1]; audit['candidate_features']=X.shape[1]; js('audit',audit); log('AUDIT',audit['splits'],A.shape)
    # OLS fitted to same preprocessed matrix as classifiers.
    ols=LinearRegression().fit(A,y[tr]); op=ols.predict(T); residual=y[te]-op; rv=pd.DataFrame({'bin':pd.qcut(op,5,duplicates='drop'),'residual':residual}).groupby('bin',observed=True).residual.agg(['size','var']); rv.to_csv(P/'ols_residual_variance.csv'); js('ols',dict(below_zero=int((op<0).sum()),above_one=int((op>1).sum()),min=float(op.min()),max=float(op.max()),**income_diag)); plt.figure(figsize=(6,4)); plt.scatter(op[::10],residual[::10],s=3,alpha=.3); plt.axhline(0,color='black'); plt.xlabel('OLS prediction'); plt.ylabel('Residual'); fig('ols_residuals')
    names=['Weak logistic','Ridge logistic','Lasso logistic','Decision tree','Random forest','LightGBM']; ridge=[]
    for c in [.01,.1,1.]:
        m=factory('Ridge logistic',c).fit(A,y[tr]); ridge.append({'C':c,'validation_auc':roc_auc_score(y[va],m.predict_proba(V)[:,1])}); log('ridge',ridge[-1])
    pd.DataFrame(ridge).to_csv(P/'ridge_tuning.csv',index=False); C=max(ridge,key=lambda r:r['validation_auc'])['C']; cv={n:[] for n in names}
    # Final models are evaluated after validation selection; five CV folds only use training set.
    for k,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(tr,y[tr]),1):
        ia,ib=tr[a],tr[b]; p=Preprocess().fit(X.iloc[ia]); aa=p.transform(X.iloc[ia]); bb=p.transform(X.iloc[ib]);
        for n in names:
            m=factory(n,C).fit(aa,y[ia]); cv[n].append(roc_auc_score(y[ib],m.predict_proba(bb)[:,1])); log('CV',k,n,cv[n][-1]); del m
        pd.DataFrame({n:pd.Series(v) for n,v in cv.items()}).to_csv(P/'cv_scores.csv',index=False); del aa,bb,p
    rows=[]; preds={}; fitted={}; coefs={}; vauc={}
    for n in names:
        m=factory(n,C).fit(A,y[tr]); pv=m.predict_proba(V)[:,1]; pt=m.predict_proba(T)[:,1]; fitted[n]=m; preds[n]=pt; vauc[n]=roc_auc_score(y[va],pv); p,r,th=precision_recall_curve(y[va],pv); f=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-15); t=float(th[np.argmax(f)]); row=dict(model=n,cv_mean=np.mean(cv[n]),cv_std=np.std(cv[n]),val_auc=vauc[n],test_auc=roc_auc_score(y[te],pt),average_precision=average_precision_score(y[te],pt),log_loss=log_loss(y[te],pt),brier=brier_score_loss(y[te],pt),threshold=t)
        for lab,cut in [('default',.5),('tuned',t)]:
            p,r,f,_=precision_recall_fscore_support(y[te],pt>=cut,average='binary',zero_division=0); tn,fp,fn,tp=confusion_matrix(y[te],pt>=cut).ravel(); row.update({f'{lab}_{k}':v for k,v in zip(['precision','recall','f1','tn','fp','fn','tp'],[p,r,f,tn,fp,fn,tp])})
        rows.append(row); log('TEST',n,row['test_auc']);
        if 'logistic' in n: coefs[n]=m.coef_.ravel()
    board=pd.DataFrame(rows).sort_values('val_auc',ascending=False); board.to_csv(P/'leaderboard.csv',index=False); winner=board.iloc[0].model; bl=max(coefs,key=lambda n:vauc[n]); co=pd.DataFrame({'feature':pp.get_feature_names_out(),**coefs}); co['odds_ratio_best_logistic']=np.exp(np.clip(co[bl],-700,700)); co.to_csv(P/'coefficients.csv',index=False); js('model_summary',{'winner':winner,'best_logistic':bl,'ridge_C':C,'lasso_zeros':int((coefs['Lasso logistic']==0).sum()),'coefficient_count':len(co),'weak_l2_norm':float(np.linalg.norm(coefs['Weak logistic'])),'ridge_l2_norm':float(np.linalg.norm(coefs['Ridge logistic']))})
    for kind in ['roc','pr']:
        plt.figure(figsize=(7,5));
        for n,p in preds.items():
            if kind=='roc': a,b,_=roc_curve(y[te],p); label=f'{n} ({roc_auc_score(y[te],p):.3f})'
            else: b,a,_=precision_recall_curve(y[te],p); label=f'{n} ({average_precision_score(y[te],p):.3f})'
            plt.plot(a,b,label=label)
        if kind=='roc': plt.plot([0,1],[0,1],'k--',alpha=.4); plt.xlabel('False positive rate'); plt.ylabel('True positive rate')
        else: plt.axhline(y[te].mean(),ls='--',color='black',alpha=.5); plt.xlabel('Recall'); plt.ylabel('Precision')
        plt.legend(fontsize=8); fig(kind)
    pd.DataFrame({'SK_ID_CURR':ids[te],'TARGET':y[te],**preds}).to_csv(P/'heldout_predictions.csv',index=False); pd.DataFrame({'SK_ID_CURR':eid,'TARGET':fitted[winner].predict_proba(pp.transform(E))[:,1]}).to_csv(P/'unlabelled_predictions.csv',index=False); dump({'preprocessor':pp,'model':fitted[winner],'threshold':float(board.iloc[0].threshold),'name':winner},P/'best_model.joblib',compress=3); log('COMPLETE')
if __name__=='__main__': main()
