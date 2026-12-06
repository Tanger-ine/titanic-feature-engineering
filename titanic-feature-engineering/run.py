from pathlib import Path
import json, hashlib, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, RocCurveDisplay
from sklearn.inspection import permutation_importance
import sklearn
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
DATA=ROOT/'data'/'titanic.csv'
SEED=42
BASE=['Pclass','SibSp','Parch','Fare']
NUM=BASE+['Age']; CAT=['Sex','Embarked']
DERIVED=['FamilySize','FarePerPerson','IsAlone']
class Engineer(BaseEstimator,TransformerMixin):
    def __init__(self, enabled=True): self.enabled=enabled
    def fit(self,X,y=None): return self
    def transform(self,X):
        X=X.copy()
        if self.enabled:
            X['FamilySize']=X['SibSp']+X['Parch']+1
            X['FarePerPerson']=X['Fare']/X['FamilySize']
            X['IsAlone']=(X['FamilySize']==1).astype(int)
        return X
CONFIGS={
 'Base':dict(base=True),
 'Exp-1':dict(impute='mean',encoding='onehot',scale='standard',select=False,derived=True),
 'Exp-2':dict(impute='median',encoding='ordinal',scale='minmax',select=True,derived=True),
 'Exp-3':dict(impute='most_frequent',encoding='onehot',scale='robust',select=True,derived=True),
}
REF=CONFIGS['Exp-1']
ABLATIONS={'Median':dict(REF,impute='median'),'Mode':dict(REF,impute='most_frequent'),'Label':dict(REF,encoding='ordinal'),'MinMax':dict(REF,scale='minmax'),'Robust':dict(REF,scale='robust'),'No scaling':dict(REF,scale='none'),'Top 6':dict(REF,select=True),'No derived':dict(REF,derived=False)}
def make_pipeline(model,base=False,impute='mean',encoding='onehot',scale='standard',select=False,derived=True):
    estimator=LogisticRegression(max_iter=3000,random_state=SEED) if model=='LR' else RandomForestClassifier(n_estimators=120,random_state=SEED,n_jobs=1)
    if base:
        return Pipeline([('pre',ColumnTransformer([('num','passthrough',BASE)],remainder='drop')),('model',estimator)])
    scaler={'standard':StandardScaler(),'minmax':MinMaxScaler(),'robust':RobustScaler(),'none':'passthrough'}[scale]
    encoder=OneHotEncoder(handle_unknown='ignore',sparse_output=False) if encoding=='onehot' else OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1)
    num=NUM+(DERIVED if derived else [])
    prep=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy=impute)),('scale',scaler)]),num),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',encoder)]),CAT)])
    return Pipeline([('engineer',Engineer(derived)),('pre',prep),('select',SelectKBest(f_classif,k=6) if select else 'passthrough'),('model',estimator)])
def evaluate(pipe,X,y):
    pred=pipe.predict(X); prob=pipe.predict_proba(X)[:,1]
    return dict(acc=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),auc=roc_auc_score(y,prob))
def names(pipe):
    n=pipe['pre'].get_feature_names_out()
    if 'select' in pipe.named_steps and pipe['select']!='passthrough': n=n[pipe['select'].get_support()]
    return [x.split('__',1)[-1] for x in n]
def savefig(name):
    plt.tight_layout(); plt.savefig(OUT/f'{name}.png',dpi=160,bbox_inches='tight'); plt.close()
def main():
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True); pd.read_csv('https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv').to_csv(DATA,index=False)
    df=pd.read_csv(DATA); print('Shape:',df.shape); print(df.dtypes); print(df.head())
    sns.set_theme(style='whitegrid',palette='deep',font_scale=1.0)
    missing=(df.isna().mean()*100).sort_values(ascending=False); missing.rename('missing_pct').to_csv(OUT/'missing.csv')
    plt.figure(figsize=(8,2.7)); sns.barplot(x=missing.index,y=missing.values,color='#367899'); plt.xticks(rotation=35,ha='right'); plt.ylabel('Missing (%)'); savefig('missing')
    fig,axes=plt.subplots(1,2,figsize=(9,3.0)); axes[0].hist(df.Age.dropna(),bins=24); axes[0].set_xlabel('Age'); axes[1].hist(df.Fare,bins=30); axes[1].set_xlabel('Fare'); savefig('hist')
    fig,axes=plt.subplots(1,2,figsize=(9,3.0)); axes[0].boxplot(df.Age.dropna(),orientation='horizontal'); axes[0].set_xlabel('Age'); axes[1].boxplot(df.Fare,orientation='horizontal'); axes[1].set_xlabel('Fare'); savefig('box')
    corr=df[['Survived','Pclass','Age','SibSp','Parch','Fare']].corr(); corr.to_csv(OUT/'correlation.csv'); plt.figure(figsize=(6.3,4.2)); sns.heatmap(corr,annot=True,fmt='.2f',cmap='vlag',vmin=-1,vmax=1); savefig('corr')
    fig,axes=plt.subplots(1,2,figsize=(9,3.0)); df.Survived.value_counts().sort_index().plot.bar(ax=axes[0],color='#397d9a',rot=0); axes[0].set_xlabel('Survived'); axes[0].set_ylabel('Count'); df.groupby('Sex').Survived.mean().plot.bar(ax=axes[1],color='#397d9a',rot=0); axes[1].set_ylabel('Survival rate'); savefig('target')
    outliers={}
    for c in ['Age','Fare','SibSp','Parch']:
        q1,q3=df[c].quantile([.25,.75]); lo=q1-1.5*(q3-q1); hi=q3+1.5*(q3-q1); outliers[c]=dict(low=lo,high=hi,count=int(((df[c]<lo)|(df[c]>hi)).sum()))
    X=df.drop(columns='Survived'); y=df.Survived
    Xt,Xs,yt,ys=train_test_split(X,y,test_size=.2,random_state=SEED,stratify=y)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    rows=[]; fitted={}; selections={}
    for label,config in {**CONFIGS,**ABLATIONS}.items():
        for model in ['LR','RF']:
            p=make_pipeline(model,**config)
            scores=cross_validate(p,Xt,yt,cv=cv,scoring={'f1':'f1','auc':'roc_auc','acc':'accuracy','precision':'precision','recall':'recall'},return_train_score=True,n_jobs=1)
            p.fit(Xt,yt); n=names(p)
            row=dict(experiment=label,model=model,n=len(n),cv_f1=scores['test_f1'].mean(),cv_sd=scores['test_f1'].std(),train_f1=scores['train_f1'].mean(),cv_auc=scores['test_auc'].mean(),**evaluate(p,Xs,ys))
            rows.append(row); fitted[label,model]=p
            if config.get('select'):
                alln=p['pre'].get_feature_names_out(); sel=p['select']; selections[label]=[{ 'feature':str(a.split('__',1)[-1]), 'score':float(b), 'selected':bool(c)} for a,b,c in zip(alln,sel.scores_,sel.get_support())]
    res=pd.DataFrame(rows); res.to_csv(OUT/'experiments.csv',index=False)
    pd.DataFrame([dict(experiment=e,**i) for e,items in selections.items() for i in items]).to_csv(OUT/'selection.csv',index=False)
    tuning=[]; tuned={}
    for model in ['LR','RF']:
        best=res[(res.model==model)&res.experiment.isin(CONFIGS)].sort_values('cv_f1',ascending=False).iloc[0].experiment
        p=make_pipeline(model,**CONFIGS[best]); grid={'model__C':[.1,1,10]} if model=='LR' else {'model__n_estimators':[100,200],'model__max_depth':[4,8,None],'model__min_samples_leaf':[1,3]}
        gs=GridSearchCV(p,grid,scoring='f1',cv=cv,n_jobs=1,return_train_score=True); gs.fit(Xt,yt); tuned[model]=gs.best_estimator_
        pd.DataFrame(gs.cv_results_).to_csv(OUT/f'grid_{model}.csv',index=False)
        tuning.append(dict(model=model,experiment=best,params=gs.best_params_,cv_f1=gs.best_score_,**evaluate(gs.best_estimator_,Xs,ys)))
    pd.DataFrame(tuning).to_csv(OUT/'tuning.csv',index=False)
    final=max(tuning,key=lambda z:z['cv_f1']); p=tuned[final['model']]; pred=p.predict(Xs); cm=confusion_matrix(ys,pred)
    fig,ax=plt.subplots(figsize=(4.5,3.5)); sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',ax=ax); ax.set(xlabel='Predicted',ylabel='Actual'); savefig('confusion')
    fig,ax=plt.subplots(figsize=(5,3.8));
    for model,q in tuned.items(): RocCurveDisplay.from_estimator(q,Xs,ys,name=model,ax=ax)
    ax.plot([0,1],[0,1],'--',color='gray'); savefig('roc')
    r=res[res.experiment.isin(CONFIGS)]; plt.figure(figsize=(8,3.1)); r.pivot(index='experiment',columns='model',values='f1').plot.bar(ax=plt.gca(),rot=0); plt.ylim(0,1); plt.ylabel('Test F1'); savefig('comparison')
    # RF impurity and original-column permutation on held-out data (descriptive only)
    rf=tuned['RF']; fn=names(rf); imp=pd.Series(rf['model'].feature_importances_,index=fn).sort_values(); imp.to_csv(OUT/'importance.csv',header=['importance']); plt.figure(figsize=(7,3.4)); imp.plot.barh(color='#397d9a'); plt.xlabel('Mean decrease in impurity'); savefig('importance')
    # SHAP: explain RF probability of class 1 on held-out transformed observations.
    shap_status=''; shap_top={}
    try:
        import shap
        Z=rf[:-1].transform(Xs); Z=np.asarray(Z,dtype=float); explainer=shap.TreeExplainer(rf['model']); sv=explainer.shap_values(Z)
        vals=sv[1] if isinstance(sv,list) else (sv[:,:,1] if sv.ndim==3 else sv)
        shap_top=pd.Series(np.abs(vals).mean(axis=0),index=fn).sort_values(ascending=False).to_dict()
        shap.summary_plot(vals,Z,feature_names=fn,show=False,max_display=10,plot_size=(7,3.8)); savefig('shap'); shap_status='ok'
    except Exception as e: shap_status=repr(e)
    stats=dict(shape=list(df.shape),missing=missing.to_dict(),target=df.Survived.value_counts().to_dict(),outliers=outliers,sex_survival=df.groupby('Sex').Survived.mean().to_dict(),class_survival=df.groupby('Pclass').Survived.mean().to_dict(),age_median=float(df.Age.median()),fare_median=float(df.Fare.median()),fare_max=float(df.Fare.max()),split=[len(Xt),len(Xs)],train_target=yt.value_counts().to_dict(),test_target=ys.value_counts().to_dict(),duplicate_rows=int(df.duplicated().sum()),majority=float((ys==0).mean()),selections=selections,tuning=tuning,final=final,confusion=cm.tolist(),shap_status=shap_status,shap_top=shap_top,versions={'sklearn':sklearn.__version__,'pandas':pd.__version__,'numpy':np.__version__},sha256=hashlib.sha256(DATA.read_bytes()).hexdigest())
    (OUT/'stats.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    print(res.round(4).to_string(index=False)); print(json.dumps(tuning,indent=2)); print('SHAP',shap_status)
if __name__=='__main__': main()
