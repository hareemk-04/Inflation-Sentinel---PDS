import os
import pandas as pd
import numpy as np
import joblib
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    recall_score,precision_score,f1_score,average_precision_score,
    roc_auc_score,accuracy_score,balanced_accuracy_score,
    matthews_corrcoef,brier_score_loss,log_loss,confusion_matrix,
    roc_curve,precision_recall_curve
)

try:
    from xgboost import XGBClassifier
    has_xgb=True
except ImportError:
    has_xgb=False

FEATURES=[
    'core_cpi_pct','wti_oil_pct','ppi_pct','m2_vel_pct',
    'cpi_ma3','cpi_momentum','cpi_vol6','cpi_yoy',
    'ppi_ma3','oil_ma3','ppi_cpi_spread','oil_ppi_pressure'
]

def fetch_fred(series_id):
    url=f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}'
    df=pd.read_csv(url,parse_dates=[0],index_col=0)
    df.columns=[series_id.lower()]
    df[series_id.lower()]=pd.to_numeric(df[series_id.lower()],errors='coerce')
    return df

def load_raw_macro(local_csv='final_macro_data.csv'):
    #ive FRED fetch first if fail then we try back to local csv if offline
    try:
        cpi=fetch_fred('CPILFESL').resample('ME').last().ffill()
        oil=fetch_fred('DCOILWTICO').resample('ME').mean().ffill()
        ppi=fetch_fred('PPIACO').resample('ME').last().ffill()
        m2v=fetch_fred('M2V').resample('ME').ffill()
        df=pd.concat([cpi,oil,ppi,m2v],axis=1)
        df=df.loc['1986-10-01':'2026-07-31'].ffill().dropna()
        return df
    except Exception:
        if os.path.exists(local_csv):
            raw=pd.read_csv(local_csv,parse_dates=['date'],index_col='date')
            return raw[['cpilfesl','dcoilwtico','ppiaco','m2v']].copy()
        raise

def engineer_features(raw_df):
    #create 12 backward looking macro features with zero data leakage
    df=raw_df.copy()
    df['core_cpi_pct']=df['cpilfesl'].pct_change()*100
    df['wti_oil_pct']=df['dcoilwtico'].pct_change()*100
    df['ppi_pct']=df['ppiaco'].pct_change()*100
    df['m2_vel_pct']=df['m2v'].pct_change()*100

    df['cpi_ma3']=df['core_cpi_pct'].rolling(3).mean()
    df['cpi_momentum']=df['core_cpi_pct']-df['cpi_ma3']
    df['cpi_vol6']=df['core_cpi_pct'].rolling(6).std()
    df['cpi_yoy']=df['cpilfesl'].pct_change(12)*100

    df['ppi_ma3']=df['ppi_pct'].rolling(3).mean()
    df['oil_ma3']=df['wti_oil_pct'].rolling(3).mean()
    df['ppi_cpi_spread']=df['ppi_pct']-df['core_cpi_pct']
    df['oil_ppi_pressure']=(df['wti_oil_pct']*0.3)+(df['ppi_pct']*0.7)

    df['shock_next_month']=(df['core_cpi_pct'].shift(-1)>0.4).astype(int)
    df=df.dropna().copy()
    return df

def tune_threshold(model,x_tr,y_tr):
    tscv=TimeSeriesSplit(n_splits=4)
    oof_probs=np.zeros(len(x_tr))
    oof_mask=np.zeros(len(x_tr),dtype=bool)
    for tr_i,va_i in tscv.split(x_tr):
        if y_tr.iloc[tr_i].sum()==0:
            continue
        model.fit(x_tr.iloc[tr_i],y_tr.iloc[tr_i])
        oof_probs[va_i]=model.predict_proba(x_tr.iloc[va_i])[:,1]
        oof_mask[va_i]=True
    best_t,best_f1=0.45,0.0
    for t in np.arange(0.25,0.85,0.02):
        preds=(oof_probs[oof_mask]>=t).astype(int)
        rec=recall_score(y_tr.iloc[oof_mask],preds,zero_division=0)
        f1=f1_score(y_tr.iloc[oof_mask],preds,zero_division=0)
        if rec>=0.70 and f1>best_f1:
            best_f1=f1
            best_t=t
    return round(float(best_t),2)

def run_training(save_files=True,local_csv='final_macro_data.csv'):
    raw_df=load_raw_macro(local_csv=local_csv)
    df=engineer_features(raw_df)

    x=df[FEATURES]
    y=df['shock_next_month']
    split_idx=int(len(df)*0.8)
    x_train,x_test=x.iloc[:split_idx],x.iloc[split_idx:]
    y_train,y_test=y.iloc[:split_idx],y.iloc[split_idx:]

    scale_weight=(y_train==0).sum()/max((y_train==1).sum(),1)

    if has_xgb:
        boost_name='XGBoost'
        boost_model=XGBClassifier(n_estimators=150,max_depth=3,learning_rate=0.05,scale_pos_weight=scale_weight,random_state=42,eval_metric='logloss')
    else:
        boost_name='GradientBoosting'
        boost_model=GradientBoostingClassifier(n_estimators=150,max_depth=3,learning_rate=0.05,random_state=42)

    models={
        'DummyClassifier':DummyClassifier(strategy='most_frequent'),
        'LogisticRegression':Pipeline([('scaler',StandardScaler()),('clf',LogisticRegression(class_weight='balanced',C=0.25,max_iter=1000,random_state=42))]),
        'RandomForest':RandomForestClassifier(n_estimators=200,max_depth=5,class_weight='balanced',random_state=42),
        boost_name:boost_model
    }

    results={}
    curves={}
    best_name=None
    best_score=-1.0
    best_model=None
    best_thresh=0.45

    for name,model in models.items():
        if name=='DummyClassifier':
            model.fit(x_train,y_train)
            preds=model.predict(x_test)
            probs=np.zeros(len(x_test))
            thresh=0.50
        else:
            thresh=tune_threshold(model,x_train,y_train)
            model.fit(x_train,y_train)
            probs=model.predict_proba(x_test)[:,1]
            preds=(probs>=thresh).astype(int)

        rec=round(float(recall_score(y_test,preds,zero_division=0)),3)
        prec=round(float(precision_score(y_test,preds,zero_division=0)),3)
        f1=round(float(f1_score(y_test,preds,zero_division=0)),3)
        prauc=round(float(average_precision_score(y_test,probs)),3)
        rocauc=round(float(roc_auc_score(y_test,probs)),3)
        acc=round(float(accuracy_score(y_test,preds)),3)
        bal_acc=round(float(balanced_accuracy_score(y_test,preds)),3)
        mcc=round(float(matthews_corrcoef(y_test,preds)),3)
        brier=round(float(brier_score_loss(y_test,probs)),3)
        ll=round(float(log_loss(y_test,np.clip(probs,1e-6,1-1e-6))),3)
        cm=confusion_matrix(y_test,preds).tolist()

        fpr,tpr,_=roc_curve(y_test,probs)
        pr_p,pr_r,_=precision_recall_curve(y_test,probs)
        curves[name]={
            'fpr':[round(float(v),4) for v in fpr],
            'tpr':[round(float(v),4) for v in tpr],
            'pr_prec':[round(float(v),4) for v in pr_p],
            'pr_rec':[round(float(v),4) for v in pr_r]
        }

        results[name]={
            'recall':rec,'precision':prec,'f1':f1,'pr_auc':prauc,'roc_auc':rocauc,
            'accuracy':acc,'balanced_acc':bal_acc,'mcc':mcc,'brier':brier,
            'log_loss':ll,'threshold':thresh,'cm':cm
        }
        print(f'{name}: rec={rec} prec={prec} f1={f1} pr_auc={prauc} roc_auc={rocauc} thr={thresh}')

        if name!='DummyClassifier' and f1>best_score:
            best_score=f1
            best_name=name
            best_model=model
            best_thresh=thresh

    #threshold sweep for champion model on test set
    champ_test_probs=best_model.predict_proba(x_test)[:,1]
    thr_grid=np.round(np.arange(0.10,0.91,0.05),2)
    thr_sweep={'threshold':[],'recall':[],'precision':[],'f1':[]}
    for t in thr_grid:
        tp=(champ_test_probs>=t).astype(int)
        thr_sweep['threshold'].append(float(t))
        thr_sweep['recall'].append(round(float(recall_score(y_test,tp,zero_division=0)),3))
        thr_sweep['precision'].append(round(float(precision_score(y_test,tp,zero_division=0)),3))
        thr_sweep['f1'].append(round(float(f1_score(y_test,tp,zero_division=0)),3))

    if best_name=='LogisticRegression':
        imp=np.abs(best_model.named_steps['clf'].coef_[0])
    else:
        imp=best_model.feature_importances_
    feat_imp={f:round(float(v),4) for f,v in zip(FEATURES,imp/imp.sum())}

    all_probs=best_model.predict_proba(x)[:,1]
    df['pred_prob']=np.round(all_probs,4)
    df['pred_shock']=(all_probs>=best_thresh).astype(int)
    df['split']=['train']*split_idx+['test']*(len(df)-split_idx)
    df.index.name='date'

    artifact={
        'model':best_model,
        'model_name':best_name,
        'threshold':best_thresh,
        'features':FEATURES,
        'metrics':results,
        'curves':curves,
        'thr_sweep':thr_sweep,
        'feature_importance':feat_imp
    }

    if save_files:
        df.to_csv('final_macro_data.csv')
        joblib.dump(artifact,'inflation_sentinel.pkl')

        # build a ready-to-upload demo CSV for Pane 2 batch scoring (last 30 test months)
        demo_df=df.iloc[-30:].reset_index()[['date']+FEATURES].copy()
        demo_df['date']=demo_df['date'].dt.strftime('%Y-%m-%d')
        for c in FEATURES:
            demo_df[c]=demo_df[c].round(3)
        demo_df.to_csv('pane2_batch_demo.csv',index=False)
        print(f'saved champion model: {best_name} (f1={best_score}) + pane2_batch_demo.csv')

    return artifact,df

if __name__=='__main__':
    run_training(save_files=True)
