import os
import base64
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from train_model import FEATURES,run_training

# page setup
st.set_page_config(page_title='Inflation Sentinel',layout='wide')

def get_bg_b64(path='pane1_bg.png'):
    if os.path.exists(path):
        with open(path,'rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')
    return ''

@st.cache_resource
def load_assets():
    #load saved pkl model or retrain locally from csv if sklearn version differs
    try:
        art=joblib.load('inflation_sentinel.pkl')
        data=pd.read_csv('final_macro_data.csv',parse_dates=['date'])
        if 'curves' not in art or len(art.get('features',[]))!=12:
            raise ValueError('outdated artifact')
        return art,data
    except Exception:
        art,data=run_training(save_files=False,local_csv='final_macro_data.csv')
        data=data.reset_index()
        return art,data

art,df=load_assets()
model=art['model']
thresh=art['threshold']
best_name=art['model_name']
metrics=art['metrics']
curves=art['curves']
thr_sweep=art['thr_sweep']
feat_imp=art['feature_importance']
bg_b64=get_bg_b64('pane1_bg.png')

#single line css so streamlit renders cleanly without raw text
st.markdown('<style>.block-container{padding-top:1.5rem;} div[data-testid="stMetric"]{background:#ffffff;border:1px solid #dbeafe;border-radius:10px;padding:12px;}</style>',unsafe_allow_html=True)

st.title('Inflation Sentinel')
st.caption('Early warning ML product for US Core CPI inflation shocks (>0.4% MoM) using 12 engineered macro features')

tab1,tab2,tab3,tab4=st.tabs([
    'Live Shock Simulator',
    'Batch CSV Scoring',
    'Backtest & Deep Analytics',
    'Model Comparison & Drivers'
])

#PANE 1: LIVE SHOCK SIMULATOR
with tab1:
    if bg_b64:
        banner_html=f'<div style="background-image:linear-gradient(rgba(11,25,54,0.72),rgba(15,35,75,0.82)),url(data:image/png;base64,{bg_b64});background-size:cover;background-position:center;padding:24px 28px;border-radius:14px;margin-bottom:18px;border:1px solid #1e3a8a;color:#f8fafc;"><h3 style="margin:0 0 6px 0;color:#ffffff;">Live Macro Risk Simulator (12 Engineered Features)</h3><p style="margin:0;color:#cbd5e1;font-size:14px;">Adjust current-month and rolling trend macro indictors below. The dial switches from calm blue to danger red when predicted next-month shock risk crosses the {int(thresh*100)}% alert threshold.</p></div>'
        st.markdown(banner_html,unsafe_allow_html=True)
    else:
        st.subheader('Live Macro Risk Simulator (12 Engineered Features)')

    latest=df.iloc[-1]

    #quick scenario preset for easy live demo
    if 'preset' not in st.session_state:
        st.session_state['preset']='latest'

    p1,p2,p3,p4=st.columns(4)
    if p1.button('Latest FRED Regime',use_container_width=True):
        st.session_state['preset']='latest'
    if p2.button('Normal Calm Economy',use_container_width=True):
        st.session_state['preset']='normal'
    if p3.button('2022 Inflation Surge',use_container_width=True):
        st.session_state['preset']='surge'
    if p4.button('Oil Cost-Push Shock',use_container_width=True):
        st.session_state['preset']='oil'

    presets={
        'latest':(float(round(latest['core_cpi_pct'],2)),float(round(latest['wti_oil_pct'],2)),float(round(latest['ppi_pct'],2)),float(round(latest['m2_vel_pct'],2)),float(round(latest['cpi_ma3'],2)),float(round(latest['cpi_yoy'],2)),float(round(latest['ppi_ma3'],2)),float(round(latest['oil_ma3'],2)),float(round(latest['cpi_vol6'],2))),
        'normal':(0.18,1.2,0.15,0.10,0.20,2.10,0.12,0.8,0.06),
        'surge':(0.62,14.5,1.80,1.20,0.55,6.40,1.45,10.5,0.22),
        'oil':(0.45,22.0,2.40,0.60,0.38,4.80,1.60,15.0,0.18)
    }
    d_cpi,d_oil,d_ppi,d_m2,d_cpima,d_yoy,d_ppima,d_oilma,d_vol=presets[st.session_state['preset']]

    c1,c2=st.columns([1.1,1.2])
    with c1:
        with st.container(border=True):
            st.markdown('**Current Month Indicators**')
            cpi_in=st.slider('Core CPI Monthly Change (%)',-0.5,1.5,d_cpi,0.01)
            oil_in=st.slider('WTI Crude Oil Monthly Change (%)',-30.0,30.0,d_oil,0.5)
            ppi_in=st.slider('Producer Price Index (PPI) Monthly Change (%)',-5.0,5.0,d_ppi,0.1)
            m2_in=st.slider('M2 Money Velocity Monthly Change (%)',-5.0,5.0,d_m2,0.05)

        with st.container(border=True):
            st.markdown('**Rolling Trend & Regime Controls**')
            sc1,sc2=st.columns(2)
            cpi_ma3_in=sc1.slider('Core CPI 3M Avg (%)',-0.3,1.2,d_cpima,0.02)
            cpi_yoy_in=sc2.slider('Core CPI YoY (%)',0.0,10.0,d_yoy,0.1)
            ppi_ma3_in=sc1.slider('PPI 3M Avg (%)',-3.0,4.0,d_ppima,0.1)
            oil_ma3_in=sc2.slider('WTI Oil 3M Avg (%)',-20.0,25.0,d_oilma,0.5)
            cpi_vol6_in=st.slider('Core CPI 6M Volatility (Std Dev)',0.01,0.60,d_vol,0.01)

    #computes remaining derived engineered features live
    cpi_mom=round(cpi_in-cpi_ma3_in,4)
    ppi_cpi_sp=round(ppi_in-cpi_in,4)
    oil_ppi_pr=round((oil_in*0.3)+(ppi_in*0.7),4)

    feat_row={
        'core_cpi_pct':cpi_in,'wti_oil_pct':oil_in,'ppi_pct':ppi_in,'m2_vel_pct':m2_in,
        'cpi_ma3':cpi_ma3_in,'cpi_momentum':cpi_mom,'cpi_vol6':cpi_vol6_in,'cpi_yoy':cpi_yoy_in,
        'ppi_ma3':ppi_ma3_in,'oil_ma3':oil_ma3_in,'ppi_cpi_spread':ppi_cpi_sp,'oil_ppi_pressure':oil_ppi_pr
    }
    input_df=pd.DataFrame([feat_row],columns=FEATURES)
    prob=float(model.predict_proba(input_df)[0][1])
    is_shock=prob>=thresh

    with c2:
        if is_shock:
            st.error(f'**DANGER: INFLATION SHOCK ALERT ({prob*100:.1f}% Risk)**\n\nNext-month Core CPI > 0.4% looks likely. Suggested action: shorten fixed-income duration, add floating-rate / TIPS exposure, and hedge interest rate risk.')
            dial_bar='#dc2626'
            dial_num='#b91c1c'
            step_low='#fee2e2'
            step_high='#fca5a5'
            thr_line='#7f1d1d'
        else:
            st.info(f'**NORMAL INFLATION REGIME ({prob*100:.1f}% Risk)**\n\nLow immediate shock risk. Suggested action: maintain benchmark bond duration and normal fixed-income allocation.')
            dial_bar='#2563eb'
            dial_num='#1e3a8a'
            step_low='#eff6ff'
            step_high='#bfdbfe'
            thr_line='#1e3a8a'

        fig_gauge=go.Figure(go.Indicator(
            mode='gauge+number',
            value=round(prob*100,1),
            number={'suffix':'%','font':{'color':dial_num,'size':46}},
            title={'text':f'Next-Month Shock Probability (Alert Threshold: {int(thresh*100)}%)'},
            gauge={
                'axis':{'range':[0,100]},
                'bar':{'color':dial_bar},
                'steps':[{'range':[0,thresh*100],'color':step_low},{'range':[thresh*100,100],'color':step_high}],
                'threshold':{'line':{'color':thr_line,'width':4},'thickness':0.8,'value':thresh*100}
            }
        ))
        fig_gauge.update_layout(height=310,margin=dict(l=20,r=20,t=45,b=10),paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_gauge,use_container_width=True)

        with st.expander('View Live 12 Engineered Features Vector',expanded=True):
            snap_df=pd.DataFrame({'Feature':list(feat_row.keys()),'Live Value':[round(v,3) for v in feat_row.values()]})
            st.dataframe(snap_df.T,use_container_width=True)

#PANE 2: BATCH CSV SCORING
with tab2:
    st.subheader('Batch Macro CSV Scoring')
    st.write('Upload a CSV file of monthly macro observations to score all rows at once and download risk alerts.')

    demo_path='pane2_batch_demo.csv'
    if os.path.exists(demo_path):
        demo_df=pd.read_csv(demo_path)
    else:
        demo_df=df.iloc[-30:][['date']+FEATURES].copy()
        demo_df['date']=demo_df['date'].astype(str).str[:10]

    b1,b2=st.columns([1.4,1])
    with b1:
        uploaded=st.file_uploader('Upload Macro CSV (12 features or 4 raw pct columns)',type=['csv'])
    with b2:
        st.write('')
        use_demo=st.checkbox('Use built-in 30-month demo CSV',value=(uploaded is None))
        st.download_button(
            'Download Sample Demo CSV',
            data=demo_df.to_csv(index=False).encode('utf-8'),
            file_name='pane2_batch_demo.csv',
            mime='text/csv',
            use_container_width=True
        )

    batch_in=None
    if uploaded is not None:
        batch_in=pd.read_csv(uploaded)
    elif use_demo:
        batch_in=demo_df.copy()

    if batch_in is not None and len(batch_in)>0:
        scored=batch_in.copy()
        #auto compute derived features if user only uploaded the 4 core pct columns
        if all(c in scored.columns for c in ['core_cpi_pct','wti_oil_pct','ppi_pct','m2_vel_pct']):
            if 'cpi_ma3' not in scored.columns:
                scored['cpi_ma3']=scored['core_cpi_pct'].rolling(3,min_periods=1).mean()
            if 'cpi_momentum' not in scored.columns:
                scored['cpi_momentum']=scored['core_cpi_pct']-scored['cpi_ma3']
            if 'cpi_vol6' not in scored.columns:
                scored['cpi_vol6']=scored['core_cpi_pct'].rolling(6,min_periods=1).std().fillna(0.1)
            if 'cpi_yoy' not in scored.columns:
                scored['cpi_yoy']=scored['core_cpi_pct']*12
            if 'ppi_ma3' not in scored.columns:
                scored['ppi_ma3']=scored['ppi_pct'].rolling(3,min_periods=1).mean()
            if 'oil_ma3' not in scored.columns:
                scored['oil_ma3']=scored['wti_oil_pct'].rolling(3,min_periods=1).mean()
            if 'ppi_cpi_spread' not in scored.columns:
                scored['ppi_cpi_spread']=scored['ppi_pct']-scored['core_cpi_pct']
            if 'oil_ppi_pressure' not in scored.columns:
                scored['oil_ppi_pressure']=(scored['wti_oil_pct']*0.3)+(scored['ppi_pct']*0.7)

            b_probs=model.predict_proba(scored[FEATURES].fillna(0))[:,1]
            scored['shock_prob_pct']=np.round(b_probs*100,1)
            scored['prediction']=np.where(b_probs>=thresh,'SHOCK ALERT','NORMAL')
            scored['risk_tier']=np.where(b_probs>=max(thresh+0.15,0.65),'HIGH RISK',np.where(b_probs>=thresh,'MODERATE RISK','LOW RISK'))
            scored['bond_playbook']=np.where(
                b_probs>=thresh,
                'Shorten duration + add TIPS/floating-rate hedge',
                'Maintain benchmark bond duration'
            )

            k1,k2,k3,k4=st.columns(4)
            k1.metric('Months Scored',len(scored))
            k2.metric('Shock Alerts Flagged',int((b_probs>=thresh).sum()))
            k3.metric('High-Risk Months',int((scored['risk_tier']=='HIGH RISK').sum()))
            k4.metric('Avg Shock Probability',f"{b_probs.mean()*100:.1f}%")

            ch1,ch2=st.columns(2)
            with ch1:
                tier_cnt=scored['risk_tier'].value_counts().reindex(['HIGH RISK','MODERATE RISK','LOW RISK'],fill_value=0).reset_index()
                tier_cnt.columns=['Risk Tier','Months']
                fig_tier=px.bar(
                    tier_cnt,x='Risk Tier',y='Months',color='Risk Tier',
                    color_discrete_map={'HIGH RISK':'#dc2626','MODERATE RISK':'#f59e0b','LOW RISK':'#2563eb'},
                    title='Batch Risk Tier Distribution'
                )
                fig_tier.update_layout(height=320,showlegend=False,template='plotly_white')
                st.plotly_chart(fig_tier,use_container_width=True)
            with ch2:
                fig_hist=px.histogram(scored,x='shock_prob_pct',nbins=15,color_discrete_sequence=['#2563eb'],title='Predicted Shock Probability Distribution (%)')
                fig_hist.add_vline(x=thresh*100,line_dash='dash',line_color='#dc2626',annotation_text='Alert Threshold')
                fig_hist.update_layout(height=320,xaxis_title='Shock Probability (%)',yaxis_title='Count',template='plotly_white')
                st.plotly_chart(fig_hist,use_container_width=True)

            st.dataframe(scored,use_container_width=True)
            st.download_button(
                'Download Scored Predictions CSV',
                data=scored.to_csv(index=False).encode('utf-8'),
                file_name='inflation_sentinel_scored_batch.csv',
                mime='text/csv'
            )
        else:
            st.error('CSV must contain at least: core_cpi_pct, wti_oil_pct, ppi_pct, m2_vel_pct')

#PANE 3: BACKTEST & DEEP ANALYTICS
with tab3:
    st.subheader('Out-of-Sample Early Warning Tracker & Evaluation Analytics')
    test_df=df[df['split']=='test'].copy()

    fig_bt=go.Figure()
    fig_bt.add_trace(go.Scatter(x=test_df['date'],y=test_df['core_cpi_pct'],mode='lines',name='Core CPI MoM (%)',line=dict(color='#2563eb',width=2.2)))
    fig_bt.add_hline(y=0.4,line_dash='dash',line_color='#dc2626',annotation_text='0.4% Shock Threshold')
    alerts=test_df[test_df['pred_shock']==1]
    fig_bt.add_trace(go.Scatter(x=alerts['date'],y=alerts['core_cpi_pct'],mode='markers',name='Model Alert Triggered',marker=dict(color='#dc2626',size=9,symbol='diamond')))
    fig_bt.update_layout(height=380,xaxis_title='Date',yaxis_title='Core CPI Monthly Growth (%)',template='plotly_white',legend=dict(orientation='h',y=1.12))
    st.plotly_chart(fig_bt,use_container_width=True)

    bm=metrics[best_name]
    m1,m2,m3,m4,m5,m6=st.columns(6)
    m1.metric('Champion Model',best_name)
    m2.metric('Test Recall',f"{bm['recall']*100:.1f}%")
    m3.metric('Test Precision',f"{bm['precision']*100:.1f}%")
    m4.metric('Test F1-Score',f"{bm['f1']:.3f}")
    m5.metric('PR-AUC',f"{bm['pr_auc']:.3f}")
    m6.metric('ROC-AUC',f"{bm['roc_auc']:.3f}")

    st.markdown('---')
    st.markdown('### All Applied Models — Complete Evaluation Metrics')
    full_m=pd.DataFrame(metrics).T[['recall','precision','f1','pr_auc','roc_auc','accuracy','balanced_acc','mcc','brier','log_loss','threshold']]
    full_m.columns=['Recall','Precision','F1-Score','PR-AUC','ROC-AUC','Accuracy','Balanced Acc','MCC','Brier Score','Log Loss','Threshold']
    st.dataframe(full_m,use_container_width=True)

    st.markdown('---')
    st.markdown('### ROC Curves & Precision-Recall Curves (All Models)')
    rc1,rc2=st.columns(2)
    palette=['#94a3b8','#2563eb','#0ea5e9','#1e3a8a']
    with rc1:
        fig_roc=go.Figure()
        for idx,(m_name,c_data) in enumerate(curves.items()):
            fig_roc.add_trace(go.Scatter(x=c_data['fpr'],y=c_data['tpr'],mode='lines',name=f"{m_name} (AUC={metrics[m_name]['roc_auc']:.2f})",line=dict(color=palette[idx%len(palette)],width=2.2)))
        fig_roc.add_trace(go.Scatter(x=[0,1],y=[0,1],mode='lines',name='Random',line=dict(color='#cbd5e1',dash='dash')))
        fig_roc.update_layout(height=360,title='ROC Curve Comparison',xaxis_title='False Positive Rate',yaxis_title='True Positive Rate',template='plotly_white',legend=dict(orientation='h',y=-0.25))
        st.plotly_chart(fig_roc,use_container_width=True)
    with rc2:
        fig_pr=go.Figure()
        for idx,(m_name,c_data) in enumerate(curves.items()):
            fig_pr.add_trace(go.Scatter(x=c_data['pr_rec'],y=c_data['pr_prec'],mode='lines',name=f"{m_name} (AP={metrics[m_name]['pr_auc']:.2f})",line=dict(color=palette[idx%len(palette)],width=2.2)))
        fig_pr.update_layout(height=360,title='Precision-Recall Curve Comparison',xaxis_title='Recall',yaxis_title='Precision',template='plotly_white',legend=dict(orientation='h',y=-0.25))
        st.plotly_chart(fig_pr,use_container_width=True)

    st.markdown('---')
    st.markdown('### Confusion Matrix Heatmaps (All 4 Applied Models)')
    cm_cols=st.columns(4)
    for idx,(m_name,m_vals) in enumerate(metrics.items()):
        cm=np.array(m_vals['cm'])
        fig_cm=px.imshow(
            cm,text_auto=True,color_continuous_scale='Blues',
            x=['Pred Normal','Pred Shock'],y=['Actual Normal','Actual Shock'],
            title=m_name
        )
        fig_cm.update_layout(height=270,margin=dict(l=10,r=10,t=38,b=10),coloraxis_showscale=False)
        cm_cols[idx].plotly_chart(fig_cm,use_container_width=True)

    st.markdown('---')
    st.markdown('### 12x12 Engineered Feature Correlation Heatmap')
    corr_mat=df[FEATURES+['shock_next_month']].corr().round(2)
    fig_corr=px.imshow(
        corr_mat,text_auto=True,color_continuous_scale='RdBu_r',zmin=-1,zmax=1,aspect='auto'
    )
    fig_corr.update_layout(height=540,margin=dict(l=10,r=10,t=20,b=10))
    st.plotly_chart(fig_corr,use_container_width=True)

    st.markdown('---')
    g1,g2=st.columns(2)
    with g1:
        st.markdown('### Threshold Sensitivity Trade-Off')
        sw_df=pd.DataFrame(thr_sweep)
        fig_sw=go.Figure()
        fig_sw.add_trace(go.Scatter(x=sw_df['threshold'],y=sw_df['recall'],mode='lines+markers',name='Recall',line=dict(color='#dc2626',width=2.2)))
        fig_sw.add_trace(go.Scatter(x=sw_df['threshold'],y=sw_df['precision'],mode='lines+markers',name='Precision',line=dict(color='#2563eb',width=2.2)))
        fig_sw.add_trace(go.Scatter(x=sw_df['threshold'],y=sw_df['f1'],mode='lines+markers',name='F1-Score',line=dict(color='#0f172a',width=2.2)))
        fig_sw.add_vline(x=thresh,line_dash='dash',line_color='#1d4ed8',annotation_text=f'Selected ({thresh})')
        fig_sw.update_layout(height=340,xaxis_title='Decision Threshold',yaxis_title='Score',template='plotly_white',legend=dict(orientation='h',y=1.12))
        st.plotly_chart(fig_sw,use_container_width=True)
    with g2:
        st.markdown('### Shock vs Normal Feature Distribution')
        sel_feat=st.selectbox('Select Engineered Feature to Inspect',FEATURES,index=7)
        plot_d=df[[sel_feat,'shock_next_month']].copy()
        plot_d['Regime']=plot_d['shock_next_month'].map({0:'Normal Month',1:'Shock Next Month'})
        fig_box=px.box(plot_d,x='Regime',y=sel_feat,color='Regime',color_discrete_map={'Normal Month':'#3b82f6','Shock Next Month':'#dc2626'})
        fig_box.update_layout(height=300,showlegend=False,template='plotly_white')
        st.plotly_chart(fig_box,use_container_width=True)

#PANE 4: MODEL COMPARISON & FEATURE DRIVERS
with tab4:
    st.subheader('Model Comparison & 12 Engineered Feature Drivers')
    col_a,col_b=st.columns([1.15,1])
    with col_a:
        bar_df=pd.DataFrame(metrics).T[['recall','precision','f1','pr_auc','roc_auc']].reset_index()
        bar_df.columns=['Model','Recall','Precision','F1-Score','PR-AUC','ROC-AUC']
        bar_melt=bar_df.melt(id_vars='Model',var_name='Metric',value_name='Score')
        fig_comp=px.bar(
            bar_melt,x='Model',y='Score',color='Metric',barmode='group',
            color_discrete_sequence=['#1e3a8a','#2563eb','#3b82f6','#60a5fa','#93c5fd'],
            title='Cross-Model Performance Comparison'
        )
        fig_comp.update_layout(height=380,template='plotly_white',legend=dict(orientation='h',y=1.12))
        st.plotly_chart(fig_comp,use_container_width=True)
    with col_b:
        imp_df=pd.DataFrame({'Feature':list(feat_imp.keys()),'Importance':list(feat_imp.values())}).sort_values('Importance')
        fig_imp=px.bar(imp_df,x='Importance',y='Feature',orientation='h',color_discrete_sequence=['#2563eb'],title=f'Feature Importance ({best_name})')
        fig_imp.update_layout(height=380,margin=dict(l=10,r=10,t=40,b=10),template='plotly_white')
        st.plotly_chart(fig_imp,use_container_width=True)

    st.markdown('---')
    st.markdown('### 12 Engineered Macro Features — Data Dictionary')
    feat_dict=pd.DataFrame([
        ('core_cpi_pct','Core CPI MoM %','Monthly percentage change in Core CPI (CPILFESL)'),
        ('wti_oil_pct','WTI Crude Oil MoM %','Monthly percentage change in WTI crude oil prices'),
        ('ppi_pct','Producer Price Index MoM %','Monthly wholesale producer price inflation (PPIACO)'),
        ('m2_vel_pct','M2 Money Velocity MoM %','Monthly percentage shift in money circulation speed'),
        ('cpi_ma3','Core CPI 3M Rolling Mean','Short-term underlying consumer inflation trend'),
        ('cpi_momentum','Core CPI Momentum','Current Core CPI minus 3-month average (acceleration signal)'),
        ('cpi_vol6','Core CPI 6M Volatility','6-month rolling standard deviation capturing regime instability'),
        ('cpi_yoy','Core CPI Year-over-Year %','12-month cumulative Core CPI inflation level'),
        ('ppi_ma3','PPI 3M Rolling Mean','Sustained upstream wholesale price pressure'),
        ('oil_ma3','WTI Oil 3M Rolling Mean','Persistent energy cost shock trend'),
        ('ppi_cpi_spread','PPI - Core CPI Spread','Pipeline pass-through gap between producer and consumer prices'),
        ('oil_ppi_pressure','Composite Cost-Push Index','Weighted upstream supply pressure (30% Oil + 70% PPI)')
    ],columns=['Feature Name','Label','Economic Meaning'])
    st.dataframe(feat_dict,use_container_width=True,hide_index=True)
