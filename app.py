"""Retail Basket Analysis: local Streamlit Apriori dashboard."""
from __future__ import annotations
import html
import io
import itertools
from collections import Counter
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title='Retail Basket Analysis', page_icon='🛒', layout='wide')
st.markdown('''<style>
.stApp {background:#faf8f2;color:#18362e} [data-testid="stSidebar"]{background:#123e36}
[data-testid="stSidebar"] * {color:#fff!important}
h1,h2,h3 {color:#145b48!important} div[data-testid="stMetric"]{background:#fff;border:1px solid #dce8dd;border-radius:15px;padding:15px;border-top:4px solid #ed865b}
.stButton>button[kind="primary"]{background:#15836b;border:0}
</style>''', unsafe_allow_html=True)

@st.cache_data
def demo_data():
    rng=np.random.default_rng(35)
    products=['Bread','Butter','Milk','Cereal','Coffee','Biscuits','Eggs','Cheese','Pasta','Tomato Sauce','Diapers','Baby Wipes','Shampoo','Conditioner','Tea','Sugar','Rice','Beans']
    pairs=[('Bread','Butter'),('Milk','Cereal'),('Coffee','Biscuits'),('Diapers','Baby Wipes'),('Shampoo','Conditioner'),('Pasta','Tomato Sauce')]
    rows=[]
    for i in range(1,701):
        basket=set(rng.choice(products,size=int(rng.integers(1,5)),replace=False).tolist())
        if rng.random()<.65: basket.update(pairs[int(rng.integers(len(pairs)))])
        date=(pd.Timestamp('2026-01-01')+pd.Timedelta(days=int(rng.integers(0,180)))).date()
        for item in sorted(basket): rows.append({'transaction_id':f'ORD-{i:05d}','product':item,'quantity':int(rng.integers(1,4)),'unit_price':round(float(rng.uniform(3,65)),2),'date':str(date)})
    return pd.DataFrame(rows)

def baskets_from(df,order_col,product_col):
    work=df[[order_col,product_col]].dropna().copy()
    work[order_col]=work[order_col].astype(str).str.strip()
    work[product_col]=work[product_col].astype(str).str.strip()
    work=work[(work[order_col]!='')&(work[product_col]!='')]
    return [frozenset(items) for items in work.groupby(order_col,sort=False)[product_col].agg(lambda s:set(s)) if items]

def apriori(baskets,min_support=.03,max_len=3,max_candidates=150000):
    """Apriori with candidate limit to prevent accidental combinatorial explosions."""
    n=len(baskets)
    if not n:return {}
    threshold=max(1,int(np.ceil(min_support*n)))
    counts=Counter(item for basket in baskets for item in basket)
    frequent={frozenset([item]):count/n for item,count in counts.items() if count>=threshold}
    previous=set(frequent)
    for k in range(2,max_len+1):
        if len(previous)<2:break
        candidates=set()
        ordered=sorted(previous,key=lambda x:tuple(sorted(x)))
        for i,a in enumerate(ordered):
            for b in ordered[i+1:]:
                union=a|b
                if len(union)==k and all(frozenset(sub) in previous for sub in itertools.combinations(union,k-1)):
                    candidates.add(union)
                    if len(candidates)>max_candidates:raise ValueError('Too many candidate itemsets. Increase minimum support or lower maximum itemset size.')
        if not candidates:break
        new={c:sum(c.issubset(b) for b in baskets)/n for c in candidates}
        new={c:s for c,s in new.items() if s*n+1e-9>=threshold}
        frequent.update(new)
        previous=set(new)
    return frequent

def association_rules(frequent,min_confidence=.5,min_lift=1.0):
    records=[]
    for items,support in frequent.items():
        if len(items)<2:continue
        for size in range(1,len(items)):
            for subset in itertools.combinations(sorted(items),size):
                antecedent=frozenset(subset); consequent=items-antecedent
                a=frequent.get(antecedent,0); c=frequent.get(consequent,0)
                if not a or not c:continue
                confidence=support/a;lift=confidence/c
                if confidence>=min_confidence and lift>=min_lift:
                    records.append({'Antecedent':', '.join(sorted(antecedent)),'Consequent':', '.join(sorted(consequent)),'Support':support,'Confidence':confidence,'Lift':lift,'Leverage':support-a*c})
    return pd.DataFrame(records,columns=['Antecedent','Consequent','Support','Confidence','Lift','Leverage']).sort_values(['Lift','Confidence'],ascending=False).reset_index(drop=True) if records else pd.DataFrame(columns=['Antecedent','Consequent','Support','Confidence','Lift','Leverage'])

def csv_bytes(df):return df.to_csv(index=False).encode('utf-8-sig')

def html_report(metrics,rules,top):
    cards=''.join(f'<div class="card"><small>{html.escape(k)}</small><h2>{html.escape(str(v))}</h2></div>' for k,v in metrics.items())
    table=rules.head(100).to_html(index=False,escape=True,float_format=lambda x:f'{x:.3f}')
    top_table=top.head(30).to_html(index=False,escape=True)
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Retail Basket Report</title><style>body{{font:15px Arial;background:#faf8f2;color:#163e33;margin:40px}}.cards{{display:flex;gap:12px;flex-wrap:wrap}}.card{{background:white;padding:15px 22px;border-radius:12px;border-top:4px solid #ed865b}}table{{border-collapse:collapse;background:white;width:100%}}td,th{{padding:9px;border-bottom:1px solid #ddd;text-align:left}}th{{background:#16624d;color:white}}</style><h1>Retail Basket Analysis</h1><p>Generated {datetime.now():%Y-%m-%d %H:%M}</p><div class="cards">{cards}</div><h2>Top Products</h2>{top_table}<h2>Association Rules</h2>{table}<p>Association does not establish causation.</p></html>'''

st.title('🛒 Retail Basket Analysis')
st.caption('Market basket intelligence • Apriori frequent itemsets • Association rules')
with st.sidebar:
    st.header('⚙️ Analysis settings')
    uploaded=st.file_uploader('Upload CSV transactions',type=['csv'])
    st.caption('One row per order line. Required: transaction ID and product name.')
    if uploaded:
        try: data=pd.read_csv(uploaded)
        except Exception as exc: st.error(f'Cannot read CSV: {exc}');st.stop()
    else:data=demo_data();st.info('Using synthetic sample data')
    if data.empty or len(data.columns)<2:st.error('Dataset must contain rows and at least two columns.');st.stop()
    cols=list(data.columns)
    order_col=st.selectbox('Transaction ID column',cols,index=cols.index('transaction_id') if 'transaction_id' in cols else 0)
    product_col=st.selectbox('Product column',cols,index=cols.index('product') if 'product' in cols else min(1,len(cols)-1))
    qty_col=st.selectbox('Quantity column (optional)',['None']+cols,index=cols.index('quantity')+1 if 'quantity' in cols else 0)
    price_col=st.selectbox('Unit price column (optional)',['None']+cols,index=cols.index('unit_price')+1 if 'unit_price' in cols else 0)
    support=st.slider('Minimum support',.005,.30,.03,.005,format='%.3f')
    confidence=st.slider('Minimum confidence',.05,1.0,.40,.05)
    lift=st.slider('Minimum lift',.5,5.0,1.0,.1)
    max_len=st.slider('Maximum itemset size',2,4,3)
    st.caption('For large product catalogs, increase minimum support to reduce runtime.')

if order_col==product_col:st.error('Choose different transaction and product columns.');st.stop()
baskets=baskets_from(data,order_col,product_col)
if not baskets:st.error('No usable transactions found.');st.stop()
unique_products=len(set().union(*baskets)); basket_sizes=[len(b) for b in baskets]
counts=Counter(item for b in baskets for item in b)
top=pd.DataFrame(counts.most_common(),columns=['Product','Basket Count'])
top['Basket Share']=top['Basket Count']/len(baskets)
revenue=None
if qty_col!='None' and price_col!='None':
    q=pd.to_numeric(data[qty_col],errors='coerce');p=pd.to_numeric(data[price_col],errors='coerce')
    revenue=float((q.clip(lower=0)*p.clip(lower=0)).sum())
metrics={'Transactions':f'{len(baskets):,}','Unique products':f'{unique_products:,}','Avg. distinct items / basket':f'{np.mean(basket_sizes):.2f}','Revenue (if configured)':f'{revenue:,.2f}' if revenue is not None else 'N/A'}
a,b,c,d=st.columns(4)
for col,(label,value) in zip((a,b,c,d),metrics.items()):col.metric(label,value)
with st.spinner('Mining frequent itemsets and association rules...'):
    try: frequent=apriori(baskets,support,max_len)
    except ValueError as exc:st.error(str(exc));st.stop()
    rules=association_rules(frequent,confidence,lift)
frequent_df=pd.DataFrame([{'Itemset':', '.join(sorted(k)),'Size':len(k),'Support':v} for k,v in frequent.items()]).sort_values('Support',ascending=False) if frequent else pd.DataFrame(columns=['Itemset','Size','Support'])

tabs=st.tabs(['📊 Overview','🔗 Association Rules','🧺 Frequent Itemsets','💡 Recommendations','📤 Export & Data'])
with tabs[0]:
    left,right=st.columns(2)
    with left:
        st.subheader('Top products by basket frequency')
        st.plotly_chart(px.bar(top.head(15).sort_values('Basket Count'),x='Basket Count',y='Product',orientation='h',color_discrete_sequence=['#16856c']),use_container_width=True)
    with right:
        st.subheader('Distinct products per transaction')
        st.plotly_chart(px.histogram(x=basket_sizes,nbins=min(20,max(basket_sizes)),labels={'x':'Distinct products per basket','y':'Transactions'},color_discrete_sequence=['#ec8964']),use_container_width=True)
    st.subheader('Dataset preview');st.dataframe(data.head(150),use_container_width=True)
with tabs[1]:
    st.subheader(f'Association rules ({len(rules):,})')
    st.caption('Support = P(A and B); Confidence = P(B | A); Lift = Confidence / P(B). Lift above 1 suggests positive association.')
    if rules.empty:st.warning('No rules meet the selected thresholds. Lower support or confidence.')
    else:
        st.dataframe(rules.style.format({'Support':'{:.2%}','Confidence':'{:.2%}','Lift':'{:.2f}','Leverage':'{:.4f}'}),use_container_width=True)
        fig=px.scatter(rules,x='Support',y='Confidence',size='Lift',color='Lift',hover_data=['Antecedent','Consequent'],color_continuous_scale=['#f5b48b','#1a8b6f'])
        st.plotly_chart(fig,use_container_width=True)
with tabs[2]:
    st.subheader(f'Frequent itemsets ({len(frequent_df):,})')
    st.dataframe(frequent_df.style.format({'Support':'{:.2%}'}),use_container_width=True)
with tabs[3]:
    st.subheader('Potential cross-selling opportunities')
    if rules.empty:st.info('Adjust thresholds to generate recommendations.')
    else:
        for _,r in rules.head(12).iterrows():
            st.markdown(f"**{r['Antecedent']} → {r['Consequent']}** — Confidence **{r['Confidence']:.1%}**, lift **{r['Lift']:.2f}**")
        st.info('Test these ideas with controlled experiments. Associations do not prove that promotions will increase sales.')
with tabs[4]:
    st.subheader('Export analysis')
    st.download_button('Download association rules (CSV)',csv_bytes(rules),'association_rules.csv','text/csv')
    st.download_button('Download frequent itemsets (CSV)',csv_bytes(frequent_df),'frequent_itemsets.csv','text/csv')
    st.download_button('Download product frequency (CSV)',csv_bytes(top),'product_frequency.csv','text/csv')
    st.download_button('Download HTML report',html_report(metrics,rules,top).encode('utf-8'),'basket_report.html','text/html')
    st.download_button('Download source data (CSV)',csv_bytes(data),'transactions.csv','text/csv')
    st.caption('All analysis is computed locally by the running Streamlit server. Do not expose private transaction data through a public deployment.')
