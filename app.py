import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
st.set_page_config(page_title='EduPredict AI',page_icon='🎓',layout='wide')
st.title('EduPredict AI | Academic Success Lab')
st.caption('Linear and logistic regression from scratch • Interactive ML pipeline')
rng=np.random.default_rng(42)
n=400
X=np.column_stack([rng.uniform(0,8,n),rng.uniform(40,100,n),rng.uniform(0,100,n),rng.uniform(4,10,n)])
y=np.clip(10+4*X[:,0]+.25*X[:,1]+.3*X[:,2]+1.2*X[:,3]+rng.normal(0,7,n),0,100)
cols=['Study hours','Attendance (%)','Previous score','Sleep hours']
df=pd.DataFrame(X,columns=cols);df['Final score']=y
st.sidebar.header('Dataset')
f=st.sidebar.file_uploader('Upload CSV with the same column names',type='csv')
if f is not None:
    try: df=pd.read_csv(f)[cols+['Final score']].apply(pd.to_numeric,errors='coerce')
    except Exception: st.error('CSV must contain: '+', '.join(cols+['Final score']));st.stop()
else: st.info('Practice mode: synthetic dataset, not real student records.')
df=df.drop_duplicates().dropna(subset=['Final score']);df=df.replace([np.inf,-np.inf],np.nan).dropna(subset=['Final score'])
if len(df)<20: st.error('At least 20 valid rows required.');st.stop()
idx=np.random.default_rng(7).permutation(len(df)); cut=int(.8*len(df));tr,te=df.iloc[idx[:cut]],df.iloc[idx[cut:]]
med=tr[cols].median()
if med.isna().any(): st.error('Each feature needs valid training values.');st.stop()
a=tr[cols].fillna(med).to_numpy();b=te[cols].fillna(med).to_numpy();mu=a.mean(0);sd=a.std(0);sd[sd==0]=1
A=(a-mu)/sd;B=(b-mu)/sd;Y=tr['Final score'].to_numpy();T=te['Final score'].to_numpy();C=(Y<50).astype(float);D=(T<50).astype(float)
if len(np.unique(C))<2: st.warning('Training data contains only one risk class; risk estimates are not reliable.')
lr=st.sidebar.slider('Learning rate',.001,.1,.03);steps=st.sidebar.slider('Iterations',100,3000,1200,100)
def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-40,40)))
def fit(x,y,log=False):
    w=np.zeros(x.shape[1]);bias=0.;loss=[]
    for i in range(steps):
        p=x@w+bias;p=sigmoid(p) if log else p;e=p-y
        w-=lr*(x.T@e)/len(y);bias-=lr*e.mean()
        loss.append(float(-np.mean(y*np.log(np.clip(p,1e-10,1))+(1-y)*np.log(np.clip(1-p,1e-10,1)))) if log else float(np.mean(e**2)/2))
    return w,bias,loss
w,k,L=fit(A,Y);v,j,Q=fit(A,C,True);pred=B@w+k;prob=sigmoid(B@v+j);cls=prob>=.5
p1,p2,p3=st.tabs(['Prediction studio','Model evaluation','Data & pipeline'])
with p1:
    left,right=st.columns(2)
    with left:
        h=st.slider('Daily study hours',0.,12.,4.);att=st.slider('Attendance (%)',0.,100.,80.);prev=st.slider('Previous score',0.,100.,65.);sleep=st.slider('Sleep hours',0.,12.,7.)
    z=(np.array([h,att,prev,sleep])-mu)/sd
    with right:
        st.metric('Estimated final score',f'{np.clip(z@w+k,0,100):.1f}/100');risk=float(sigmoid(z@v+j));st.metric('Estimated failure probability',f'{risk:.1%}');st.progress(risk);st.write('Higher estimated risk' if risk>=.5 else 'Lower estimated risk');st.caption('Illustrative estimates only; not suitable for real academic decisions.')
with p2:
    c1,c2,c3=st.columns(3);c1.metric('MAE',f'{np.mean(abs(pred-T)):.2f}');c2.metric('RMSE',f'{np.sqrt(np.mean((pred-T)**2)):.2f}');c3.metric('Classification accuracy',f'{np.mean(cls==D):.1%}')
    fig,ax=plt.subplots();ax.scatter(T,pred,alpha=.6);ax.plot([0,100],[0,100],'--');ax.set(xlabel='Actual score',ylabel='Predicted score');st.pyplot(fig);plt.close(fig)
    st.write('Linear regression training loss');st.line_chart(L);st.write('Logistic regression training loss');st.line_chart(Q)
    st.write('Confusion matrix (positive = failure risk)');st.dataframe(pd.DataFrame([[sum((D==0)&(~cls)),sum((D==0)&cls)],[sum((D==1)&(~cls)),sum((D==1)&cls)]],index=['Actual pass','Actual fail'],columns=['Predicted pass','Predicted fail']))
with p3:
    st.write('CSV → cleaning → 80/20 split → training-only imputation and scaling → gradient descent → evaluation → live predictions')
    st.write(f'Training rows: {len(tr)} | Testing rows: {len(te)}');st.dataframe(df.head(20));st.download_button('Download practice dataset',df.to_csv(index=False),'students.csv');st.dataframe(pd.DataFrame({'Feature':cols,'Linear weight':w,'Logistic weight':v}));st.write('Bias terms:',float(k),float(j))
