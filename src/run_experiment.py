"""Reproducible two-dataset classification experiment, inference and figures."""
import argparse
import gzip
import json
import os
import platform
import random
import struct
import time
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import stats
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from infer_utils import metric, metric_ci, paired_bootstrap, mcnemar, delong_auc, holm, wilson

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
SEEDS=(42,43,44,45,46)
METRICS=('Accuracy','Macro-F1','AUC','AP')


def idx_read(path, ndim):
    with gzip.open(path,'rb') as f:
        magic, = struct.unpack('>I', f.read(4))
        if magic != (2051 if ndim == 3 else 2049):
            raise ValueError(f'Invalid Fashion-MNIST IDX header: {path}')
        shape=struct.unpack('>'+'I'*ndim,f.read(4*ndim))
        data=np.frombuffer(f.read(),dtype=np.uint8)
    return data.reshape(shape)


def datasets():
    path=ROOT/'data'/'fashion'
    images=idx_read(path/'train-images-idx3-ubyte.gz',3)
    labels=idx_read(path/'train-labels-idx1-ubyte.gz',1)
    images_test=idx_read(path/'t10k-images-idx3-ubyte.gz',3)
    labels_test=idx_read(path/'t10k-labels-idx1-ubyte.gz',1)
    if (images.shape, labels.shape, images_test.shape, labels_test.shape) != ((60000,28,28),(60000,),(10000,28,28),(10000,)):
        raise ValueError('Fashion-MNIST sample counts do not match publisher counts')
    train_f, val_f=train_test_split(np.arange(60000), test_size=10000, random_state=2026, stratify=labels)
    OUT.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(OUT/'split_fashion.npz', train=train_f,val=val_f,test=np.arange(10000))
    fdata=(images.reshape(-1,784).astype('float32')/255,
           labels, images_test.reshape(-1,784).astype('float32')/255, labels_test,
           train_f,val_f)
    credit=pd.read_excel(ROOT/'data'/'credit'/'default of credit card clients.xls',sheet_name='Data',header=1)
    assert credit.shape == (30000,25)
    y=credit['default payment next month'].to_numpy(dtype=np.int64)
    x=credit.drop(columns=['ID','default payment next month']).to_numpy(dtype=np.float32)
    train_v,test_c=train_test_split(np.arange(30000),test_size=.2,random_state=2026,stratify=y)
    train_c,val_c=train_test_split(train_v,test_size=.25,random_state=2026,stratify=y[train_v])
    np.savez_compressed(OUT/'split_credit.npz',train=train_c,val=val_c,test=test_c)
    assert not (set(train_c)&set(val_c) or set(train_c)&set(test_c) or set(val_c)&set(test_c))
    cdata=(x,y,train_c,val_c,test_c)
    return fdata,cdata


def build_model(kind,seed):
    if kind=='Logistic':
        return SGDClassifier(loss='log_loss',alpha=.0001,max_iter=50,tol=.001,
                             early_stopping=True,n_iter_no_change=4,
                             validation_fraction=.1,average=True,random_state=seed)
    return MLPClassifier(hidden_layer_sizes=(64,),activation='relu',solver='adam',
                         alpha=.0005,batch_size=256,learning_rate_init=.001,
                         max_iter=18,early_stopping=True,n_iter_no_change=4,
                         validation_fraction=.1,random_state=seed)


def train(fdata,cdata):
    xf,yf,xf_test,yf_test,tf,vf=fdata
    xc,yc,tc,vc,sc=cdata
    all_metrics=[]
    for dataset in ('FashionMNIST','Credit'):
        if dataset=='FashionMNIST':
            x_train,y_train,x_test,y_test=xf[tf],yf[tf],xf_test,yf_test
            test_ids=np.arange(len(y_test))
        else:
            scaler=StandardScaler()
            x_train=scaler.fit_transform(xc[tc]).astype('float32')
            x_test=scaler.transform(xc[sc]).astype('float32')
            y_train,y_test=yc[tc],yc[sc]
            test_ids=sc
        for seed in SEEDS:
            np.random.seed(seed);random.seed(seed)
            for model_name in ('Logistic','MLP'):
                t0=time.time()
                model=build_model(model_name,seed)
                model.fit(x_train,y_train)
                prob=model.predict_proba(x_test).astype('float32')
                pred=model.classes_[np.argmax(prob,axis=1)]
                assert np.array_equal(model.classes_,np.arange(prob.shape[1]))
                assert np.allclose(prob.sum(axis=1),1,atol=1e-5)
                target=OUT/f'{dataset}_{seed}_{model_name}.npz'
                np.savez_compressed(target,y=y_test,pred=pred,prob=prob,index=test_ids)
                row={'dataset':dataset,'seed':seed,'model':model_name,'seconds':round(time.time()-t0,2),
                     'train_n':len(y_train),'test_n':len(y_test),'iterations':getattr(model,'n_iter_',None)}
                row.update({name:metric(y_test,pred,prob,name) for name in METRICS})
                row['Kappa']=metric(y_test,pred,prob,'Kappa')
                all_metrics.append(row)
                pd.DataFrame(all_metrics).to_csv(OUT/'all_seed_metrics.csv',index=False)
                print(f"TRAIN {dataset} seed={seed} {model_name} elapsed={row['seconds']:.1f}s "+
                      f"Acc={row['Accuracy']:.4f} macroF1={row['Macro-F1']:.4f}",flush=True)


def get(dataset,seed,model):
    with np.load(OUT/f'{dataset}_{seed}_{model}.npz') as d:
        return {name:d[name] for name in d.files}


def inference():
    rows_ci=[];tests=[];curves=[]
    for dataset in ('FashionMNIST','Credit'):
        A=get(dataset,42,'Logistic');B=get(dataset,42,'MLP')
        y=A['y'];assert np.array_equal(y,B['y']) and np.array_equal(A['index'],B['index'])
        for model_name,data in (('Logistic',A),('MLP',B)):
            for j,name in enumerate(METRICS):
                estimate,low,high=metric_ci(y,data['pred'],data['prob'],name,
                                            np.random.default_rng(1200+j+(0 if model_name=='Logistic' else 50)),repeats=1000)
                rows_ci.append({'dataset':dataset,'seed':42,'model':model_name,'metric':name,
                                'estimate':estimate,'low95':low,'high95':high,
                                'interval':'Wilson' if name=='Accuracy' else 'stratified percentile bootstrap B=1000'})
        b,c,chi2,pm,dacc=mcnemar(y,A['pred'],B['pred'])
        wilson_diff=paired_bootstrap(y,A['pred'],A['prob'],B['pred'],B['prob'],'Accuracy',
                                     np.random.default_rng(2200),repeats=999)
        tests.append(dict(dataset=dataset,metric='Accuracy',method='Exact McNemar',b=b,c=c,statistic=chi2,
                          effect=dacc,low95=wilson_diff[1],high95=wilson_diff[2],p_raw=pm))
        for j,name in enumerate(('Macro-F1','AUC','AP')):
            effect,low,high,p=paired_bootstrap(y,A['pred'],A['prob'],B['pred'],B['prob'],name,
                                               np.random.default_rng(3300+j),repeats=999)
            tests.append(dict(dataset=dataset,metric=name,method='Paired randomization + paired bootstrap CI',
                              b=np.nan,c=np.nan,statistic=np.nan,effect=effect,low95=low,high95=high,p_raw=p))
        if dataset=='Credit':
            test_y=y;sa=A['prob'][:,1];sb=B['prob'][:,1];label='positive class'
        else:
            # Prespecified shirt-v-rest one-dimensional ROC; macro-OVR AUC uses paired bootstrap above.
            test_y=(y==6).astype(int);sa=A['prob'][:,6];sb=B['prob'][:,6];label='class 6 shirt vs rest'
        delta,lo,hi,p,z=delong_auc(test_y,sa,sb)
        tests.append(dict(dataset=dataset,metric=f'DeLong AUC ({label})',method='Paired DeLong',
                          b=np.nan,c=np.nan,statistic=z,effect=delta,low95=lo,high95=hi,p_raw=p))
        # Empirical detection probability and Wilson precision conditional on this held-out pool.
        for n in (100,200,500,1000,2000,5000,10000):
            if n>len(y):continue
            rng=np.random.default_rng(50000+n+(0 if dataset=='Credit' else 100000))
            widths=[];reject=[]
            for r in range(200):
                idx=rng.choice(len(y),size=n,replace=False)
                yy=y[idx];aa=A['pred'][idx];bb=B['pred'][idx]
                low,high=wilson(int((bb==yy).sum()),n)
                widths.append(high-low)
                reject.append(mcnemar(yy,aa,bb)[3]<.05)
            curves.append({'dataset':dataset,'n':n,'wilson_width_mean':np.mean(widths),
                           'detection_fraction':np.mean(reject),'resamples':200})
    pd.DataFrame(rows_ci).to_csv(OUT/'main_ci.csv',index=False)
    tests=pd.DataFrame(tests)
    tests['p_holm']=holm(tests.p_raw.to_numpy())
    tests.to_csv(OUT/'comparisons.csv',index=False)
    pd.DataFrame(curves).to_csv(OUT/'sample_size.csv',index=False)
    # Prior-shift sensitivity: fixed test predictions, within-class resampling only.
    y=get('Credit',42,'Logistic')['y'];A=get('Credit',42,'Logistic');B=get('Credit',42,'MLP')
    rng=np.random.default_rng(999);scenarios=[]
    for prevalence in (.05,.22,.50):
        n=5000
        pos=rng.choice(np.flatnonzero(y==1),size=int(n*prevalence),replace=True)
        neg=rng.choice(np.flatnonzero(y==0),size=n-len(pos),replace=True)
        ids=np.r_[pos,neg]
        for model_name,data in (('Logistic',A),('MLP',B)):
            row={'prevalence':prevalence,'model':model_name}
            row.update({name:metric(y[ids],data['pred'][ids],data['prob'][ids],name)
                        for name in ('Accuracy','Kappa','Macro-F1','AP')})
            scenarios.append(row)
    pd.DataFrame(scenarios).to_csv(OUT/'prevalence_sensitivity.csv',index=False)
    details=[]
    for dataset,cls in (('FashionMNIST',6),('Credit',1)):
        for model in ('Logistic','MLP'):
            data=get(dataset,42,model)
            yy,pp=data['y'],data['pred']
            precision,recall,f1,_=precision_recall_fscore_support(yy,pp,labels=[cls],zero_division=0)
            details.append({'dataset':dataset,'model':model,'class':cls,
                            'precision':precision[0],'recall':recall[0],'f1':f1[0],
                            'tp':int(((yy==cls)&(pp==cls)).sum()),
                            'fp':int(((yy!=cls)&(pp==cls)).sum()),
                            'fn':int(((yy==cls)&(pp!=cls)).sum())})
    pd.DataFrame(details).to_csv(OUT/'class_diagnostics.csv',index=False)


def plots():
    df=pd.read_csv(OUT/'sample_size.csv')
    fig,ax=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
    for dataset,sub in df.groupby('dataset'):
        ax[0].plot(sub.n,sub.wilson_width_mean,'o-',label=dataset)
        ax[1].plot(sub.n,sub.detection_fraction,'o-',label=dataset)
    ax[0].set(xlabel='Held-out sample size n',ylabel='Mean 95% Wilson CI width',xscale='log',title='Estimation precision')
    ax[1].set(xlabel='Held-out sample size n',ylabel='Fraction with McNemar p < 0.05',xscale='log',ylim=(0,1.03),title='Conditional detection fraction')
    ax[1].axhline(.8,color='.4',linestyle='--',linewidth=1,label='80% target')
    for a in ax:a.grid(alpha=.22);a.legend(fontsize=8)
    fig.savefig(OUT/'sample_size.png',dpi=210,bbox_inches='tight')
    plt.close(fig)
    df=pd.read_csv(OUT/'main_ci.csv')
    fig,axes=plt.subplots(2,2,figsize=(10,6.3),layout='constrained')
    # Keep axes fixed by dataset (rows) and metric pair (columns).
    for i,dataset in enumerate(('FashionMNIST','Credit')):
        for j,metric_pair in enumerate((('Accuracy','Macro-F1'),('AUC','AP'))):
            a=axes[i,j]
            subset=df[(df.dataset==dataset)&df.metric.isin(metric_pair)]
            labels=[]
            for k,(_,r) in enumerate(subset.iterrows()):
                a.errorbar(r['estimate'],k,xerr=[[r['estimate']-r['low95']],[r['high95']-r['estimate']]],fmt='o',capsize=3)
                labels.append(r['model']+' '+r['metric'])
            a.set(yticks=range(len(labels)),yticklabels=labels,xlabel='Estimate and 95% CI',title=dataset)
            a.grid(axis='x',alpha=.2)
    fig.savefig(OUT/'estimates.png',dpi=210,bbox_inches='tight');plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=('train','inference','all'),default='all')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.stage in ('train','all'):
        f,c=datasets();train(f,c)
    if args.stage in ('inference','all'):
        inference();plots()
    environment={'python':platform.python_version(),'platform':platform.platform(),
                 'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,
                 'scikit_learn':sklearn.__version__,'seeds':list(SEEDS),'split_seed':2026}
    (OUT/'environment.json').write_text(json.dumps(environment,indent=2),encoding='utf-8')
    print('DONE',flush=True)


if __name__=='__main__':main()
