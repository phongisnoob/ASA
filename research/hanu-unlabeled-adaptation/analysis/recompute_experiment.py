"""Recompute ROC-AUC, PR-AUC, PER and paired contrasts of arms A/B/C/D/L from the raw phone scores.

    python recompute_experiment.py COLAB_RAW_DIR OUT_DIR

Writes experiment_summary.json (aggregates only). Inputs are private and stay outside the repository.
Speaker bootstrap: AUC is rebuilt from a speaker-by-speaker Mann-Whitney matrix, B = 20,000.
"""
import itertools
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

Q, OUT = sys.argv[1].rstrip('/') + '/', sys.argv[2].rstrip('/') + '/'

S=['eval_600','gmu','l2arctic_6spk','epadb_test']; rng=np.random.default_rng(20270101)
ph=pd.read_csv(Q+'phones.csv',usecols=['sample_id','phone_index','label','word_index','word'],low_memory=False); ph=ph[ph.label.notna()]
s=pd.read_parquet(Q+'scores.parquet',filters=[('set','in',S)]); s['k']=s.config+s.seed.astype(str)
w=s.pivot(index=['set','speaker_id','sample_id','phone_index','phone'],columns='k',values='logit').reset_index().merge(ph,on=['sample_id','phone_index']); w['y']=w.label!='correct'
def U(y,x,g):
    G=np.unique(g); M=np.zeros((len(G),)*2); neg=[np.sort(x[(g==b)&~y]) for b in G]
    for i,a in enumerate(G):
        p=x[(g==a)&y]
        for j,n in enumerate(neg): M[i,j]=(np.searchsorted(n,p,'left')+np.searchsorted(n,p,'right')).sum()/2
    return M,np.array([(y&(g==a)).sum() for a in G]),np.array([(~y&(g==a)).sum() for a in G])
def ap(y,x):
    o=np.argsort(-x,kind='stable'); yy=y[o]; e=np.r_[x[o][1:]!=x[o][:-1],True]; tp=np.cumsum(yy)[e]; n=np.flatnonzero(e)+1; return (np.diff(tp,prepend=0)*tp/n).sum()/y.sum()
def within(y,x,c):
    num=den=0
    for k in np.unique(c):
        m=c==k; P=y[m].sum(); N=m.sum()-P
        if P and N: num+=(rankdata(x[m])[y[m]].sum()-P*(P+1)/2); den+=P*N
    return num/den
def tpr(y,x,f): t=np.quantile(x[~y],1-f); return (x[y]>t).mean()
refs=json.load(open(Q+'refs.json',encoding='utf8')); dec=pd.read_parquet(Q+'decodes.parquet',filters=[('set','in',S)])
def ed(r,h):
    row=list(range(len(h)+1))
    for i,a in enumerate(r,1):
        p,row[0]=row[0],i
        for j,b in enumerate(h,1): p,row[j]=row[j],min(p+(a!=b),row[j]+1,row[j-1]+1)
    return row[-1]
dec=dec[[bool(refs.get(x)) and '<unk>' not in refs[x] for x in dec.sample_id]]
z=lambda l:[a for a in l if a.upper() not in('SIL','SP','SPN','')]
dec['n']=[len(z(refs[x])) for x in dec.sample_id]; dec['e']=[ed(z(refs[x]),z((p or '').split())) for x,p in zip(dec.sample_id,dec.phones)]
out={}
for st in S:
    d=w[w.set==st]; y=d.y.values; g=d.speaker_id.values; G=np.unique(g); k=len(G); r=out[st]={'phones':len(d),'errors':int(y.sum()),'speakers':k,'utterances':int(d.sample_id.nunique())}
    seeds=(42,52,62); MU={}; spkauc={}
    for c in 'ABCDL':
        R=[]; 
        for sd in seeds:
            x=d[c+str(sd)].values.astype(float); M,P,N=U(y,x,g); MU[c,sd]=M; spkauc[c,sd]=np.diag(M)/(P*N)
            e=dec[(dec.set==st)&(dec.config==c)&(dec.seed==sd)]
            R.append(dict(auc=M.sum()/P.sum()/N.sum(),pr=ap(y,x),per=100*e.e.sum()/e.n.sum(),within=within(y,x,d.phone.values),tpr05=tpr(y,x,.05),tpr10=tpr(y,x,.10)))
        r[c]={m:[round(q[m],5) for q in R]+[round(float(np.mean([q[m] for q in R])),5),round(float(np.std([q[m] for q in R],ddof=1)),5)] for m in R[0]}
        e6=w[w.set=='eval_600']; cut={sd:np.quantile(e6[c+str(sd)].values[~e6.y.values],.95) for sd in seeds}
        fr=np.mean([[(d[c+str(sd)].values[(g==b)&~y]>cut[sd]).mean() for b in G] for sd in seeds],0)
        r[c]['frr_at_eval600_5pct_cut']=dict(mean_speakers=round(float(fr.mean()),4),min=round(float(fr.min()),4),max=round(float(fr.max()),4),sd=round(float(fr.std(ddof=1)),4))
    W=rng.multinomial(k,[1/k]*k,size=20000).astype(float); den=(W@P)*(W@N)
    f=lambda M:np.einsum('bi,ij,bj->b',W,M,W)/den
    for a,b in ('CL','CB','CA','CD','LA','LB','LD'):
        D=np.array([f(MU[a,x]-MU[b,x]) for x in seeds]); sd=np.array([r[a]['auc'][i]-r[b]['auc'][i] for i in range(3)])
        pick=rng.integers(0,3,(20000,3)); two=D[pick,np.arange(20000)[:,None]].mean(1)
        ds=np.mean([spkauc[a,x]-spkauc[b,x] for x in seeds],0)
        if k<=12: sg=np.array(list(itertools.product((1,-1),repeat=k))); p=float((np.abs(sg@ds)>=abs(ds.sum())-1e-12).mean())
        r[a+'-'+b]=dict(per_seed=sd.round(5).tolist(),mean=float(sd.mean()),seed_sd=float(sd.std(ddof=1)),ci_speaker=np.percentile(D.mean(0),[2.5,97.5]).round(5).tolist(),ci_speaker_seed=np.nanpercentile(two,[2.5,97.5]).round(5).tolist(),speaker_mean=float(ds.mean()),speaker_sd=float(ds.std(ddof=1)),pos_speakers=int((ds>0).sum()),signflip_p=p,
          **{'d_'+m:[round(r[a][m][i]-r[b][m][i],5) for i in range(4)] for m in('pr','per','within','tpr05','tpr10')})
        pe=[]
        for sd0 in seeds:
            q=dec[(dec.set==st)&(dec.seed==sd0)]; q=q[q.config.isin([a,b])].assign(v=lambda t:np.where(t.config==a,t.e,-t.e)); pe.append(q.groupby('speaker_id').v.sum().reindex(G).fillna(0).values)
        nn=dec[(dec.set==st)&(dec.seed==42)&(dec.config=='A')].groupby('speaker_id').n.sum().reindex(G).fillna(0).values
        with np.errstate(all='ignore'): r[a+'-'+b]['ci_per_speaker']=np.nanpercentile(100*(W@np.mean(pe,0))/(W@nn),[2.5,97.5]).round(4).tolist()
    # noise floor: same arm, different seeds
    r['same_arm_seed_gap']={c:round(float(np.mean([abs(r[c]['auc'][i]-r[c]['auc'][j]) for i,j in((0,1),(0,2),(1,2))])),5) for c in 'ABCDL'}
    # seed-ensembles
    for c in 'ABCDL':
        x=d[[c+str(q) for q in seeds]].mean(axis=1).values; r.setdefault('ensemble_auc',{})[c]=round(float(U(y,x,np.zeros(len(y)))[0][0,0]/(y.sum()*(~y).sum())),5)
with open(OUT + 'experiment_summary.json', 'w', encoding='utf-8', newline='\n') as fh:
    json.dump(out, fh, indent=1, default=float)
