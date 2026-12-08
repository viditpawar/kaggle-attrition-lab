import numpy as np, pandas as pd, itertools, warnings
from sklearn.metrics import roc_auc_score as auc
from attrition import data
warnings.filterwarnings("ignore")
ds=data.load(with_original=False); tr=ds.train.copy()
B=pd.read_parquet("artifacts/oof/B0003.parquet")
tr=tr.merge(B[["id","fold","pred"]],on="id").reset_index(drop=True)
y=tr.attrition.values.astype(float); p=np.clip(tr.pred.values,1e-6,1-1e-6); fold=tr.fold.values
r=y-p; v=p*(1-p); lg=np.log(p/(1-p))
cats=list(ds.categorical); nums=list(ds.numeric); feats=nums+cats
print("n",len(tr),"AUC",auc(y,p),"mean y",y.mean(),"mean p",p.mean(),"nums",len(nums),"cats",len(cats))
def binf(c,q=20,maxu=60):
    s=tr[c]
    if c in cats: return s.astype(str)
    if s.nunique()<=maxu: return s.astype(str).str.zfill(8)
    return pd.qcut(s,q,duplicates="drop").astype(str)
def bins8(c):
    s=tr[c]
    if c in cats: return s.astype(str)
    if s.nunique()<=8: return s.astype(str)
    return pd.qcut(s,8,duplicates="drop").astype(str)
def cellstats(g):
    d=pd.DataFrame({"g":g,"r":r,"v":v}).groupby("g").agg(n=("r","size"),sr=("r","sum"),sv=("v","sum"),mr=("r","mean"))
    d["z"]=d.sr/np.sqrt(d.sv); return d
def cvcorr(g,shrink=0.0):
    """logit-shift per cell estimated on other folds, applied to fold k; returns AUC"""
    out=lg.copy(); g=pd.Series(g.values)
    for k in np.unique(fold):
        m=fold!=k
        d=pd.DataFrame({"g":g[m],"r":r[m],"v":v[m]}).groupby("g").agg(sr=("r","sum"),sv=("v","sum"),n=("r","size"))
        sh=(d.sr/(d.sv+shrink)); sh=sh.where(d.n>=100,0)
        out[~m]=lg[~m]+g[~m].map(sh).fillna(0).values
    return auc(y,out)
base=auc(y,p); print("base",base)
# 1
rows=[]
for c in feats:
    d=cellstats(binf(c)); d=d[d.n>=500]
    for lev,rw in d.iterrows(): rows.append((c,lev,int(rw.n),rw.mr,rw.z))
t1=pd.DataFrame(rows,columns=["feat","cell","n","mean_r","z"]); t1["a"]=t1.z.abs()
print("\n#1 top cells\n",t1.sort_values("a",ascending=False).head(15).drop(columns="a").to_string(index=False))
print("cells tested",len(t1),"|z|>3:",(t1.a>3).sum(),"expected ~",len(t1)*0.0027)
s1=[]
for c in feats:
    s1.append((c,cvcorr(binf(c))-base))
s1=pd.DataFrame(s1,columns=["feat","dAUC_cv"]).sort_values("dAUC_cv",ascending=False)
print("\n#1 single-feature CV correction dAUC\n",s1.head(8).to_string(index=False)); print("sum all",s1.dAUC_cv.sum(),"min",s1.dAUC_cv.min())
# 2
B8={c:bins8(c) for c in feats}; rows=[]
for a,b in itertools.combinations(feats,2):
    g=B8[a]+"|"+B8[b]; d=cellstats(g); d=d[d.n>=300]
    st=(d.z**2).sum(); df=len(d)
    w=d.reindex(d.z.abs().sort_values(ascending=False).index).iloc[0]
    rows.append((a,b,st,df,(st-df)/np.sqrt(2*df),w.name,int(w.n),w.mr,w.z))
t2=pd.DataFrame(rows,columns=["a","b","chi2","df","std_excess","worst_cell","n","mean_r","z"]).sort_values("std_excess",ascending=False)
print("\n#2 pairs (351)\n",t2.head(15).to_string(index=False)); print("median std_excess",t2.std_excess.median(),"max",t2.std_excess.max())
tp=[]
for a,b in t2.head(5)[["a","b"]].values:
    g=B8[a]+"|"+B8[b]; tp.append((a,b,cvcorr(g)-base))
print("top5 pair CV dAUC",tp)
rows=[]
for a,b in t2.head(5)[["a","b"]].values:
    for c in feats:
        if c in(a,b): continue
        g=B8[a]+"|"+B8[b]+"|"+B8[c]; d=cellstats(g); d=d[d.n>=300]
        if len(d)<5: continue
        st=(d.z**2).sum(); df=len(d); w=d.reindex(d.z.abs().sort_values(ascending=False).index).iloc[0]
        rows.append((a,b,c,(st-df)/np.sqrt(2*df),df,w.name,int(w.n),w.mr,w.z))
t3=pd.DataFrame(rows,columns=["a","b","c","std_excess","ncell","worst","n","mean_r","z"]).sort_values("std_excess",ascending=False)
print("\n#2 triples\n",t3.head(10).to_string(index=False))
# 3
def profile(mask,name):
    print(f"\n#3 {name} n={mask.sum()}")
    rest=~mask; rows=[]
    for c in nums:
        s=tr[c].astype(float); sd=s.std(); rows.append((c,(s[mask].mean()-s[rest].mean())/sd))
    for c in cats:
        sh=tr.loc[mask,c].value_counts(normalize=True); sr=tr.loc[rest,c].value_counts(normalize=True)
        for lev in sh.index: rows.append((f"{c}={lev}",(sh[lev]-sr.get(lev,0))/np.sqrt(sr.get(lev,.01)*(1-sr.get(lev,.01)))))
    d=pd.DataFrame(rows,columns=["f","smd"]); d["a"]=d.smd.abs(); print(d.sort_values("a",ascending=False).head(8).drop(columns="a").to_string(index=False))
pos=(y==1)&(p<=np.quantile(p[y==1],0.0)+1e9)  # placeholder
lowcut=np.quantile(p,0.10); hicut=np.quantile(p,0.95)
profile((y==1)&(p<=lowcut),"positives in lowest 10% of p"); profile((y==0)&(p>=hicut),"negatives in top 5% of p")
print("pos in bottom10%:",((y==1)&(p<=lowcut)).sum(),"of",(p<=lowcut).sum(),"neg in top5%:",((y==0)&(p>=hicut)).sum(),"of",(p>=hicut).sum())
# 4
mem=open("artifacts/logs/bank_kept.txt").read().split()
M=[]
for m in mem:
    o=pd.read_parquet(f"artifacts/oof/{m}.parquet").set_index("id").pred.reindex(tr.id).values
    o=np.clip(o,1e-6,1-1e-6); M.append(np.log(o/(1-o)))
M=np.array(M); print("\n#4 members",M.shape)
sdm=M.std(0); dec=pd.qcut(sdm,10,labels=False)
rows=[]
for k in range(10):
    m=dec==k; d=cellstats(pd.Series(np.zeros(m.sum()))) if False else None
    rows.append((k,m.sum(),sdm[m].mean(),auc(y[m],p[m]),r[m].mean(),r[m].sum()/np.sqrt(v[m].sum()),y[m].mean(),p[m].mean()))
print(pd.DataFrame(rows,columns=["dec","n","mean_sd","AUC","mean_r","z","ymean","pmean"]).to_string(index=False))
print("corr(sd, |r|)",np.corrcoef(sdm,np.abs(r))[0,1],"corr(sd,p(1-p))",np.corrcoef(sdm,v)[0,1])
hi=sdm>=np.quantile(sdm,0.8); rows=[]
for c in feats:
    g=binf(c); d=pd.DataFrame({"g":g[hi],"r":r[hi],"v":v[hi]}).groupby("g").agg(n=("r","size"),sr=("r","sum"),sv=("v","sum")); d=d[d.n>=150]
    for lev,rw in d.iterrows(): rows.append((c,lev,int(rw.n),rw.sr/rw.n,rw.sr/np.sqrt(rw.sv)))
d=pd.DataFrame(rows,columns=["feat","cell","n","mean_r","z"]); d["a"]=d.z.abs()
print("top-quintile-disagreement cells\n",d.sort_values("a",ascending=False).head(6).drop(columns="a").to_string(index=False))
# 5
ind={}
for c in nums:
    s=tr[c].astype(float); ind[f"round_{c}"]=(s==s.round()).astype(int) if s.dtype!=int and tr[c].dtype.kind=="f" else None
ind={k:v_ for k,v_ in ind.items() if v_ is not None}
fl=[c for c in nums if tr[c].dtype.kind=="f"]
ind["n_integer_valued_floats"]=sum((tr[c]==tr[c].round()).astype(int) for c in fl)
ind["n_zero_nums"]=sum((tr[c]==0).astype(int) for c in nums)
ind["n_x5_nums"]=sum(((tr[c]%5==0)&(tr[c]!=0)).astype(int) for c in nums)
ind["yac_gt_twy"]=(tr.years_at_company>tr.total_working_years).astype(int)
ind["twy_gt_age_minus18"]=(tr.total_working_years>tr.age-18).astype(int)
ind["yac_gt_age_minus18"]=(tr.years_at_company>tr.age-18).astype(int)
ind["ysp_gt_yac"]=(tr.years_since_promotion>tr.years_at_company).astype(int)
ind["gap_twy_yac_bin"]=pd.qcut((tr.total_working_years-tr.years_at_company).rank(method="first"),5,labels=False)
ind["inc_per_level_bin"]=pd.qcut((tr.monthly_income/tr.job_level).rank(method="first"),10,labels=False)
ind["burn_hi_ot_lo"]=((tr.burnout_score>tr.burnout_score.median())&(tr.overtime_hours_per_week<tr.overtime_hours_per_week.median())).astype(int)
ind["burn_lo_ot_hi"]=((tr.burnout_score<tr.burnout_score.median())&(tr.overtime_hours_per_week>tr.overtime_hours_per_week.median())).astype(int)
ind["burn_hi_wlb_hi"]=((tr.burnout_score>tr.burnout_score.median())&(tr.work_life_balance_score>tr.work_life_balance_score.median())).astype(int)
ind["perf_vs_review_bin"]=pd.qcut((tr.last_review_score-tr.performance_rating).rank(method="first"),5,labels=False)
ind["hike_vs_review_bin"]=pd.qcut((tr.salary_hike_pct-tr.last_review_score).rank(method="first"),5,labels=False)
# duplicates
key=tr[feats].astype(str).agg("|".join,axis=1); dup=key.map(key.value_counts()); ind["dup_vector"]=(dup>1).astype(int)
print("\n#5 duplicates: rows in dup groups",(dup>1).sum())
rows=[]
for k,s in ind.items():
    d=cellstats(s.astype(str)); 
    for lev,rw in d.iterrows():
        if rw.n>=200: rows.append((k,lev,int(rw.n),rw.mr,rw.z))
t5=pd.DataFrame(rows,columns=["ind","level","n","mean_r","z"]); t5["a"]=t5.z.abs()
print(t5.sort_values("a",ascending=False).head(14).drop(columns="a").to_string(index=False)); print("levels tested",len(t5),"|z|>3",(t5.a>3).sum())
gd=tr.assign(k=key,dup=dup)[dup>1]
if len(gd):
    gg=gd.groupby("k").attrition.agg(["size","mean"]); print("dup groups",len(gg),"mixed-label groups",((gg["mean"]>0)&(gg["mean"]<1)).sum(),"mean r in dup rows",r[dup>1].mean())
for k in ["n_integer_valued_floats","n_zero_nums","n_x5_nums"]:
    print(k,"corrcoef with r",np.corrcoef(ind[k],r)[0,1])
cvr=[(k,cvcorr(s.astype(str))-base) for k,s in ind.items()]
print("#5 CV dAUC per indicator (top5)",sorted(cvr,key=lambda x:-x[1])[:5])
# 6 residual GBM upper bound
import lightgbm as lgb
X=tr[feats].copy(); X["lg"]=lg
for c in cats: X[c]=X[c].astype("category")
for name,params in [("d2",dict(num_leaves=4,max_depth=2,n_estimators=150)),("d3",dict(num_leaves=8,max_depth=3,n_estimators=150))]:
    out=lg.copy()
    for k in np.unique(fold):
        m=fold!=k
        mdl=lgb.LGBMClassifier(learning_rate=0.01,min_child_samples=300,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,reg_lambda=50,verbose=-1,**params)
        mdl.fit(X[m].drop(columns="lg"),y[m],init_score=lg[m])
        out[~m]=lg[~m]+mdl.predict(X[~m].drop(columns="lg"),raw_score=True)
    print("#6 residual-GBM",name,"AUC",auc(y,out),"d",auc(y,out)-base,"per-fold d",[round(auc(y[fold==k],out[fold==k])-auc(y[fold==k],p[fold==k]),5) for k in np.unique(fold)])
# oracle size reference: global recalibration is rank-neutral; slice-wise
print("per-fold base",[round(auc(y[fold==k],p[fold==k]),5) for k in np.unique(fold)])
# top-cells combined correction (all 20-bin singles at once)
