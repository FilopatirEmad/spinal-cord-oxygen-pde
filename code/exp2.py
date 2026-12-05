from cordpde import *
import json, itertools, time
h=0.1; m,u,v,ang=section(120,h); L,_=build(m,h*0.1)
rows_idx=np.where(m.any(1))[0]; cols_idx=np.where(m.any(0))[0]
rho=fstar(10)/P['f0']
def cell_labels(n):
    lab=np.zeros(m.shape,int)
    rr=np.array_split(rows_idx,n); cc=np.array_split(cols_idx,n)
    for i,r in enumerate(rr):
        for j,c in enumerate(cc): lab[np.ix_(r,c)]=i*n+j
    return lab
labs={n:cell_labels(n) for n in (1,2,4)}
def field(rng,cv,Lc):
    z=ndi.gaussian_filter(rng.standard_normal(m.shape),Lc/h,mode='wrap'); z=(z-z[m].mean())/z[m].std()
    s=np.sqrt(np.log(1+cv**2)); return np.exp(s*z-s*s/2)
def rescale(q,n):
    out=q.copy(); lab=labs[n]
    for c in np.unique(lab[m]):
        sel=m&(lab==c); out[sel]=q[sel]/q[sel].mean()
    return out
R=100; res=[]; t0=time.time()
for cv,Lc in itertools.product((0.2,0.4,0.6),(0.5,1.0,2.0)):
    rng=np.random.default_rng(int(cv*100)*1000+int(Lc*10))
    store={n:[] for n in (1,2,4)}
    for r in range(R):
        q0=field(rng,cv,Lc)
        for n in (1,2,4):
            q=rescale(q0,n); p,info=solve(m,h,P['f0']*q,Lneg=L)
            store[n].append(dict(H10=H(p)[10],pmin=float(p.min()),pmean=float(p.mean()),Floc=float((q[m]<rho).mean()*100),cv_real=float(q[m].std()),H5=H(p)[5],H15=H(p)[15]))
    for n in (1,2,4):
        H10=np.array([x['H10'] for x in store[n]]); Fl=np.array([x['Floc'] for x in store[n]]); cvr=np.mean([x['cv_real'] for x in store[n]])
        res.append(dict(cv=cv,Lc=Lc,n=n,mean=float(H10.mean()),sd=float(H10.std()),p05=float(np.percentile(H10,5)),p95=float(np.percentile(H10,95)),min=float(H10.min()),max=float(H10.max()),frac_pos=float((H10>0).mean()),
            pmin_mean=float(np.mean([x['pmin'] for x in store[n]])),Floc_mean=float(Fl.mean()),Floc_corr=float(np.corrcoef(H10,Fl)[0,1]) if H10.std()>0 else None,cv_real=float(cvr),H10_all=H10.tolist()))
    json.dump(res,open('exp2.json','w'))
    print(cv,Lc,[(n,round(r['mean'],2),round(r['p05'],2),round(r['p95'],2)) for r in res[-3:] for n in [r['n']]],round(time.time()-t0),flush=True)
json.dump(res,open('exp2.json','w'))
print('done')
