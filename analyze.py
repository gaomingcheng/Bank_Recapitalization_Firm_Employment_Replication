"""Estimate staggered city effects and bank responses using the English Excel inputs."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit

CITY=['lnpgdp','ld','loanr','indu3']
FIRM=['size','lev','grow','roa','liquid','wage','top1']
PRE=['pre_'+x for x in FIRM]
BANK=['DAR','ROA','NPL','NIIR','ATR']
PRED=['lngdp','lnpgdp','rate','self','debtr','ld','loanr','indu2','indu3','wholesale','school']
MUNICIPAL=['Beijing','Tianjin','Shanghai','Chongqing']
IND2018=set('C26 C27 C28 C30 C33 C34 C35 C36 C37 C38 C39 C40 I64 I65 M73 M74 M75 N77'.split())
DEFERRAL_2022=set('F52 G53 G54 G55 G56 H62'.split())
POLICY=['vat18','depr19','social19','deferral22','vat22']


def read_input(source, name, schema):
    types = schema[name]["columns"]
    files = schema[name]["files"]
    frames = [
        pd.read_excel(source / file, dtype={k: object for k, v in types.items() if v == "object"},
                      keep_default_na=False, na_values=[""], engine="openpyxl")
        for file in files
    ]
    data = pd.concat(frames, ignore_index=True)
    if list(data.columns) != list(types) or len(data) != schema[name]["rows"]:
        raise ValueError(f"Unexpected schema or row count for {name}.xlsx")
    return data.astype(types)


def construct(source):
    schema = json.loads((source / "input_schema.json").read_text())
    f, b, c = [read_input(source, name, schema) for name in ("firm_city_panel", "bank_panel", "city_allocation")]
    f = f.rename(columns={"reform_year": "cohort"})
    f=f.sort_values(['id','year']).copy()
    f['year']=f.year.astype(int)
    f['cohort']=f.cohort.fillna(0).astype(int)
    f['ind']=f.industry.str[:1]
    assert not f.duplicated(['id','year']).any()
    assert f.groupby('city_key').cohort.nunique().eq(1).all()
    assert f.groupby('id').city_key.nunique().eq(1).all()
    assert f.debt.eq(f.cohort.gt(0)&f.year.ge(f.cohort)).all()
    for k in [*CITY,*FIRM,'fer','labor','lncash','borrow','cost','credit','invest','sales']:
        f[k]=f[k].astype('float64')
    baseline=f.loc[f.year.le(2019)].groupby('id')[[*FIRM,'fer']].mean()
    f=f.join(baseline.add_prefix('pre_'),on='id')
    for label,column,low in [('lowliq','liquid',True),('highcost','fer',False),('small','size',True)]:
        z=f['pre_'+column]
        med=baseline[column].median()
        f[label]=(z.le(med) if low else z.gt(med)).astype(float).where(z.notna())
    industry=f.loc[f.year.le(2019)].groupby('id').industry.last()
    f['base_ind']=f.id.map(industry).fillna(f.industry)
    f['vat18']=(f.base_ind.isin(IND2018)&f.year.ge(2018)).astype(float)
    f['depr19']=(f.base_ind.str.startswith('C')&f.year.ge(2019)).astype(float)
    f['social19']=(~(f.province.isin(['Guangdong','Zhejiang'])|f.source_city.eq('Xiamen'))&f.year.ge(2019)).astype(float)
    f['deferral22']=(f.base_ind.isin(DEFERRAL_2022)&f.year.eq(2022)).astype(float)
    vat22=f.base_ind.str[:1].isin(set('ACDFG H MOPQR'.replace(' ',''))) | f.base_ind.isin(['I65','N77'])
    f['vat22']=(vat22&f.year.eq(2022)).astype(float)
    cities=f[['city_key','cohort','province']].drop_duplicates()
    mixed=cities.assign(t=cities.cohort.gt(0)).groupby('province').t.nunique()
    f['overlap']=(f.province.isin(mixed[mixed.eq(2)].index)&~f.province.isin(MUNICIPAL)).astype(int)
    grp=f.groupby('id')
    f['growth']=(f.labor-grp.labor.shift()).where(f.year.sub(grp.year.shift()).eq(1))
    f['positive']=f.growth.clip(lower=0)
    f['contraction']=(-f.growth).clip(lower=0)
    f['expands']=f.growth.gt(0).astype(float).where(f.growth.notna())
    f['shrinks']=f.growth.lt(0).astype(float).where(f.growth.notna())
    f['pay_per_worker']=f.lncash-f.labor
    b=b.loc[b.year.between(2015,2022)&b.bank_type.isin([3,4])].copy()
    b['log_loans']=np.log(b.TL.where(b.TL.gt(0)))
    c=c.rename(columns={'treat':'allocation_treat'})
    c[PRED]=c[PRED].astype('float64')
    b['TL']=b.TL.astype('float64')
    for dat,label,idcol in [(f,'firm','id'),(b,'bank','bank'),(c,'allocation','city_key')]:
        dat['dataset']=label
        dat['panel_key']=dat[idcol].astype(str)
    c['year']=2020
    cols=list(dict.fromkeys('dataset panel_key id city_key province cohort year debt ind lndebt growth positive contraction expands shrinks labor overlap lowliq highcost small borrow cost lncash pay_per_worker credit sales invest h_labor m_labor l_labor zjtx city_debt rural_debt bank CAR log_loans LDR TL NPL allocation_treat'.split()+CITY+FIRM+PRE+BANK+POLICY+PRED))
    d=pd.concat([f,b,c],ignore_index=True).reindex(columns=cols)
    assert not d.duplicated(['dataset','panel_key','year']).any()
    assert d[['dataset','panel_key','year']].notna().all().all()
    return d


def specs():
    models=[]
    def reg(id,y='labor',type='fe',sample='full',factors='base',terms='debt',target='debt',**extra):
        d=dict(id=id,outcome=y,type=type,sample=sample,factors=factors,terms=terms,target=target,**extra)
        models.append(d)
    reg('main',type='att')
    reg('att_policy',type='att',policy=POLICY)
    reg('att_2019',type='att',base=2019)
    reg('att_early',type='att',g=2021)
    reg('att_later',type='att',g='later')
    reg('att_overlap',type='att',sample='overlap')
    reg('att_notyet',type='att',comparison='notyet')
    reg('att_anticipation',type='att',g=2021,base=2019,period='anticipation')
    for kind,sample,covs in [('fe','full','base'),('fe_original','full','current'),
                            ('fe_overlap','overlap','base'),('fe_industry','full','industry'),
                            ('fe_nometro','nometro','base'),('fe_exclude20','no2020','base'),
                            ('fe_exclude22','no2022','base'),('fe_oldpolicy','full','oldpolicy'),
                            ('fe_concurrent','full','concurrent'),('fe_indconcurrent','full','indconcurrent')]:
        reg(kind,sample=sample,factors=covs)
    for policy in POLICY:
        reg(f'fe_{policy}',policy=[policy])
    reg('intensity',terms='lndebt',target='lndebt')
    reg('anticipation',terms='debt advance',target='advance')
    for y in ('CAR','log_loans','LDR','NPL'):
        reg('bank_'+y.lower(),y,sample='bank',factors='bank')
        reg('bank0_'+y.lower(),y,sample='bank',factors='plain')
    for y in ('borrow','cost','lncash','pay_per_worker','credit','sales','invest'):
        reg('firm_'+y,y)
        reg('att_'+y,y,type='att')
    for contrast in ('lowliq','highcost','small'):
        for outcome in ('labor','contraction'):
            for target in ('ref','group','diff'):
                reg(f'het_{outcome}_{contrast}_{target}',outcome,split=contrast,target=target)
    for y in ('growth','positive','contraction','expands','shrinks'):
        reg('net_'+y,y)
        reg('later_'+y,y,sample='later')
        if y in ('growth','positive','contraction'):
            reg('att_net_'+y,y,type='att')
    for y in ('h_labor','m_labor','l_labor'):
        reg('edu_'+y,y)
    for name in ('city_debt','rural_debt','bankdiff'):
        reg('type_'+name,terms='city_debt rural_debt',target=name)
    for y in PRED:
        for a in ('ols','logit','raw'):
            reg(f'assign_{a}_{y}',y,type='allocation',factors=a,target=y,sample='allocation')
        if y not in CITY:
            reg(f'assign_adj_{y}',y,type='allocation',factors='adjusted',target=y,sample='allocation')
    return models


def sample(d,s):
    if s in ('bank','allocation'):
        return d[d.dataset.eq(s)]
    f=d[d.dataset.eq('firm')]
    if s=='source':
        return f
    f=f.dropna(subset=[*CITY,*PRE])
    if s=='overlap':
        return f[f.overlap.eq(1)]
    if s=='nometro':
        return f[~f.province.isin(MUNICIPAL)]
    if s=='no2020':
        return f[f.year.ne(2020)]
    if s=='no2022':
        return f[f.year.ne(2022)]
    if s=='later':
        return f[f.year.ne(f.cohort)]
    return f


def result(b,se,n,g,**kwargs):
    df=max(1,g-1)
    critical=stats.t.ppf(.975,df)
    return dict(estimate=float(b),se=float(se),p=float(2*stats.t.sf(abs(b/se),df)) if se else 1.,
                n=int(n),clusters=int(g),ci_low=float(b-critical*se),ci_high=float(b+critical*se),**kwargs)


def residual(x,codes):
    matrix=np.asarray(x,dtype=float).copy()
    counts=[np.bincount(c)[:,None] for c in codes]
    for _ in range(2000):
        before=matrix.copy()
        for g,n in zip(codes,counts):
            sums=np.zeros((len(n),matrix.shape[1]))
            np.add.at(sums,g,matrix)
            matrix-=(sums/n)[g]
        if np.max(np.abs(matrix-before))<1e-10:
            return matrix
    raise ValueError('Fixed-effect residualization did not converge')


def fe_frame(data,s):
    f=sample(data,s['sample'])
    unit='bank' if s['sample']=='bank' else 'id'
    cluster='bank' if unit=='bank' else 'city_key'
    terms=s['terms'].split()
    y=s['outcome']
    spec=s['factors']
    if 'advance' in terms:
        f=f.assign(advance=(f.cohort.gt(0)&f.year.eq(f.cohort-1)).astype(float))
    curr=(BANK if spec=='bank' else FIRM if spec=='current' else [])
    curr=[k for k in curr if k!=y]
    policy=s.get('policy', POLICY if spec in ('concurrent','indconcurrent') else POLICY[:3] if spec=='oldpolicy' else [])
    interact=CITY if spec=='current' else CITY+PRE if spec not in ('bank','plain') else []
    if s.get('split'):
        interact=[*interact,s['split']]
        f=f.assign(diff=f.debt*f[s['split']])
        terms=[*terms,'diff']
    fixed=[unit,'year']
    if spec in ('industry','indconcurrent'):
        f=f.assign(indyear=f.ind+'/'+f.year.astype(int).astype(str))
        fixed=[unit,'indyear']
    f=f.dropna(subset=list(dict.fromkeys([y,cluster,*terms,*fixed,*curr,*policy,*interact]))).copy()
    while True:
        valid=np.logical_and.reduce([f.groupby(k)[k].transform('size').ge(2) for k in fixed])
        if valid.all(): break
        f=f.loc[valid]
    X=f[[*terms,*curr,*policy]].astype(float).copy()
    for k in interact:
        if f[k].std()>0:
            x=(f[k]-f[k].mean())/f[k].std()
            for year in sorted(f.year.unique())[1:]:
                X[f'{k}_{int(year)}']=x*f.year.eq(year)
    codes=[pd.factorize(f[k],sort=False)[0] for k in fixed]
    return f,X,codes,cluster


def fixed_effects(data,s,placebo=False):
    y=s['outcome']
    f,X,codes,name=fe_frame(data,s)
    W=residual(np.column_stack([f[y],X]),codes)
    Y,A=W[:,0],W[:,1:]
    U,d,Vt=np.linalg.svd(A,full_matrices=False)
    ok=d>d.max()*1e-10
    inverse=(Vt[ok].T/d[ok])@U[:,ok].T
    beta=inverse@Y
    err=Y-A@beta
    t=s['target']
    L=np.zeros(A.shape[1])
    for term,weight in ({'ref':[('debt',1)],'group':[('debt',1),('diff',1)],
                         'bankdiff':[('city_debt',1),('rural_debt',-1)]}.get(t,[(t,1)])):
        L[X.columns.get_loc(term)]=weight
    cluster=pd.factorize(f[name],sort=False)[0]
    G=int(cluster.max()+1)
    N=len(Y)
    rank=int(ok.sum())+int(codes[1].max())
    score=np.bincount(cluster,(L@inverse)*err)
    se=np.sqrt((score@score)*G/(G-1)*(N-1)/(N-rank-1))
    r=result(L@beta,se,N,G,treated_clusters=f.loc[f.debt.eq(1),name].nunique(), mean=float(f[y].mean()))
    if not placebo:
        return r,None
    # Permute entire city cohorts. Partial out exactly the observed FE and controls.
    X0=A[:,1:]
    u0,d0,v0=np.linalg.svd(X0,full_matrices=False)
    u0=u0[:,d0>d0.max()*1e-10]
    y0=Y-u0@(u0.T@Y)
    cities=f[[name,'cohort']].drop_duplicates().set_index(name).loc[pd.unique(f[name])].cohort.to_numpy()
    rng=np.random.default_rng(20261210)
    perm=np.column_stack([rng.permutation(cities) for _ in range(500)])
    ys=f.year.to_numpy()[:,None]
    values=[]
    for lo in range(0,perm.shape[1],25):
        co=perm[cluster,lo:lo+25]
        P=residual(((co>0)&(ys>=co)).astype(float),codes)
        P=P-u0@(u0.T@P)
        values.extend((y0@P)/np.sum(P*P,axis=0))
    return r,np.array(values)


def cohort_cell(f,y,g,t,base,comparison,policy):
    when=f.year.isin([base,t])
    compare=f.cohort.eq(0) | (f.cohort.gt(max(g,t,base)) if comparison=='notyet' else False)
    sub=f.loc[when&(compare|f.cohort.eq(g))]
    wide=sub.pivot(index='id',columns='year',values=y)
    if not {base,t}.issubset(wide): return None
    z=sub.loc[sub.year.eq(base)].set_index('id')[[*CITY,*PRE,'city_key','cohort']].join(
        (wide[t]-wide[base]).rename('delta'),how='inner').dropna()
    if policy:
        p=sub.pivot(index='id',columns='year',values=policy)
        change=p.xs(t,level='year',axis=1)-p.xs(base,level='year',axis=1)
        z=z.join(change,how='inner').dropna()
    treat=z.cohort.eq(g).to_numpy()
    nt=int(treat.sum())
    tc=int(z.loc[treat,'city_key'].nunique())
    if nt<8 or (~treat).sum()<15 or tc<2: return None
    x=z[CITY+PRE+list(policy)].to_numpy(dtype=float)
    control=x[~treat]
    center,scale=control.mean(0),control.std(0)
    active=scale>1e-12
    x=np.column_stack([np.ones(len(x)),(x[:,active]-center[active])/scale[active]])
    proj=np.linalg.pinv(x[~treat],rcond=1e-10)
    change=z.delta.to_numpy()
    err=change-x@(proj@change[~treat])
    b=err[treat].mean()
    influence=np.empty(len(x))
    influence[treat]=(err[treat]-b)/nt
    influence[~treat]=-err[~treat]*(x[treat].mean(0)@proj)
    score=pd.Series(influence,index=z.city_key).groupby(level=0).sum()
    return dict(g=g,t=t,e=t-g,base=base,b=b,w=nt,tc=tc,ids=set(z.index),score=score)


def aggregate(cells):
    pairs=sum(c['w'] for c in cells)
    point=sum(c['b']*c['w'] for c in cells)/pairs
    score=pd.concat([c['score']*c['w']/pairs for c in cells],axis=1).fillna(0).sum(axis=1)
    G=len(score)
    out=result(point,np.sqrt((score@score)*G/(G-1)),len(set.union(*(c['ids'] for c in cells))),
               G,treated_pairs=pairs,cells=len(cells))
    return out,score


def att(data,s):
    y=s['outcome']
    f=sample(data,s['sample'])
    groups=s.get('g')
    candidates=sorted(set(f.cohort.astype(int))-{0})
    cohorts=[groups] if isinstance(groups,int) else [x for x in candidates if groups!='later' or x>2021]
    cells=[]
    for g in cohorts:
        base=s.get('base',g-1)
        for t in range(max(g-4,int(f.year.min())),min(g+2,int(f.year.max()))+1):
            if t!=base:
                c=cohort_cell(f,y,g,t,base,s.get('comparison','never'),s.get('policy',()))
                if c: cells.append(c)
    selected=[c for c in cells if c['e']==-1] if s.get('period')=='anticipation' else [c for c in cells if c['e']>=0]
    a,score=aggregate(selected)
    series,leads=[],[]
    if 'base' not in s:
        for e in sorted({c['e'] for c in cells}):
            p,sc=aggregate([c for c in cells if c['e']==e])
            series.append(dict(id=s['id'],event=e,**p))
            if e<0: leads.append((p['estimate'],sc))
    if leads:
        S=pd.concat([p for _,p in leads],axis=1).fillna(0).to_numpy()
        V=S.T@S*len(S)/(len(S)-1)
        b=np.array([p for p,_ in leads])
        rank=np.linalg.matrix_rank(V)
        if rank:
            a['lead_p']=float(stats.f.sf(b@np.linalg.pinv(V)@b/rank,rank,len(S)-1))
    if s['id']=='main':
        rng=np.random.default_rng(20261211)
        cl=score.to_numpy()
        W=rng.choice([-1.,1.],size=(9999,len(cl)))*cl
        null=W.sum(axis=1)/(W.std(axis=1,ddof=0)*np.sqrt(len(cl)**2/(len(cl)-1)))
        obs=a['estimate']/a['se']
        a['wild_p']=float((1+(abs(null)>=abs(obs)).sum())/(len(null)+1))
    rows=[dict(id=s['id'],cohort=c['g'],year=c['t'],base=c['base'],event=c['e'],estimate=c['b'],
               treated_pairs=c['w'],matched=len(c['ids']),treated_cities=c['tc']) for c in cells]
    return a,series,rows


def assignment(data,s):
    d=sample(data,'allocation')
    y=s['outcome']
    mode=s['factors']
    fields=PRED if mode in ('ols','logit') else [y,*CITY] if mode=='adjusted' else [y]
    z=d.dropna(subset=['allocation_treat',*fields]).copy()
    t=z.allocation_treat.to_numpy()
    if mode in ('ols','logit'):
        target=t
        predictors=(z[PRED]-z[PRED].mean())/z[PRED].std()
        take=PRED.index(y)+1
    else:
        target=((z[y]-z[y].mean())/z[y].std()).to_numpy()
        predictors=z[['allocation_treat',*CITY]] if mode=='adjusted' else z[['allocation_treat']]
        take=1
    X=np.column_stack([np.ones(len(z)),predictors])
    if mode=='logit':
        def loss(b):
            eta=X@b
            return np.sum(np.logaddexp(0,eta)-target*eta),X.T@(expit(eta)-target)
        b=minimize(loss,np.zeros(X.shape[1]),jac=True,method='BFGS',options={'gtol':1e-8}).x
        q=expit(X@b)
        assert np.max(np.abs(X.T@(q-target)))<1e-4
        intermediate=(np.linalg.pinv(X.T@(X*(q*(1-q))[:,None]))@X.T)[take]
        err=target-q
    else:
        H=np.linalg.pinv(X)
        b=H@target
        intermediate=H[take]
        err=(target-X@b)/(1-np.sum(X*H.T,axis=1))
    return result(b[take],np.linalg.norm(intermediate*err),len(z),len(z),
                  mean0=float(z.loc[z.allocation_treat.eq(0),y].mean()),
                  mean1=float(z.loc[z.allocation_treat.eq(1),y].mean()))


def compute(d,details=False):
    models=[]; events=[]; cells=[]; place=None
    for s in specs():
        if s['type']=='att':
            a,e,c=att(d,s); events.extend(e); cells.extend(c)
        elif s['type']=='allocation':
            a=assignment(d,s)
        else:
            a,p=fixed_effects(d,s,details and s['id']=='fe')
            if p is not None:
                place=p
                a['placebo_p']=float((1+(abs(p)>=abs(a['estimate'])).sum())/(len(p)+1))
        models.append(dict(id=s['id'],term=s['target'],**a))
    return models,events,cells,place


def parse(path):
    return pd.read_csv(path,low_memory=False,float_precision='round_trip')


def support(d,p):
    rows=[]
    for key in ('source','full','overlap','nometro'):
        f=sample(d,key)
        rows.append([key,len(f),f.id.nunique(),f.city_key.nunique(),f[f.cohort.gt(0)].city_key.nunique()])
    pd.DataFrame(rows,columns=['sample','firm_years','firms','cities','treated_cities']).to_csv(p/'samples.csv',index=False)
    f=sample(d,'full')
    f.groupby('cohort').agg(firm_years=('id','size'),firms=('id','nunique'),cities=('city_key','nunique')).to_csv(p/'cohorts.csv')
    outcomes=['labor','debt','growth','positive','contraction','expands','shrinks','lndebt',*FIRM,*CITY,
              'borrow','cost','lncash','pay_per_worker','credit','sales','invest']
    f[outcomes].describe().T.to_csv(p/'descriptives.csv',index_label='variable')


def main():
    if len(sys.argv)==4 and sys.argv[2].endswith('plan.json'):
        raw,plan,out=map(Path,sys.argv[1:])
        rows,*_=compute(parse(raw),details=False)
        assert [s['id'] for s in json.loads(plan.read_text())['specs']]==[r['id'] for r in rows]
        out.write_text(json.dumps({'ci_level':.95,'models':rows},allow_nan=False))
        return
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--prepare',action='store_true')
    ap.add_argument('--panel',type=Path)
    ap.add_argument('--verify',type=Path)
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.prepare:
        construct(args.source).to_csv(args.output/'panel.csv',index=False,float_format='%.17g')
        return
    p=args.output
    d=parse(args.panel) if args.panel else construct(args.source)
    rows,events,cells,place=compute(d,details=True)
    (p/'estimates.json').write_text(json.dumps({'ci_level':.95,'models':rows},indent=2,allow_nan=False))
    pd.DataFrame(rows).to_csv(p/'estimates.csv',index=False)
    pd.DataFrame(events).to_csv(p/'events.csv',index=False)
    pd.DataFrame(cells).to_csv(p/'cells.csv',index=False)
    pd.DataFrame({'estimate':place}).to_csv(p/'placebo.csv',index=False)
    support(d,p)
    if args.verify:
        prior=json.loads(args.verify.read_text())['models']
        for r,q in zip(rows,prior,strict=True):
            assert all(r[k]==q[k] for k in ('id','n','clusters'))
            assert all(math.isclose(r[k],q[k],abs_tol=1e-10,rel_tol=1e-8) for k in ('estimate','se','p','ci_low','ci_high'))
        print(f'Clean source rebuild matches {len(rows)} estimates.')
    print(pd.DataFrame(rows)[['id','estimate','se','p','n','clusters']].to_string(index=False))


if __name__=='__main__':
    main()
