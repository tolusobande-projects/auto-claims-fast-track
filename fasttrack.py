"""Claims fast track: SYNTHETIC Canadian auto physical-damage claims, triage rules, scenario model.
Created by Tolu Sobande PMP, PSM. Personal portfolio project.
No real claim, customer or insurer is represented. Average payment for ON, AB and QC is scaled to 2025 published
averages; every timing, effort, behaviour and cost input is an assumption listed in ASSUMPTIONS."""
import json, numpy as np, pandas as pd
rng = np.random.default_rng(20261228); r2 = np.random.default_rng(1228)   # r2 draws the claim details added later
r3 = np.random.default_rng(122826)   # r3 draws damage, vehicle value and rental details
M = 34000   # claims generated; N closed in the window are kept
N = 30000
PROV = {  # share of claims (assumption, approx. population), delivery, mix (not-at-fault, at-fault, non-collision), 2025 mean severity
 'ON':(.385,'Private',(29.37,29.19,30.34),(10556,11723,5474)),
 'QC':(.220,'Hybrid', (30.0,38.0,46.0),(8157,8637,2851)),
 'AB':(.120,'Private',(28.28,24.04,23.98),(8535,11071,8627)),
 'BC':(.135,'Public',None,None),'MB':(.036,'Public',None,None),'SK':(.030,'Public',None,None),
 'NS':(.027,'Private',None,None),'NB':(.021,'Private',None,None),'NL':(.013,'Private',None,None),'PE':(.004,'Private',None,None)}
known=[PROV[p] for p in('ON','QC','AB')]
dm=tuple(np.mean([k[2][i]/sum(k[2]) for k in known]) for i in range(3)); ds=tuple(np.mean([k[3][i] for k in known]) for i in range(3))
TYPES=['Not-at-fault collision','At-fault collision','Non-collision']
A=ASSUMPTIONS=dict(cap=4500,loaded_rate=68.0,audit_rate=.10,
 invest=450_000,run=140_000,effect=.80,leakage_pct=.015,realise=.60,broken_promise=15,trend_2026=1.03,response=.32,target_days=5,
 rental_cover=.62,rental_rate=(45,75),rental_limit=2000,repair_cost_per_day=1000,second_vehicle=.18,declined=.12,rental_per_dollar=.084)   # .084 = 1.4 calendar days x $60 for each $1,000 of repair
ln=lambda med,s,n:med*np.exp(rng.normal(0,s,n))

COMP='Comprehensive - '; SVA='Collision - single vehicle accident (SVA)'; MVA='Collision - multi vehicle accident (MVA)'
def pick(ch,p,n): return r2.choice(ch,n,p=p)
def claim_types(lt,t,tl,month):
    """The claim types, always consistent with the cause."""
    n=len(lt); o=np.empty(n,object)
    def put(i,ch,p): o[i]=pick(ch,p,int(i.sum()))
    put(lt=='Glass',[COMP+'rock chip',COMP+'flying object'],[.8,.2]); put(lt=='Vandalism',['Vandalism'],[1])
    put(lt=='Animal or object',[COMP+'collision with animal',COMP+'animal damage',COMP+'rodent damage',COMP+'flying object'],[.5,.13,.17,.2])
    warm=np.isin(month,[5,6,7,8,9]); w=lt=='Weather'; W=['Hail storm','Windstorm',COMP+'flood']
    put(w&tl&warm,W,[.35,.05,.6]); put(w&tl&~warm,W[1:],[.15,.85]); put(w&~tl&warm,W,[.6,.2,.2]); put(w&~tl&~warm,W[1:],[.75,.25])
    f=lt=='Theft or fire'; put(f&tl,['Vehicle total theft','Fire (total burn)'],[.68,.32]); put(f&~tl,['Vehicle partial theft','Fire (partial)'],[.75,.25])
    put(lt=='Single vehicle',[SVA],[1]); put(lt=='Parked vehicle hit',['Hit & run',MVA],[.7,.3])
    a=np.isin(lt,['Rear-end','Lane change','Other']); put(a&(t==0),['Hit & run',MVA],[.06,.94]); put(a&(t==1),[MVA],[1]); put(np.isin(lt,['Intersection','Backing up','Multi-vehicle']),[MVA],[1])
    return o
def deductible(ct,fs,cost,pol):
    """Deductible applied. None when 0% at fault in a multi vehicle accident, for fire or a chip repair;
    a partly at-fault insured pays it in proportion to fault. Damage worth less than the deductible is not claimed, so small claims carry smaller ones."""
    sh=pd.Series(fs).map({'0% at-fault':0,'25% at-fault':.25,'50% at-fault':.5,'75% at-fault':.75}).fillna(1).values
    w=np.isin(ct,['Fire (total burn)','Fire (partial)'])|((ct==COMP+'rock chip')&(cost<450)); o=np.where(w,0.,pol)
    for v in (1000,500,300,100,0): o=np.where(cost<o*1.3,v,o)
    return np.where(w,0.,np.round(o*sh))
def make(N=M):
    p=rng.choice(list(PROV),N,p=np.array([v[0] for v in PROV.values()])/sum(v[0] for v in PROV.values()))
    d=pd.DataFrame({'province':p}); d['delivery']=[PROV[x][1] for x in p]
    u=rng.random(N); t=np.empty(N,int)
    for k,v in PROV.items():
        m=np.array(v[2])/sum(v[2]) if v[2] else np.array(dm); i=(p==k); t[i]=np.searchsorted(np.cumsum(m)[:2],u[i])
    d['coverage']=np.array(TYPES)[t]; col=t<2
    mw=np.array([1.35,1.25,1.05,.88,.88,.92,.95,.95,.92,.95,1.05,1.25]); days=pd.date_range('2024-11-15','2026-12-18')
    w=np.array([mw[x.month-1]*(1 if x.dayofweek<5 else .7) for x in days]); d['reported']=rng.choice(days,N,p=w/w.sum())
    lt=np.where(col,'',rng.choice(['Glass','Weather','Vandalism','Animal or object','Theft or fire'],N,p=[.45,.20,.12,.16,.07]))
    sc=['Rear-end','Parked vehicle hit','Lane change','Intersection','Backing up','Multi-vehicle','Other']
    lt=np.where(t==0,rng.choice(sc,N,p=[.34,.20,.13,.17,.08,.05,.03]),lt)
    lt=np.where(t==1,rng.choice(sc[:1]+['Single vehicle']+sc[2:],N,p=[.26,.24,.12,.18,.10,.06,.04]),lt); d['loss_cause']=lt
    d['channel']=rng.choice(['Phone','App or web','Broker or agent'],N,p=[.52,.30,.18])
    d['vehicle_age']=np.clip(rng.gamma(2.2,3.4,N).round(),0,25).astype(int)
    d['injury_reported']=col&(rng.random(N)<np.where(np.isin(lt,['Multi-vehicle','Intersection']),.24,np.where(lt=='Parked vehicle hit',.01,.10)))
    pc=pd.Series(lt).map({'Rear-end':.93,'Parked vehicle hit':.95,'Single vehicle':1.,'Backing up':.80,'Lane change':.52,'Intersection':.48,'Multi-vehicle':0.,'Other':.35}).fillna(1).values
    d['fault_clear']=rng.random(N)<pc
    sev=rng.normal(0,1,N)+.35*d.injury_reported
    d['total_loss']=np.where(col,sev+rng.normal(0,.6,N)>.80,False)|((lt=='Theft or fire')&(rng.random(N)<.75))|((lt=='Weather')&(rng.random(N)<.10))
    ct=claim_types(lt,t,d.total_loss.values,d.reported.dt.month.values); d['claim_type']=ct; d.loc[ct=='Hit & run','fault_clear']=True
    # how fault is decided. Automatic: a standard rule settles it on the first call. Complex: evidence is weighed after FNOL
    mv=ct==MVA; cl=mv&d.fault_clear.values; cx=mv&~d.fault_clear.values; b=np.full(N,'Not applicable',object); nf=t==0
    def put(m,ch,q): b[m]=pick(ch,q,int(m.sum()))
    put(cl&(lt=='Rear-end'),['Rear-end collision'],[1]); put(cl&(lt=='Lane change'),['Unsafe lane change'],[1]); put(cl&(lt=='Parked vehicle hit'),['Collision with parked vehicle'],[1])
    put(cl&(lt=='Intersection'),['Left turn across traffic','Obstructed right of way'],[.55,.45]); put(cl&(lt=='Other'),['Obstructed right of way'],[1])
    put(cl&(lt=='Backing up')&nf,['Reversing into stationary vehicle','Both vehicles reversing'],[.65,.35]); put(cl&(lt=='Backing up')&~nf,['Reversing into stationary vehicle','Collision with parked vehicle','Both vehicles reversing'],[.40,.25,.35])
    put(cx&(lt=='Multi-vehicle'),['Three or more vehicles'],[1]); it=cx&(lt=='Intersection'); put(it,['Conflicting statements','No clear evidence','Speeding or sign violation alleged'],[.45,.30,.25])
    put(cx&~it&(lt!='Multi-vehicle'),['Conflicting statements','No clear evidence'],[.6,.4]); b[ct==SVA]='Single vehicle accident'; d['fault_basis']=b
    d['fault_category']=np.where(cx,'Complex (decided after FNOL)',np.where(cl|(ct==SVA),'Automatic (decided at FNOL)','Not applicable'))
    late=np.where(nf,pick(['0% at-fault','25% at-fault','50% at-fault'],[.20,.25,.55],N),pick(['50% at-fault','75% at-fault','100% at-fault'],[.5,.3,.2],N))
    d['fault_status']=np.where(ct==SVA,'100% at-fault',np.where(cx,late,np.where(cl,np.where(b=='Both vehicles reversing','50% at-fault',np.where(nf,'0% at-fault','100% at-fault')),'Not applicable')))
    d['drivable']=~d.total_loss&(rng.random(N)<np.where(ct=='Fire (partial)',.4,np.where(col,np.clip(.86-.16*sev,.2,.98),.96)))
    base=np.where(col,4700*np.exp(.62*sev+rng.normal(0,.3,N)),0.)
    for c,m,s in[('Glass',850,.4),('Weather',4300,.6),('Vandalism',2400,.7),('Animal or object',4600,.6),('Theft or fire',9000,.7)]:
        i=lt==c; base[i]=ln(m,s,i.sum())
    for c,m in {COMP+'rock chip':.78,COMP+'flying object':1.7,COMP+'rodent damage':.55,COMP+'animal damage':.5,COMP+'collision with animal':1.35,'Hail storm':1.1,'Windstorm':.75,COMP+'flood':1.7,'Vehicle partial theft':.35}.items(): base[ct==c]*=m
    base[(ct==COMP+'flying object')&(lt=='Animal or object')]*=.4
    i=d.total_loss.values; base[i]=ln(21500,.45,i.sum())
    pol=np.where(col,r3.choice([500,1000,2000],N,p=[.45,.45,.10]),np.where(lt=='Glass',r3.choice([300,500],N,p=[.6,.4]),r3.choice([300,500,1000],N,p=[.2,.5,.3]))).astype(float)
    for k,v in PROV.items():
        s=v[3] or ds
        for j in range(3):   # scale so the average payment after the deductible meets the published average
            i=(p==k)&(t==j)
            for _ in range(60): base[i]*=s[j]/(base[i]-deductible(ct[i],d.fault_status.values[i],base[i],pol[i])).mean()
    base=np.where(d.reported>=pd.Timestamp('2026-01-01'),base*A['trend_2026'],base)
    d['final_cost']=base.round(); d['deductible']=deductible(ct,d.fault_status.values,d.final_cost.values,pol); d['paid']=d.final_cost-d.deductible
    noise=np.where(lt=='Glass',.06,.20); under=np.where(col,.94,.98)
    d['first_estimate']=(base*under*np.exp(rng.normal(0,noise,N))).round()
    # the first estimate covers the vehicle only, never rental: repair cost if repairable, vehicle value if a total loss
    i=d.total_loss.values; d.loc[i,'first_estimate']=(base[i]*np.exp(r3.normal(0,.06,i.sum()))).round()
    # repair status when the claim is first reported (FNOL). A finished repair comes with an invoice, so the first estimate is exact
    RS=['Not started','Ongoing','Completed']; rs=pick(RS,[.88,.08,.04],N); 
    for c,q in {COMP+'rock chip':[.55,.05,.40],COMP+'flying object':[.75,.08,.17],SVA:[.93,.06,.01],MVA:[.93,.06,.01],'Hit & run':[.93,.06,.01]}.items(): i=ct==c; rs[i]=pick(RS,q,int(i.sum()))
    d['repair_status']=np.where(d.total_loss,'Not applicable (total loss)',rs); d.loc[d.repair_status=='Completed','first_estimate']=d.final_cost
    d['coverage_confirmed']=rng.random(N)>.05
    d['policy_days']=(rng.exponential(1300,N)+1).astype(int); d['policy_months']=d.policy_days//30   # completed months of 30 days
    d['prior_claims_3y']=rng.poisson(.28,N)
    fr=rng.random(N)<np.where(lt=='Theft or fire',.09,.018)*np.where(d.policy_days<60,3,1)
    raw=np.clip(rng.beta(1.6,9,N)*100+fr*rng.normal(38,16,N),0,100).round()
    d['fraud_score']=np.select([raw<25,raw<40],[1+np.floor(raw/25*10),11+np.floor((raw-25)/15*10)],21+np.minimum(9,np.floor((raw-40)/60*10))).astype(int)  # 1-10 low, 11-20 medium, 21-30 high
    d['photos_complete']=rng.random(N)<d.channel.map({'Phone':.46,'App or web':.88,'Broker or agent':.60}).values
    # hidden outcomes, unknown when the claim is reported; used only to grade the rules
    d['x_late_injury']=col&~d.injury_reported&(rng.random(N)<.022)
    d['x_dispute']=rng.random(N)<np.where(d.fault_clear,.022,.22)*np.where(col,1,.5)
    d['x_fraud']=fr
    d['x_cost_jump']=d.final_cost>np.maximum(d.first_estimate*1.25,d.first_estimate+500)
    d=d.sort_values('reported',kind='stable').reset_index(drop=True)
    d.insert(0,'claim_id',[f'SYN-{i+1:05d}' for i in range(N)]); return d

def nature(part,sev):
    """Kind of damage for a part. sev 0 light, 1 medium, 2 heavy."""
    c=lambda *o: o[r3.integers(len(o))]
    if 'bumper' in part: return [c('scratched','scuffed','dented'),c('dented','cracked'),c('torn off','crushed')][sev]
    if 'mirror' in part: return c('scratched','cracked') if sev==0 else c('broken','torn off')
    if 'light' in part: return 'cracked' if sev==0 else 'broken'
    if 'grille' in part: return ['cracked','broken','crushed'][sev]
    return [c('scratched','dented'),c('dented','creased'),c('crushed','buckled')][sev]
FRONT=['front bumper','hood','{s} front fender','{s} headlight','grille']; REAR=['rear bumper','trunk lid','{s} rear quarter panel','{s} taillight']
SIDE=['{s} front door','{s} rear door','{s} mirror','{s} rear quarter panel','{s} front fender']
DISABLE=dict(front=['radiator punctured','{s} front wheel bent','front suspension bent'],rear=['rear axle bent','{s} rear wheel bent'],side=['{s} front wheel bent','{s} door frame bent'])
FIXED={COMP+'animal damage':['{s} front door scratched','hood scratched','{s} mirror broken','front seat torn','rear bumper scratched','{s} rear door dented'],
 COMP+'rodent damage':['engine wiring harness chewed','hood insulation torn','washer hose chewed','cabin air filter housing chewed','fuel line chewed','underhood sound insulation chewed'],
 'Vandalism':['{s} front door scratched','{s} rear door scratched','{s} mirror broken','{s} front window smashed','hood dented','rear window smashed','{s} front tire slashed','trunk lid spray-painted'],
 'Hail storm':['hood dented','roof dented','trunk lid dented','windshield cracked','{s} front fender dented','{s} rear quarter panel dented'],
 'Windstorm':['roof dented','hood dented','windshield cracked','{s} mirror broken','{s} front door bent','rear window shattered'],
 COMP+'flood':['carpets soaked','front seats water damaged','engine water damaged','interior wiring corroded','transmission water damaged','trunk floor soaked','door panels water stained'],
 'Vehicle partial theft':['catalytic converter cut off','{s} front window smashed','steering column broken','{s} door lock broken','front wheels stolen','dashboard torn open'],
 'Fire (partial)':['engine wiring burned','hood scorched','front bumper melted','dashboard melted','front grille melted','{s} front fender scorched','{s} headlight melted'],
 'Fire (total burn)':['engine bay burned out','cabin burned out','roof buckled by heat','all windows shattered']}
STOPS=('tire slashed','wheels stolen','steering column','fuel line','wiring harness','engine water','transmission water','engine wiring burned','dashboard melted','engine bay')   # damage that means the vehicle cannot be driven
def damage(d):
    """Damaged parts and their number (1 to 4), consistent with claim type, fault, cost and whether the vehicle can be driven."""
    info=[];num=[]; J=lambda o: o[r3.integers(len(o))]
    for ct,lt,b,cov,cost,tl,dr in zip(d.claim_type,d.loss_cause,d.fault_basis,d.coverage,d.final_cost,d.total_loss,d.drivable):
        side=J(['driver side','passenger side']); nf=cov=='Not-at-fault collision'
        if ct=='Vehicle total theft': info.append('Vehicle stolen and not recovered'); num.append('Not applicable'); continue
        p=[1,0,0,0] if cost<900 else [.75,.25,0,0] if cost<2500 else [.3,.5,.2,0] if cost<5000 else [.05,.35,.4,.2] if cost<10000 else [0,.1,.4,.5]
        k=int(r3.choice([1,2,3,4],p=[0,0,.15,.85] if tl else p))
        if ct in(COMP+'rock chip',COMP+'flying object'):
            if lt=='Glass': L=['windshield '+('chipped' if cost<450 else 'cracked')] if ct==COMP+'rock chip' else [J(['windshield shattered','sunroof shattered','rear window shattered'])]; 
            else: L=['hood dented','windshield cracked','front bumper cracked','roof dented','{s} headlight broken']; L=[L[i] for i in r3.permutation(5)[:k]]
            if lt=='Glass' and ct!=COMP+'rock chip' and cost>=2500: L.append(J(['hood scratched','roof scratched','{s} mirror broken']))
        elif ct in FIXED:
            pool=FIXED[ct]
            if ct=='Hail storm': k=max(k,2)
            if ct in('Fire (total burn)',): k=4
            if ct==COMP+'flood': k=max(k,2)
            stop=[x for x in pool if any(w in x for w in STOPS)] or [x for x in pool if 'windshield' in x or 'front window' in x or 'front door' in x]
            if dr: pool=[x for x in pool if not any(w in x for w in STOPS)]
            L=[pool[i] for i in r3.permutation(len(pool))[:k]]
            if not dr and not set(L)&set(stop): L[-1]=J(stop)
        else:
            if ct==COMP+'collision with animal' or ct==SVA: z='front'
            elif ct=='Hit & run': z=J(['rear','side','side']) if lt!='Rear-end' else 'rear'
            elif b in('Both vehicles reversing',): z='rear'
            elif b=='Reversing into stationary vehicle': z=J(['front','side']) if nf else 'rear'
            elif b=='Collision with parked vehicle': z=J(['rear','side']) if nf else ('rear' if lt=='Backing up' else 'front')
            elif b=='Left turn across traffic': z='front' if nf else 'side'; side=side if nf else 'passenger side'
            elif b=='Obstructed right of way': z='side' if nf else 'front'
            elif lt=='Rear-end': z='rear' if nf else 'front'
            elif lt=='Lane change': z='side'
            elif lt=='Backing up': z='rear'
            elif lt=='Multi-vehicle': z='both'
            else: z=J(['front','side'])
            if z=='both': k=max(k,2); ps=['front bumper','rear bumper']+[x for x in ('hood','trunk lid','{s} headlight','{s} taillight')][:]; ps=ps[:2]+[ps[2+i] for i in r3.permutation(4)]
            else: o=dict(front=FRONT,rear=REAR,side=SIDE)[z]; q=r3.permutation(len(o)); ps=[o[i] for i in q]
            if z in('front','rear') and r3.random()<.75: h=z+' bumper'; ps=[h]+[x for x in ps if x!=h]
            per=cost/k; sv=2 if tl or per>5500 else 1 if per>1500 else 0
            # a vehicle that cannot be driven always shows one part that explains it
            L=[x+' '+nature(x,sv) for x in ps[:k]]
            if not dr: L[-1 if k>1 else 0]=J(DISABLE['front' if z=='both' else z])
        t='; '.join(x.replace('{s}',side) for x in L); info.append(t[0].upper()+t[1:]); num.append(len(L))
    d['damage_info']=info; d['panels']=num
def vehicle_age(d):
    """Vehicle age that fits the claim: a total loss pays the vehicle's value, and a repair costs less than 75% of it."""
    v=lambda a: 46000*.87**a; n=len(d); c=d.final_cost.values; tl=d.total_loss.values; age=d.vehicle_age.values.copy()
    age[tl]=np.clip(np.round(np.log(c[tl]/46000)/np.log(.87)+r3.normal(0,1.5,tl.sum())),0,25)
    for _ in range(40): j=~tl&(c>.75*v(age)*1.0); age[j]=np.clip(r3.gamma(2.2,3.4,j.sum()).round(),0,25)
    j=~tl&(c>.75*v(age)); age[j]=0; d['vehicle_age']=age.astype(int)
def rental(d):
    """Rental is always covered when the insured is 0% at fault in a multi vehicle accident. Otherwise it depends on the policy."""
    n=len(d); nf=((d.claim_type==MVA)&(d.fault_status=='0% at-fault')).values; cov=nf|(r3.random(n)<A['rental_cover']); c=d.final_cost.values; tl=d.total_loss.values
    fix=c/A['repair_cost_per_day']*np.exp(r3.normal(0,.3,n)); wait=np.where(d.drivable,0,(d.cycle_days-d.days_pay_or_authorize_repair)*1.4)
    dys=np.ceil(np.where(tl,d.cycle_days*1.4+2,fix*1.4+wait)); u=r3.random(n); done=(d.repair_status=='Completed').values
    out=np.select([~cov,done,~tl&(fix<=1.5)&d.drivable,u<A['second_vehicle'],u<A['second_vehicle']+A['declined']],['No rental coverage','Repair already completed','Short repair, no rental needed','Used second vehicle','Did not want a rental'],'Rental used')
    pay=dys*r3.integers(*A['rental_rate'],n); pay=np.where(nf,pay,np.minimum(pay,A['rental_limit']))
    d['rental_outcome']=out; d['rental_paid']=np.where(out=='Rental used',pay,0.); d['total_paid']=d.paid+d.rental_paid

def expected_total(d):
    """What the claim should cost, using only what is known on day one: repair estimate, minus deductible, plus expected rental."""
    return d.first_estimate-d.deductible+expected_rental(d)
def expected_rental(d): return np.where(d.rental_outcome=='Rental used',(d.first_estimate*A['rental_per_dollar']).round(),0)
GLASS=('windshield','window','sunroof')
def glass_only(d): return d.damage_info.str.lower().apply(lambda t:all(any(g in p for g in GLASS) for p in t.split('; ')))
GATES=[('Coverage confirmed, policy 2+ months old',lambda d,c:d.coverage_confirmed&(d.policy_months>=2)),
 ('No injury reported',lambda d,c:~d.injury_reported),
 ('Fault automatic or not applicable',lambda d,c:d.fault_clear),
 ('Drivable, not a likely total loss',lambda d,c:d.drivable&~d.total_loss),
 ('Not theft, fire or 3+ vehicles',lambda d,c:~d.loss_cause.isin(['Theft or fire','Multi-vehicle'])),
 ('Fraud score 20 or less, 2 or fewer claims',lambda d,c:(d.fraud_score<=20)&(d.prior_claims_3y<=2)),
 ('Expected total payment within the limit',lambda d,c:expected_total(d)<=c),
 ('Three or fewer damaged panels',lambda d,c:pd.to_numeric(d.panels,errors='coerce')<=3),
 ('Damage is not glass only',lambda d,c:~glass_only(d))]
def gates(d,cap): return pd.DataFrame({n:f(d,cap) for n,f in GATES})
def bad(d): return d.x_late_injury|d.x_dispute|d.x_fraud|d.x_cost_jump

STG=['Assign','Confirm coverage','Decide fault','Collect documents','Appraise','Approve','Pay or authorize repair']
def today(d):
    n=len(d); col=(d.coverage!='Non-collision').values; gl=(d.loss_cause=='Glass').values
    S=np.zeros((n,7))
    S[:,0]=ln(.8,.5,n); S[:,1]=ln(1.1,.5,n)+np.where(d.coverage_confirmed,0,ln(3,.5,n))
    S[:,2]=np.where(d.fault_clear,0,ln(6.5,.6,n))   # automatic fault is decided on the first call
    S[:,3]=np.where(d.photos_complete,ln(.4,.5,n),ln(2.6,.6,n))
    S[:,4]=np.where(gl,ln(.8,.5,n),np.where(d.drivable,ln(3.1,.5,n),ln(4.6,.5,n)))
    S[:,4]*=d.repair_status.map({'Completed':.5,'Ongoing':.85}).fillna(1).values
    S[:,5]=ln(1.2,.6,n)+np.where(d.first_estimate>A['cap'],ln(1,.5,n),0)+np.where(d.total_loss,ln(4,.5,n),0)+np.where(d.fraud_score>=21,ln(9,.5,n),0)+np.where(d.injury_reported,ln(2.5,.5,n),0)
    S[:,6]=ln(1.4,.5,n)
    H=.9+.5+np.where(col,np.where(d.fault_clear,.3,2.4),.1)+np.where(d.photos_complete,.2,.7)+np.where(gl,.3,1.0)+.6+.4+np.where(d.injury_reported,2.,0)+np.where(d.total_loss,2.2,0)+np.where(d.fraud_score>=21,4.,0)
    return S,H*np.exp(rng.normal(0,.2,n))
def fast(d):
    n=len(d); col=(d.coverage!='Non-collision').values; F=np.zeros((n,7))
    F[:,0]=ln(.08,.5,n);F[:,1]=ln(.4,.5,n);F[:,2]=0;F[:,3]=ln(.3,.5,n);F[:,4]=ln(.9,.5,n)*np.where(d.repair_status=='Completed',.4,1)
    aud=rng.random(n)<A['audit_rate'];F[:,5]=ln(.2,.5,n)+np.where(aud,ln(.7,.4,n),0);F[:,6]=ln(.9,.4,n)
    return F,(1.55+.5*aud)*np.exp(rng.normal(0,.2,n))
pct=lambda x:round(float(np.mean(x))*100,1)

def score(days,upd,d,noise):
    """How likely to recommend, drawn 0 to 10 and then spread to 0 to 100 (see to100). This is where the synthetic link between time and NPS is built in."""
    z=9.95-.115*np.minimum(days,35)+.75*upd-1.5*d.x_dispute-.7*d.injury_reported-.55*d.total_loss-.4*d.x_cost_jump+noise
    return np.clip(np.round(z),0,10)
def to100(s):
    """0-100 score: promoter 90-100, passive 70-89, detractor 0-69, the same cut points as the usual 0-10 scale."""
    n=len(s); return np.where(s==10,r2.integers(95,101,n),np.where(s==9,r2.integers(90,95,n),s*10+r2.integers(0,10,n)))
def reasons(d,S,sc):
    """Main reason behind the score. Each candidate reason is weighted by what happened on that claim."""
    n=len(d); med=np.median(S,axis=0); X=np.maximum(0,S-med); no=~d.updates_sent.values; cy=d.cycle_days.values
    def best(c): W=np.column_stack([np.broadcast_to(np.asarray(v,float),(n,)) for v in c.values()])*np.exp(r2.normal(0,.35,(n,len(c)))); return np.array(list(c))[W.argmax(1)]
    det=best({'Slow first contact':X[:,0],'Slow coverage confirmation':X[:,1],'Delayed fault decision':X[:,2],'Repeated document requests':X[:,3],'Delayed appraisal':X[:,4],'Slow approval':X[:,5],'Slow payment':X[:,6],
        'Disagreed with fault or amount':6*d.x_dispute,'First estimate too low':2.5*d.x_cost_jump,'Unhappy with total loss offer':3*d.total_loss,'Not kept informed':no*(1+.7*d.customer_calls)})
    pas=best({'Slower than expected':.6+.35*np.maximum(0,cy-9),'Few or no updates':1.6*no,'Smooth, but nothing stood out':1.3,'Too much paperwork':1.2*~d.photos_complete})
    pro=best({'Fast settlement':.35*np.maximum(0,14-cy),'Kept informed throughout':3*d.updates_sent,'Easy photos and paperwork':1.3*d.photos_complete,'Helpful staff':1.4,'Fair settlement':1.1})
    return np.where(sc>=9,pro,np.where(sc<=6,det,pas))
def npsv(x): x=np.asarray(x,float); x=x[~np.isnan(x)]; v=100*(np.mean(x>=90)-np.mean(x<70)) if len(x) else None; return None if v is None else int(np.sign(v)*np.floor(round(abs(v),6)+.5))

if __name__=='__main__':
    from sklearn.linear_model import LogisticRegression
    d=make(); S,H=today(d); fr=np.exp(rng.normal(0,.28,len(d))); S=S*fr[:,None]
    for i,s in enumerate(STG): d['days_'+s.lower().replace(' ','_')]=S[:,i].round(2)
    d['cycle_days']=S.sum(1).round(1); d['handling_hours']=H.round(1)
    d['updates_sent']=rng.random(len(d))<.22
    d['customer_calls']=rng.poisson(np.clip(d.cycle_days/9,.1,6)*np.where(d.updates_sent,.55,1))
    sc=score(d.cycle_days.values,d.updates_sent.values,d,rng.normal(0,2.0,len(d)))
    ans=rng.random(len(d))<A['response']; d['nps_score']=np.where(ans,to100(sc),np.nan); d['nps_reason']=np.where(ans,reasons(d,S,sc),'No response')
    rep=d.reported.values.astype('datetime64[D]'); rep=np.busday_offset(rep,0,roll='forward')
    d['closed']=np.busday_offset(rep,np.ceil(d.cycle_days).astype(int))
    keep=np.where((d.closed>=pd.Timestamp('2025-01-02'))&(d.closed<=pd.Timestamp('2026-12-24')))[0]
    keep=np.sort(rng.choice(keep,N,replace=False)); d=d.iloc[keep].sort_values('closed',kind='stable').reset_index(drop=True); d['claim_id']=[f'SYN-{i+1:05d}' for i in range(N)]
    d['close_year']=d.closed.dt.year
    # simple in hindsight: total payment, after the deductible and with rental, at or under the limit and nothing went wrong
    d['complexity']=np.select([d.injury_reported|d.x_late_injury,d.total_loss,~d.fault_clear|d.x_dispute,d.x_fraud|(d.fraud_score>=21),~d.coverage_confirmed|(d.policy_months<2),~d.drivable,d.loss_cause.isin(['Theft or fire','Multi-vehicle']),d.prior_claims_3y>2],
        ['Injury','Total loss','Complex fault or a dispute','Fraud concern','Coverage question','Not drivable','Theft, fire or 3+ vehicles','Repeat claims'],'None')
    vehicle_age(d); rental(d); damage(d)
    # 'Comprehensive - other' is split from object damage that is not glass, such as a falling branch. Only the label changes, so every other result stays the same
    i=((d.claim_type==COMP+'flying object')&(d.loss_cause=='Animal or object')).values&(np.random.default_rng(17).random(len(d))<.65); d.loc[i,'claim_type']=COMP+'other'
    small=d.total_paid<=A['cap']; d['group']=np.where(small&(d.complexity=='None'),'Simple','Complex')
    simp=(d.group=='Simple').values; D0=d.cycle_days.values; H0=d.handling_hours.values; nz=d.nps_score.values
    G=gates(d,A['cap']); G7=G.all(axis=1); d['lane']=np.where(G7,'Fast track','Standard')
    k=G7.values; yr=d.close_year.values
    R=dict(assumptions=A,n=N)
    def grp(i): return dict(n=int(i.sum()),pct=pct(i),paid_share=round(100*d.total_paid[i].sum()/d.total_paid.sum(),1),avg_cost=round(d.final_cost[i].mean()),avg_ded=round(d.deductible[i].mean()),avg_paid=round(d.paid[i].mean()),avg_rental=round(d.rental_paid[i].mean()),avg_total=round(d.total_paid[i].mean()),rented=pct(d.rental_outcome[i]=='Rental used'),median=round(float(np.median(D0[i])),1),mean=round(D0[i].mean(),1),p90=round(float(np.quantile(D0[i],.9)),1),within5=pct(D0[i]<=5),hours=round(H0[i].mean(),1),calls=round(d.customer_calls[i].mean(),1),responses=int((~np.isnan(nz[i])).sum()),nps=npsv(nz[i]))
    A_=np.ones(N,bool); R['groups']=dict(all=grp(A_),simple=grp(simp),complex=grp(~simp)); R['years']={str(y):dict(simple=grp(simp&(yr==y)),complex=grp(~simp&(yr==y)),all=grp(yr==y)) for y in(2025,2026)}
    R['small_but_complex']=dict(small=pct(small),small_complex_pct=pct(~simp[small.values]),reasons={a:int(b) for a,b in d[small&~simp].complexity.value_counts().items()},nps=npsv(nz[small.values&~simp]),median=round(float(np.median(D0[small.values&~simp])),1))
    BB=[('5 or less',0,5),('5 to 10',5,10),('10 to 15',10,15),('15 to 20',15,20),('Over 20',20,999)]
    R['bands']=[dict(band=b,simple_n=int((simp&(D0>lo)&(D0<=hi)).sum()),simple_resp=int((~np.isnan(nz[simp&(D0>lo)&(D0<=hi)])).sum()),simple=npsv(nz[simp&(D0>lo)&(D0<=hi)]),complex=npsv(nz[~simp&(D0>lo)&(D0<=hi)]),complex_resp=int((~np.isnan(nz[~simp&(D0>lo)&(D0<=hi)])).sum())) for b,lo,hi in BB]
    up=d.updates_sent.values; R['updates']=dict(simple_yes=npsv(nz[simp&up]),simple_no=npsv(nz[simp&~up]),complex_yes=npsv(nz[~simp&up]),complex_no=npsv(nz[~simp&~up]),pct=pct(up))
    R['stages']=[dict(stage=s,simple=round(d.loc[simp,'days_'+s.lower().replace(' ','_')].mean(),2),complex=round(d.loc[~simp,'days_'+s.lower().replace(' ','_')].mean(),2)) for s in STG]
    # the rules: written on 2025, tested on 2026
    go=glass_only(d).values; R['glass_only']=dict(n=int(go.sum()),simple=pct(simp[go]),types=d.claim_type[go].value_counts().to_dict(),causes=d.loss_cause[go].value_counts().to_dict(),removed=int((G.iloc[:,:8].all(axis=1).values&go).sum()),**{f'm_{a}':b for a,b in grp(G.iloc[:,:8].all(axis=1).values&go).items()}); R['simple_not_glass']=int((simp&~go).sum())
    def test(i): t=k&i; return dict(share=pct(k[i]),precision=pct(simp[t]),recall=pct(k[simp&i]),recall_ng=pct(k[simp&i&~go]),n=int(t.sum()))
    R['rule']={str(y):test(yr==y) for y in(2025,2026)}; R['rule']['all']=test(A_)
    # the claims that meet all nine requirements
    left=np.ones(N,bool); fun=[]
    for c in G.columns: g=G[c].values; others=G.drop(columns=[c]).all(axis=1).values; left=left&g; fun.append(dict(req=c,meet=int(g.sum()),left=int(left.sum()),only=int((others&~g).sum())))
    R['funnel']=fun; R['selected']=grp(k); R['not_selected']=grp(~k); R['sel_simple']=pct(simp[k])
    def mix(c,ks=None): v=d[c].astype(str); return [dict(name=x,n=int((v[k]==x).sum()),share=pct(v[k]==x),of_all=round(100*(v[k]==x).sum()/(v==x).sum(),1),paid=round(d.total_paid[k&(v==x).values].mean()),cycle=round(float(np.median(D0[k&(v==x).values])),1),nps=npsv(nz[k&(v==x).values])) for x in (ks or v[k].value_counts().index)]
    R['sel_mix']={c:mix(c) for c in('claim_type','loss_cause','fault_basis','province','channel','panels','repair_status','rental_outcome')}
    # lane simulation
    F,HF=fast(d); ft=F.sum(1); exitc=bad(d).values; U=rng.random(N); eff=A['effect']; HL=H0-(H0-HF)*eff
    R['cap']=[dict(cap=c,eligible=pct(q[yr==2026]),exits=pct(exitc[(yr==2026)&q])) for c in range(2000,10001,1000) for q in [gates(d,c).all(axis=1).values]]
    def scen(sel,u): p=sel&(U<u); return p,np.where(p,np.where(exitc,1.5+D0,ft),D0),np.where(p,np.where(exitc,1.+H0,HL),H0)
    # NPS model: fitted on surveyed claims
    feat=lambda x,up_,i: np.column_stack([np.minimum(x[i],35),np.broadcast_to(up_,(N,))[i].astype(float),d.x_dispute[i],d.injury_reported[i],d.total_loss[i],d.x_cost_jump[i]]).astype(float)
    resp=np.where(~np.isnan(nz))[0]
    def fit(ix):
        X=feat(D0,up,ix); y=np.where(nz[ix]>=90,2,np.where(nz[ix]<70,0,1)); return LogisticRegression(C=1e6,max_iter=2000).fit(X,y)
    def pred(m,x,up_,left,i):
        p=m.predict_proba(feat(x,up_,np.where(i)[0])); return 100*np.mean(p[:,2]-p[:,0])-A['broken_promise']*np.mean(left[i])
    zero=np.zeros(N,bool); one=np.ones(N,bool)
    def outs(m):
        o={}; Dall=np.where(exitc,1.5+D0,ft); o['lane_today']=pred(m,D0,up,zero,k); o['lane_speed']=pred(m,Dall,up,exitc,k); o['lane_both']=pred(m,Dall,one,exitc,k)
        for y,u,upd in PLAN: p,x,_=scen(k,u); o['book_'+y]=pred(m,x,one if upd else (up|p),p&exitc,one); o['complex_'+y]=pred(m,x,one if upd else (up|p),p&exitc,~k)
        o['book_today']=pred(m,D0,up,zero,one); o['complex_today']=pred(m,D0,up,zero,~k); return o
    PLAN=[('2027',.15,False),('2028',.50,True),('2029',.67,True)]
    m0=fit(resp); base=outs(m0); bs=[outs(fit(rng.choice(resp,len(resp)))) for _ in range(200)]
    R['nps']={a:dict(v=round(b),lo=round(np.quantile([x[a] for x in bs],.025)),hi=round(np.quantile([x[a] for x in bs],.975))) for a,b in base.items()}
    # day effect on simple claims with other things equal
    e=np.where(simp)[0]; mk=lambda v: 100*np.mean((lambda p:p[:,2]-p[:,0])(m0.predict_proba(np.column_stack([np.full(len(e),v),feat(D0,up,e)[:,1:]]))))
    R['nps_per_day']=round((mk(5)-mk(10))/5,1)
    Dall=np.where(exitc,1.5+D0,ft).round(1)
    lv=pd.Series(Dall); R['sel_fast']={c:[dict(name=str(x),n=int(i.sum()),within5=pct(Dall[i]<=5),w5=int(np.floor(100*np.mean(Dall[i]<=5)+.5)),leave=pct(exitc[i]),median=round(float(np.median(Dall[i])),1),simple=pct(simp[i])) for x in sorted(d[c][k].astype(str).unique()) for i in [k&(d[c].astype(str)==x).values]] for c in('panels','claim_type','loss_cause')}
    R['lane']=dict(n=int(k.sum()),share=pct(k),ready=pct(k&d.photos_complete.values),photos=pct(d.photos_complete.values[k]),median_today=round(float(np.median(D0[k])),1),median=round(float(np.median(Dall[k])),1),within5_today=pct(D0[k]<=5),within5=pct(Dall[k]<=5),exit=pct(exitc[k]),clean_median=round(float(np.median(ft[k&~exitc])),1),hours_today=round(H0[k].mean(),1),hours=round(np.where(exitc,1+H0,HL)[k].mean(),1),mean_today=round(D0[k].mean(),1),mean=round(Dall[k].mean(),1),work_share=round(100*(H0[k]/7.5).mean()/D0[k].mean(),1))
    R['lane_stages']=[dict(stage=s,today=round(d.loc[k,'days_'+s.lower().replace(' ','_')].mean(),1),fast=round(F[k][:,i].mean(),1)) for i,s in enumerate(STG)]
    R['exit_reasons']=[dict(reason=a,pct=pct(d[c][k])) for a,c in(('First estimate too low','x_cost_jump'),('Fault or amount disputed','x_dispute'),('Injury reported later','x_late_injury'),('Suspected fraud found later','x_fraud'))]
    R['future']=[dict(year='Today',uptake=0,share=0,mean=round(D0.mean(),1),median=round(float(np.median(D0)),1),within5=pct(D0<=5),nps=R['nps']['book_today'])]
    for y,u,upd in PLAN: p,x,_=scen(k,u); R['future'].append(dict(year=y,uptake=u,share=pct(p),mean=round(x.mean(),1),median=round(float(np.median(x)),1),within5=pct(x<=5),nps=R['nps']['book_'+y]))
    R['province']=[dict(province=p,delivery=PROV[p][1],n=len(g),simple=pct(g.group=='Simple'),eligible=pct(g.lane!='Standard'),cycle_simple=round(g[g.group=='Simple'].cycle_days.median(),1),cycle_complex=round(g[g.group!='Simple'].cycle_days.median(),1),nps_simple=npsv(g[g.group=='Simple'].nps_score),nps_complex=npsv(g[g.group!='Simple'].nps_score)) for p,g in d.groupby('province')]
    R['cause']=sorted([dict(cause=c,n=len(g),simple=pct(g.group=='Simple'),simple_n=int((g.group=='Simple').sum()),avg_paid=round(g.total_paid.mean()),cycle=round(g.cycle_days.median(),1),nps=npsv(g.nps_score)) for c,g in d.groupby('loss_cause')],key=lambda r:-r['simple'])
    def cut(c,ks): return [dict(name=x,n=int(i.sum()),pct=pct(i),simple=pct(simp[i]),avg_paid=round(d.total_paid[i].mean()),cycle=round(float(np.median(D0[i])),1),nps=npsv(nz[i]),responses=int((~np.isnan(nz[i])).sum()),eligible=pct(k[i])) for x in ks for i in [(d[c]==x).values]]
    R['types']=sorted(cut('claim_type',sorted(d.claim_type.unique())),key=lambda r:-r['simple']); R['repair']=cut('repair_status',['Not started','Ongoing','Completed','Not applicable (total loss)']); R['fault_cat']=cut('fault_category',['Automatic (decided at FNOL)','Complex (decided after FNOL)','Not applicable']); R['fault_basis']=cut('fault_basis',['Rear-end collision','Left turn across traffic','Unsafe lane change','Collision with parked vehicle','Reversing into stationary vehicle','Both vehicles reversing','Obstructed right of way','Single vehicle accident','Conflicting statements','No clear evidence','Speeding or sign violation alleged','Three or more vehicles','Not applicable'])
    R['fault']=cut('fault_status',['0% at-fault','25% at-fault','50% at-fault','75% at-fault','100% at-fault','Not applicable'])
    d['panels_']=d.panels.astype(str); R['panels']=cut('panels_',['1','2','3','4','Not applicable']); R['rental']=cut('rental_outcome',['Rental used','No rental coverage','Used second vehicle','Did not want a rental','Short repair, no rental needed','Repair already completed'])
    ru=(d.rental_outcome=='Rental used').values; R['rental_avg']=dict(all=round(d.rental_paid[ru].mean()),simple=round(d.rental_paid[ru&simp].mean()),complex=round(d.rental_paid[ru&~simp].mean()),share=round(100*d.rental_paid.sum()/d.total_paid.sum(),1),simple_4000=int(((d.total_paid<=4000)&(d.complexity=='None')).sum()),ded_share=pct(d.deductible>0),ded_avg=round(d.deductible[d.deductible>0].mean()))
    d['fraud_level']=np.select([d.fraud_score<=10,d.fraud_score<=20],['Low','Medium'],'High'); R['fraud']=cut('fraud_level',['Low','Medium','High'])
    d['nps_cat']=np.select([d.nps_score>=90,d.nps_score>=70,d.nps_score>=0],['Promoter','Passive','Detractor'],'No response')
    R['reasons']={c:[dict(reason=a,n=int(b),pct=round(100*b/(d.nps_cat==c).sum(),1),simple=round(100*((d.nps_cat==c)&simp&(d.nps_reason==a)).sum()/((d.nps_cat==c)&simp).sum(),1)) for a,b in d[d.nps_cat==c].nps_reason.value_counts().items()] for c in('Detractor','Passive','Promoter')}
    R['channel']=[dict(channel=c,eligible=pct((g.lane=='Fast track')&g.photos_complete),with_fix=pct(g.lane!='Standard'),n=len(g)) for c,g in d.groupby('channel')]
    pv=(d.delivery!='Public').values
    # cost analysis: what the qualifying claims cost on the standard track, and what they would have cost on the fast track
    H8=np.where(exitc,1.+H0,HL); base_=d.paid.values*~exitc
    def cost(i): s_,f_=H0[i].sum()*A['loaded_rate'],H8[i].sum()*A['loaded_rate']; o_=base_[i].sum()*A['leakage_pct']; return dict(claims=int(i.sum()),standard=float(s_),fast=float(f_),saved=float(s_-f_),overpaid=float(o_),after=float(s_-f_-o_),hours_standard=float(H0[i].sum()),hours_fast=float(H8[i].sum()),days_standard=float(D0[i].sum()),days_fast=float(Dall[i].sum()))
    C=cost(k); run=2*A['run']; C.update(run=run,net=C['after']-run,net_60=C['saved']*A['realise']-C['overpaid']-run,invest=A['invest'],need_time=(C['overpaid']+run)/C['saved'],need_over=(C['saved']-run)/(C['overpaid']/A['leakage_pct']))
    pn_=pd.to_numeric(d.panels,errors='coerce').values
    R['cost']=dict(total=C,years={str(y):cost(k&(yr==y)) for y in(2025,2026)},panels={str(p):cost(k&(pn_==p)) for p in(1,2,3)},rollout=cost(k&pv))
    R['nps']['standard_updates']=dict(v=round(pred(m0,D0,one,zero,k)))
    R['unit']=dict(today=round(C['standard']/C['claims']),fast=round(C['fast']/C['claims']))
    np.save('out/fh.npy',H8.round(3)); np.save('out/ft.npy',Dall); json.dump(R,open('out/results.json','w'),indent=1,default=lambda o:o.item() if hasattr(o,'item') else str(o)); d.to_pickle('out/claims.pkl')
    print(json.dumps(R,default=str))
