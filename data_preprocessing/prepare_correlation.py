import pathlib,json
import pandas as pd
import numpy as np
root=pathlib.Path(__file__).resolve().parents[1];out=root/'data_preprocessing/processed_data/correlation';out.mkdir(parents=True,exist_ok=True)
rows=[];counts=[];summary={}
for task in ['Paintings','Quotes']:
    ds={}
    for typ in ['Behaviour','Pupil','Heart']:
        d=pd.read_excel(next((root/'data').glob(task+typ+'*.xlsx')),header=1 if task=='Paintings' and typ=='Behaviour' else 0)
        d=d.rename(columns={c:'trueID' for c in d if str(c).lower().replace(' ','')=='trueid'})
        ds[typ]=d[d.trueID.notna()&d.trueID.ne('.')].copy()
    b,p,h=[ds[t] for t in ['Behaviour','Pupil','Heart']]
    for sid,beh in b.groupby('trueID'):
        pp=p[p.trueID.eq(sid)&p.phase.eq(0)];hh=h[h.trueID.eq(sid)&h.phase.eq(0)]
        assert not pp['round'].duplicated().any() and not hh['round'].duplicated().any()
        pp=pp.set_index('round');hh=hh.set_index('round');beh=beh.set_index('round').sort_index()
        valid=[]
        for c in sorted(set(pp.index)&set(hh.index)):
            first=2*int(c)-1
            history=beh[beh.index<first]
            if len(history)==0 or first not in beh.index:continue
            pr=pp.loc[c];hr=hh.loc[c];br=beh.loc[first]
            aep_agrees=bool(np.isclose(pr.AEPpayoff,history.payoff.mean()))
            rpe_agrees=bool(np.isclose(pr.SU,br.SU))
            valid.append(int(c))
            rows.append(dict(task=task,trueID=sid,cycle=int(c),prior_decisions=len(history),history_mean_actual_reward=float(history.payoff.mean()),recent_RPE=float(br.SU),pupil_exploration=float(pr.pupilsize),heart_exploration=float(hr.heartrate),subsequent_decision=first,performance=float(br.performance),AC=float(br.AC),SB=float(br.SB),risk=int(br.risk),novelty=int(br.novelty),half=int(br.half),pupil_relative_time=float(pr.times),heart_relative_time=float(hr.times),pupil_original_AEP=float(pr.AEPpayoff),pupil_AEP_agrees=aep_agrees,pupil_RPE_agrees=rpe_agrees,heart_risk_agrees=bool(hr.risk==br.risk),heart_novelty_agrees=bool(hr.novelty==br.novelty)))
        counts.append(dict(task=task,trueID=sid,usable_cycles=len(valid),cycle_numbers=','.join(map(str,valid))))
    cc=pd.DataFrame([x for x in counts if x['task']==task]); rr=pd.DataFrame([x for x in rows if x['task']==task]);good=cc[cc.usable_cycles.gt(0)]
    summary[task]=dict(participants=len(good),cycles=len(rr),min_cycles=int(good.usable_cycles.min()),median_cycles=float(good.usable_cycles.median()),max_cycles=int(good.usable_cycles.max()),counts_distribution=good.usable_cycles.value_counts().sort_index().to_dict(),pupil_AEP_disagreements=int((~rr.pupil_AEP_agrees).sum()),pupil_RPE_disagreements=int((~rr.pupil_RPE_agrees).sum()),heart_risk_disagreements=int((~rr.heart_risk_agrees).sum()),heart_novelty_disagreements=int((~rr.heart_novelty_agrees).sum()))
pd.DataFrame(counts).to_csv(out/'lagged_complete_cycles_per_person.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(rows).to_csv(out/'lagged_reward_physiology_performance.csv',index=False,encoding='utf-8-sig')
(out/'lagged_complete_cycles_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
print(pd.DataFrame(counts).query('usable_cycles>0').to_string(index=False))
