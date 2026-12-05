import json,pathlib,math
import numpy as np
import pandas as pd
root=pathlib.Path(__file__).resolve().parents[1]
out=root/'data_preprocessing/processed_data'
d=pd.read_csv(out/'correlation/lagged_reward_physiology_performance.csv')
seed=20261120
records=[];splits={}
for task in ['Paintings','Quotes']:
    z=d[d.task.eq(task)]
    ids=np.array(sorted(z.trueID.unique()))
    # Independent deterministic generator for each task.
    perm=np.random.default_rng(seed).permutation(ids)
    nvalid=math.ceil(len(ids)*.2)
    valid=sorted(perm[:nvalid].tolist());train=sorted(perm[nvalid:].tolist())
    assert not set(valid)&set(train)
    assert set(valid)|set(train)==set(ids)
    splits[task]={'train':train,'validation':valid,'train_participants':len(train),'validation_participants':len(valid),'train_rows':int(z.trueID.isin(train).sum()),'validation_rows':int(z.trueID.isin(valid).sum())}
    for subset,names in [('train',train),('validation',valid)]:
        records.extend(dict(task=task,trueID=sid,split=subset,n_cycles=int(z.trueID.eq(sid).sum())) for sid in names)
payload={'seed':seed,'validation_fraction':.2,'unit':'trueID; all cycles for a participant stay together','source':'lagged_reward_physiology_performance.csv','method':'Sorted unique IDs per task, NumPy default_rng(seed).permutation; first ceil(0.2*N) IDs to validation. No stratification.','splits':splits}
(out/'participant_train_validation_split.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
pd.DataFrame(records).to_csv(out/'participant_train_validation_split.csv',index=False,encoding='utf-8-sig')
print(json.dumps(payload,indent=2))
