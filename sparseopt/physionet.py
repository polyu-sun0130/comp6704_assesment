"""Read-only adapter for the existing Verified29 canonical store and fivefold JSONs.

No new labels or split assignments are inferred from signals. Personal references
are computed exclusively from each split's declared enrollment rows.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def signal_stats(x,fs):
    x=np.asarray(x,dtype=np.float64)
    q=np.quantile(x,[.25,.5,.75],axis=1).T
    t=np.arange(x.shape[1],dtype=float)/fs; t-=t.mean()
    centered=x-x.mean(axis=1,keepdims=True)
    return np.column_stack((x.mean(axis=1),x.std(axis=1),np.sqrt(np.mean(x*x,axis=1)),
                            q[:,1],q[:,2]-q[:,0],x.min(axis=1),x.max(axis=1),
                            np.mean(np.abs(np.diff(x,axis=1)),axis=1),centered@t/(t@t)))


def spectrum(x,fs,bands):
    x=np.asarray(x,dtype=np.float64); z=x-x.mean(axis=1,keepdims=True)
    power=np.abs(np.fft.rfft(z*np.hanning(x.shape[1]),axis=1))**2
    power[:,0]=0.; freq=np.fft.rfftfreq(x.shape[1],1./fs)
    total=power.sum(axis=1); denom=np.maximum(total,1e-20)
    fractions=[power[:,(freq>=lo)&(freq<hi)].sum(axis=1)/denom for lo,hi in bands]
    dom=freq[np.argmax(power,axis=1)]; prob=power/denom[:,None]
    entropy=-np.sum(prob*np.log(np.maximum(prob,1e-20)),axis=1)/np.log(power.shape[1])
    return np.column_stack([dom,entropy,*fractions])

STAT_NAMES=['mean','std','rms','median','iqr','min','max','mean_abs_diff','slope']


def extract(data_path):
    with np.load(data_path,allow_pickle=False) as z:
        req={'subject','condition','ppg','eda','acc','recording_id','start_utc'}
        if req-set(z.files): raise ValueError(f'Missing canonical keys: {sorted(req-set(z.files))}')
        subject=z['subject'].astype(str); cond=np.char.lower(np.char.strip(z['condition'].astype(str)))
        recording=z['recording_id'].astype(str); start=z['start_utc']
        ppg=z['ppg']; eda=z['eda']; acc=z['acc']
    n=len(subject)
    for name,a,shape in [('ppg',ppg,(n,1920)),('eda',eda,(n,120)),('acc',acc,(n,960,3))]:
        if a.shape!=shape or not np.isfinite(a).all(): raise ValueError(f'Invalid {name} shape/values: {a.shape}')
    if cond.shape!=(n,) or len(recording)!=n or len(start)!=n: raise ValueError('Invalid metadata lengths')
    if not set(cond).issubset({'rest','stress','aerobic','anaerobic'}): raise ValueError('Unexpected condition names')
    # Work in chunks to avoid excessive memory use on the full canonical NPZ.
    feature_chunks=[[],[],[]]
    names_ppg=[f'PPG_{s}' for s in STAT_NAMES]+['PPG_dom_freq','PPG_spectral_entropy','PPG_power_0.5_1.5Hz','PPG_power_1.5_3Hz','PPG_power_3_8Hz']
    names_eda=[f'EDA_{s}' for s in STAT_NAMES]+['EDA_dom_freq','EDA_spectral_entropy','EDA_power_0.03_0.2Hz','EDA_power_0.2_0.8Hz']
    names_acc=[f'ACC_{axis}_{s}' for axis in ('x','y','z','mag') for s in STAT_NAMES]+['ACC_mag_dom_freq','ACC_mag_spectral_entropy','ACC_mag_power_0.3_2Hz','ACC_mag_power_2_6Hz','ACC_mag_power_6_12Hz']
    for i in range(0,n,512):
        sl=slice(i,i+512); a=acc[sl].astype(float); mag=np.linalg.norm(a,axis=2)
        feature_chunks[0].append(np.column_stack((signal_stats(ppg[sl],64),spectrum(ppg[sl],64,[(.5,1.5),(1.5,3),(3,8)]))))
        feature_chunks[1].append(np.column_stack((signal_stats(eda[sl],4),spectrum(eda[sl],4,[(.03,.2),(.2,.8)]))))
        feature_chunks[2].append(np.column_stack([*(signal_stats(a[:,:,j],32) for j in range(3)),signal_stats(mag,32),spectrum(mag,32,[(.3,2),(2,6),(6,12)])]))
    features=np.column_stack([np.concatenate(a,axis=0) for a in feature_chunks])
    if not np.isfinite(features).all(): raise ValueError('Nonfinite features')
    return dict(features=features,subject=subject,condition=cond,recording_id=recording,start_utc=start,
                sizes=[len(names_ppg),len(names_eda),len(names_acc)],feature_names=names_ppg+names_eda+names_acc)


def parse_start(values):
    """Seconds if numeric, UTC seconds if datetime-like; fail on ambiguous/unparseable values."""
    a=np.asarray(values)
    if np.issubdtype(a.dtype,np.number):
        t=a.astype(float)
        if np.median(np.abs(t))>1e12:
            raise ValueError('Numeric timestamps appear not to be seconds; confirm the store convention.')
    else:
        # Some canonical stores serialize Unix seconds as strings.
        try: t=a.astype(float)
        except (ValueError,TypeError):
            dt=pd.to_datetime(a,utc=True,errors='raise')
            t=np.asarray(dt.astype('int64'),dtype=float)/1e9
    if not np.isfinite(t).all() or np.min(t)<1e9 or np.max(t)>2.2e9:
        raise ValueError('Canonical start_utc must encode actual Unix seconds (not row indices or milliseconds).')
    return t


def checked_folds(data,split_dir,k=8,embargo=30.):
    n=len(data['subject']); all_test_subjects=[]; all_test_idx=[]; folds=[]
    times=parse_start(data['start_utc'])
    for fold in range(1,6):
        path=Path(split_dir)/f'fold_{fold}.json'; raw=json.loads(path.read_text())
        if int(raw['fold'])!=fold: raise ValueError(f'Fold identifier mismatch: {path}')
        subjects=[set(map(str,raw[name])) for name in ('train_subjects','valid_subjects','test_subjects')]
        if any(subjects[i]&subjects[j] for i in range(3) for j in range(i+1,3)) or len(set.union(*subjects))!=29:
            raise ValueError(f'Fold {fold}: expected 29 disjoint subjects')
        if sorted(map(len,subjects)) not in ([5,6,18],[6,6,17]): raise ValueError(f'Unexpected subject group sizes in fold {fold}')
        all_test_subjects.extend(subjects[2]); blocks={}; seen=set(); audit=[]
        for prefix,sub in zip(('tr','va','te'),subjects):
            idx={}
            for role in ('ref','eval'):
                vals=raw[f'{prefix}_{role}']
                if not isinstance(vals,list) or any(not isinstance(v,int) or isinstance(v,bool) for v in vals): raise ValueError('Expected integer row indices')
                ids=np.asarray(vals,dtype=int)
                if len(ids)==0 or np.any(ids<0) or np.any(ids>=n) or len(np.unique(ids))!=len(ids): raise ValueError('Invalid or duplicate indices')
                if seen.intersection(ids.tolist()): raise ValueError('Reference/evaluation row overlap')
                seen.update(ids.tolist())
                if set(data['subject'][ids])!=sub: raise ValueError(f'{fold} {prefix}_{role}: subject mismatch')
                conditions=set(data['condition'][ids])
                if conditions!={'rest'} and role=='ref': raise ValueError('Non-rest enrollment')
                if role=='eval' and conditions!={'rest','stress'}: raise ValueError('Invalid evaluation labels')
                idx[role]=ids
            for s in sorted(sub):
                ref=idx['ref'][data['subject'][idx['ref']]==s]
                ev=idx['eval'][data['subject'][idx['eval']]==s]
                if len(ref)!=k: raise ValueError(f'{fold} {s}: expected {k} enrollment windows')
                # Reproduce the original split generator's earliest-rest selection
                # and rest-only embargo rule exactly (30-s duration, 30-s embargo).
                rest=np.flatnonzero((data['subject']==s)&(data['condition']=='rest'))
                rest=rest[np.argsort(times[rest],kind='stable')]
                first_record=data['recording_id'][rest[0]]
                expected=rest[data['recording_id'][rest]==first_record][:k]
                if set(expected.tolist())!=set(ref.tolist()):
                    raise ValueError(f'{fold} {s}: enrollment differs from earliest {k} rest rows')
                keep=np.ones(len(rest),dtype=bool)
                for r in ref:
                    same=data['recording_id'][rest]==data['recording_id'][r]
                    bad=same & (times[rest]<times[r]+30.+embargo) & (times[rest]+30.+embargo>times[r])
                    keep &= ~bad
                expected_eval=set(rest[keep].tolist())|set(np.flatnonzero((data['subject']==s)&(data['condition']=='stress')).tolist())
                if set(ev.tolist())!=expected_eval:
                    raise ValueError(f'{fold} {s}: evaluation rows differ from original rest embargo/all stress rule')
            blocks[prefix]=idx
            audit.append(dict(fold=fold,partition=prefix,subjects=len(sub),enrollment=len(idx['ref']),evaluation=len(idx['eval']),rest=int(np.sum(data['condition'][idx['eval']]=='rest')),stress=int(np.sum(data['condition'][idx['eval']]=='stress'))))
        all_test_idx.extend(blocks['te']['eval'].tolist())
        folds.append((fold,blocks,audit))
    if len(all_test_subjects)!=29 or len(set(all_test_subjects))!=29 or len(all_test_idx)!=len(set(all_test_idx)):
        raise ValueError('Outer test folds do not partition subjects/rows exactly once')
    return folds


def fold_features(data,blocks):
    X=data['features']; S=data['subject']; C=data['condition']
    transformed={}
    for name,idx in blocks.items():
        ref,ev=idx['ref'],idx['eval']; base={s:X[ref[S[ref]==s]].mean(axis=0) for s in set(S[ref])}
        delta=X[ev]-np.stack([base[s] for s in S[ev]])
        transformed[name]=(np.column_stack((X[ev],delta)),(C[ev]=='stress').astype(int))
    scaler=StandardScaler().fit(transformed['tr'][0]); result={}
    for name,(x,y) in transformed.items(): result[name]=(scaler.transform(x),y)
    return result,data['sizes']*2,data['feature_names']+[f'Delta_{s}' for s in data['feature_names']]
