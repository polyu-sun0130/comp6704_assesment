"""Synthetic fixture tests only; no claims about genuine PhysioNet performance."""
import unittest,tempfile,json
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
from sparseopt.physionet import extract,checked_folds,fold_features


class AdapterTests(unittest.TestCase):
    def fixture(self,root):
        rng=np.random.default_rng(31); S=[]; C=[]; T=[]; R=[]; ref={}; ev={}
        subjects=[f'P{i:02}' for i in range(29)]
        for s in subjects:
            base=len(S); ref[s]=list(range(base,base+8)); ev[s]=[base+8,base+9,base+10,base+11]
            S.extend([s]*12); C.extend(['rest']*10+['stress']*2)
            T.extend([1_600_000_000.+t for t in [0,10,20,30,40,50,60,70,140,150,180,200]])
            R.extend([s+'_r']*12)
        n=len(S); data=Path(root)/'fixture.npz'
        np.savez(data,subject=np.array(S),condition=np.array(C),start_utc=np.array(T),recording_id=np.array(R),
                 ppg=rng.normal(size=(n,1920)).astype('float32'),eda=rng.normal(size=(n,120)).astype('float32'),acc=rng.normal(size=(n,960,3)).astype('float32'))
        split=Path(root)/'splits'; split.mkdir(); groups=[list(g) for g in np.array_split(subjects,5)]
        for i in range(5):
            test=groups[i]; val=groups[(i+1)%5]; train=[s for s in subjects if s not in test+val]
            d=dict(fold=i+1,train_subjects=train,valid_subjects=val,test_subjects=test)
            for p,sub in [('tr',train),('va',val),('te',test)]:
                d[p+'_ref']=[x for s in sub for x in ref[s]]; d[p+'_eval']=[x for s in sub for x in ev[s]]
            (split/f'fold_{i+1}.json').write_text(json.dumps(d))
        return data,split

    def test_fivefold_and_features(self):
        with tempfile.TemporaryDirectory() as root:
            data,split=self.fixture(root); d=extract(data); folds=checked_folds(d,split)
            self.assertEqual(len(folds),5)
            sets,sizes,names=fold_features(d,folds[0][1]); self.assertEqual(len(sizes),6)
            self.assertEqual(sum(sizes),len(names)); self.assertEqual(sets['tr'][0].shape[1],len(names))
            assert_allclose(sets['tr'][0].mean(0),0.,atol=1e-10)
            self.assertEqual(sum(len(x[1]['te']['eval']) for x in folds),29*4)
            # Invalid split must fail instead of silently proceeding.
            path=split/'fold_1.json'; raw=json.loads(path.read_text()); raw['te_eval'][0]=raw['te_ref'][0];path.write_text(json.dumps(raw))
            with self.assertRaises(ValueError): checked_folds(d,split)

if __name__=='__main__': unittest.main()
