"""新GPL流程的统计方向及训练标签边界。"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd
from fp_research.experiments import gpl_compare as module
from fp_research.evaluation.gpl_verify import recalculate
from fp_research.io import atomic_json, digest


class GplComparisonTests(unittest.TestCase):
    def test_metrics_keep_false_passing_as_positive(self):
        frame=pd.DataFrame(dict(label=[1,1,1,0,0],prediction=[1,1,0,1,0],
            score=[.9,.8,.3,.7,.1],status=['scored']*5))
        negative,positive=recalculate(frame)
        self.assertEqual((positive['tp'],positive['fp'],positive['tn'],positive['fn']),(2,1,1,1))
        self.assertAlmostEqual(positive['recall'],2/3)
        self.assertAlmostEqual(negative['recall'],1/2)
        self.assertAlmostEqual(positive['accuracy'],3/5)

    def test_clap_only_receives_training_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary);folders=[output/f'v{i}' for i in range(4)]
            identities={p:('gpl',p.name) for p in folders}
            parts=[('a',folders[:2],folders[2:]),('b',folders[2:],folders[:2])]
            target=pd.DataFrame([dict(system='gpl',version=p.name,configuration='c',label=i%2)
                for i,p in enumerate(folders)])
            target.to_csv(output/'truth.csv',index=False)
            atomic_json(output/'truth-proof.json',dict(sha256=digest(output/'truth.csv')))
            for p in folders:
                (p/'CLAP').mkdir(parents=True)
                (p/'CLAP/features.csv').write_text('placeholder',encoding='utf-8')
            source=output/'published';source.mkdir()
            (source/'PassingVariants_Classification.py').write_text('source',encoding='utf-8')
            calls=[]
            def execute(repo,method,labels,path,selected,ids,**kwargs):
                split,training,testing=selected[0]
                self.assertEqual({key[1] for key in labels},{p.name for p in training})
                self.assertFalse({key[1] for key in labels}&{p.name for p in testing})
                path.parent.mkdir(parents=True,exist_ok=True)
                pd.DataFrame([dict(system='gpl',version=p.name,configuration='c',method='CLAP',
                    split=split,score=.25,prediction=0,status='scored') for p in testing]).to_csv(path,index=False)
                calls.append(split)
            with patch.object(module,'OUTPUT',output),patch.object(module,'checked_inputs',return_value=([],parts,identities)),\
                 patch.object(module,'tool',return_value=source),patch.object(module,'classify',side_effect=execute),\
                 patch.object(module,'load_features',return_value=(['c'],['TP'],pd.DataFrame({'x':[0.]}))):
                module.baseline('CLAP')
                # 恢复时核对输入及源码协议，并复用已完成折，不重新拟合。
                module.baseline('CLAP')
            self.assertEqual(calls,['a','b'])


if __name__=='__main__':unittest.main()
