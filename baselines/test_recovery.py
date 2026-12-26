"""Offline numerical and resume regression tests using a tiny CPU model, no image files."""
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

import experiment as e


class MiniDataset(Dataset):
    def __init__(self,train):
        self.train=train

    def __len__(self):
        return 12

    def __getitem__(self,i):
        x=torch.arange(6,dtype=torch.float32)/10+i/100
        if self.train:
            x+=float(random.random()+np.random.rand())*.1
        y=torch.zeros(8)
        y[i%8]=1.
        if i in (3,5):
            y[2]=1.
        return x.reshape(1,2,3),x.flip(0).reshape(1,2,3),y,i


class Tiny(nn.Module):
    def __init__(self,key=None,pretrained=False):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(6,10),nn.BatchNorm1d(10),nn.GELU())
        self.head=nn.Sequential(nn.Dropout(.1),nn.Linear(10,8))

    def logits(self,l,r):
        a,b=self.head(self.encoder(torch.cat([l,r]).flatten(1))).chunk(2)
        return (a+b)*.5

    def forward(self,l,r,y):
        return nn.functional.binary_cross_entropy_with_logits(self.logits(l,r),y)


def fake_loader(frame,args,train=False):
    return DataLoader(MiniDataset(train),batch_size=args.batch,shuffle=train)


class Recovery(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name)
        self.args=SimpleNamespace(batch=2,accum=2,workers=0,device='cpu',freeze=1,epochs=3,
                                  patience=12,precision='auto',out=self.base,tta=True)
        self.parts={'train':None,'val':None,'test':None}
        for name,val in [('loader',fake_loader),('MeanBaseline',Tiny)]:
            mock=patch.object(e,name,val)
            mock.start()
            self.addCleanup(mock.stop)

    def run_seed(self,sub):
        self.args.out=self.base/sub
        e.train_one(self.args,self.parts,'resnet50',42)
        return e.run_path(self.args,'resnet50',42)

    def assert_same(self,a,b):
        first=e.read(a/'history.json')
        second=e.read(b/'history.json')
        self.assertEqual(len(first),len(second))
        for fi,se in zip(first,second):
            for field in ('epoch','loss','val_mAP'):
                self.assertEqual(fi[field],se[field])
        self.assertEqual((a/'val_predictions.csv').read_bytes(),(b/'val_predictions.csv').read_bytes())

    def test_old_partial_archived_and_completed_reused(self):
        self.args.out=self.base/'old'
        p=e.run_path(self.args,'resnet50',42)
        p.mkdir(parents=True)
        e.save(p/'config.json',e.spec('resnet50',42,self.args))
        (p/'best.pt').write_bytes(b'old checkpoint')
        e.save(p/'history.json',[{'epoch':16}])
        self.run_seed('old')
        archived=list(p.parent.glob('seed_42.unfinished.*'))
        self.assertEqual(len(archived),1)
        self.assertEqual((archived[0]/'best.pt').read_bytes(),b'old checkpoint')
        self.assertEqual(e.read(archived[0]/'history.json'),[{'epoch':16}])
        with patch.object(e,'fit',side_effect=AssertionError('unnecessary retraining')):
            self.run_seed('old')
        e.test_one(self.args,self.parts,'resnet50',42)
        self.assertTrue((p/'test_ready.json').is_file())

    def test_interrupt_after_unfreeze(self):
        ref=self.run_seed('ref')
        original=e.snapshot
        def interrupt(*args):
            original(*args)
            if len(args[7])==2:
                raise KeyboardInterrupt()
        with patch.object(e,'snapshot',interrupt),self.assertRaises(KeyboardInterrupt):
            self.run_seed('crash')
        resumed=self.run_seed('crash')
        self.assert_same(ref,resumed)
        self.assertFalse((resumed/e.RESUME).exists())

    def test_precision_retry_after_bad_running_stat(self):
        ref=self.run_seed('ref')
        original=e.predict
        called=[]
        def fail_once(model,*args,**kwargs):
            if 'epoch=2 ' in kwargs.get('stage','') and not called:
                called.append(True)
                model.encoder[1].running_var.fill_(float('nan'))
            return original(model,*args,**kwargs)
        with patch.object(e,'predict',fail_once),patch.object(e,'train_precision',return_value='bf16'):
            retried=self.run_seed('retry')
        self.assert_same(ref,retried)
        msg=e.read(retried/'numeric_epoch_02_bf16.json')
        self.assertIn('running_var',msg['failure'])
        self.assertEqual(e.read(retried/'history.json')[-1]['train_precision'],'fp32')

    def test_permanent_nan_is_not_accepted(self):
        with patch.object(Tiny,'logits',return_value=torch.full((2,8),float('nan'))),self.assertRaises(FloatingPointError):
            self.run_seed('nan')
        path=e.run_path(self.args,'resnet50',42)
        self.assertTrue((path/e.RESUME).is_file())
        self.assertFalse((path/'selected.json').exists())
        self.assertFalse((path/'val_predictions.csv').exists())
        self.assertFalse((path/'best.pt').exists())

    def test_bad_flip_and_swap(self):
        valid=fake_loader(None,self.args)
        for swap,view in [(True,'swap'),(False,'tta_flip')]:
            model=Tiny()
            vals=[torch.zeros((2,8)),torch.full((2,8),float('inf'))]
            with patch.object(model,'logits',side_effect=vals),self.assertRaisesRegex(FloatingPointError,view):
                e.predict(model,valid,self.args,check_swap=swap)


if __name__=='__main__':
    unittest.main()
