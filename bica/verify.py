"""CPU tests of constraints, marginalization, robustness, and checkpoint loading."""
from pathlib import Path
import tempfile
import itertools

import numpy as np
import torch

from joint import Joint, EyeModel
from evaluation import decode, fit
from run import restore


def check():
    torch.manual_seed(73)
    torch.set_num_threads(2)
    x=torch.randn(4,2,8, requires_grad=True)
    m=Joint('spatial')
    with torch.no_grad():
        m.b.normal_()
        m.beta.fill_(.5)
        m.delta.normal_()
        m.w.normal_()
    p=m(x)
    torch.testing.assert_close(p,m(x.flip(1)),atol=1e-5,rtol=1e-5)
    assert (p[:,0,None]+p[:,1:]<=1.00001).all()
    assert len(torch.unique(m.eye,dim=0))==16384
    assert len(torch.unique(m.patient,dim=0))==128
    assert int(m.patient[:,0].sum())==1
    # At zero scores all sides are equally likely. A positive D permits three
    # assignments. An explicit mention on one side leaves two of those three.
    m0=Joint('independent')
    zeros=torch.zeros((1,2,8))
    y=torch.tensor([[0.,1.,0.,0.,0.,0.,0.,0.]])
    obs=torch.full((1,2,7),-1.)
    obs[0,0,0]=1
    a,b,c=m0.log_partitions(m0.energy(zeros),y,obs)
    np.testing.assert_allclose([a.item(),b.item(),c.item()],np.log([16384,3,2]),rtol=1e-6)
    with torch.no_grad():
        fixed=Joint('spatial')
        fixed.beta.fill_(1.0)
        e=fixed.energy(zeros)
        # Two unilateral labels, D and G, on the same eye vs opposite eyes.
        assert e[0,5] > e[0,9]
    y=y.repeat(len(x),1)
    obs=obs.repeat(len(x),1,1)
    loss=m(x,y,obs)
    torch.testing.assert_close(loss,m(x.flip(1),y,obs.flip(1)),atol=1e-5,rtol=1e-5)
    loss.backward()
    assert torch.isfinite(x.grad).all()
    # Exhaustive legal-set comparison of the fast decoder.
    rng=np.random.default_rng(7)
    prob=rng.uniform(.001,.999,(70,8))
    t=rng.uniform(.1,.9,8)
    legal=np.array([[int(not any(bits)),*bits] for bits in itertools.product((0,1),repeat=7)])
    gaps=np.log(prob/(1-prob))-np.log(t/(1-t))
    np.testing.assert_array_equal(decode(prob,t),legal[np.argmax(gaps@legal.T,axis=1)])
    test_scores=np.array([.1308593742,.2,.1,.01],dtype=np.float64)[:,None].repeat(8,1)
    test_y=np.array([1,1,0,0])[:,None].repeat(8,1)
    assert np.all(fit(test_y,test_scores,.9)==test_scores[0])
    l,r=torch.randn(2,3,64,64),torch.randn(2,3,64,64)
    with tempfile.TemporaryDirectory() as tmp:
        for variant in ['max','max_no_text','independent','patient','patient_no_text','spatial','spatial_no_text']:
            model=EyeModel(variant,'debug')
            loss=model(l,r,y[:2],obs[:2])
            if variant.endswith('_no_text'):
                # Eye observations must never influence a study head.
                model.eval()
                torch.testing.assert_close(model(l,r,y[:2],obs[:2]),model(l,r,y[:2],-torch.ones_like(obs[:2])))
            loss.backward()
            assert torch.isfinite(loss)
            model.eval()
            expected=model(l,r)
            torch.testing.assert_close(expected,model(r,l),atol=1e-5,rtol=1e-5)
            dest=Path(tmp)/'best.pt'
            torch.save(dict(model=model.state_dict(),seed=42),dest)
            new=EyeModel(variant,'debug').eval()
            restore(new,dest,42)
            torch.testing.assert_close(expected,new(l,r))
    print('PASS: exact partitions, swapped eyes, partial labels, decision rule, and v6 heads')


if __name__=='__main__':
    check()
