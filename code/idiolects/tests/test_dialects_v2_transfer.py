import numpy as np
from dialects_v2.transfer import panel, moments, slopes


def test_cross_family_cells_and_absorption():
    w,r,resid = panel()
    assert len(r)==26 and (w!=r).all()
    assert not any({a,b} in ({0,1},{2,3}) for a,b in zip(w,r))
    assert np.allclose(resid @ resid,resid)
    assert np.allclose((w+2*r) @ resid,0)
    assert np.linalg.matrix_rank(resid)==15


def test_train_scale_and_signs():
    w,r,resid = panel()
    rng = np.random.default_rng(13)
    x = rng.normal(size=(40,26))
    y = -x+.1*(w+2*r)
    m = moments(x,y,np.arange(40)//2,rng,20)
    assert m.shape==(21,3,26)
    assert np.allclose(m[0,0],x.mean(0))
    assert np.allclose(m[0,1],(x**2).mean(0))
    a = slopes(m,m,r,resid)
    assert np.all(a>0)
    shifted = m.copy()
    shifted[:,0] *= -1
    shifted[:,1] *= 10
    changed = slopes(m,shifted,r,resid)
    assert np.allclose(a[:,0],-changed[:,0])
    assert np.allclose(a[:,1:],changed[:,1:])


def test_normalization_is_based_on_scored_tokens():
    import pytest
    from dialects_v2.normalizations import scale
    x = np.array([[[1.,2.],[3.,4.]]])
    count = np.array([[[6,3],[4,2]]])
    nbytes = np.array([[9,8]])
    nwords = np.array([[3,2]])
    out=scale(x,count,nbytes,nwords)
    assert np.allclose(out["utf8_byte_nll"],[[[2/3,2/3],[1.5,1.]]])
    assert np.allclose(out["per_word_nll"],[[[2.,2.],[6.,4.]]])
    assert np.allclose(out["per_token_nll"],x)
    with pytest.raises(ValueError):
        scale(x,count,nbytes,nwords*0)
