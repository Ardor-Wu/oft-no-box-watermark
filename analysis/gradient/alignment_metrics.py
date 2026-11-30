"""Per-image gradient-alignment metrics: cosine and R_inf.

`gs` and `gv` are the input gradients of the surrogate's and the victim's
decoding losses on the same victim-watermarked image (surrogate: MSE to its own
rounded output; victim: MSE to the true message).
"""
import torch


def metrics(gs, gv):
    """Return cosine(gs, gv) and R_inf(gs, gv) = <gv, sign(gs)> / ||gv||_1.

    No epsilon is added: a zero-norm gradient makes cosine undefined (None), and
    a zero victim gradient makes R_inf undefined (None).
    """
    s, v = gs.detach().reshape(-1).double(), gv.detach().reshape(-1).double()
    if not bool(torch.isfinite(s).all() and torch.isfinite(v).all()):
        raise ValueError('NONFINITE_GRADIENT')
    sn, vn, vl1 = s.norm().item(), v.norm().item(), v.abs().sum().item()
    out = dict(cosine=None, rinf=None)
    if sn > 0 and vn > 0:
        out['cosine'] = (torch.dot(s, v) / (sn * vn)).item()
    if vl1 > 0:
        # Zero source signs contribute zero, not an agreement or disagreement.
        out['rinf'] = (torch.dot(v, s.sign()) / vl1).item()
    return out


def synthetic_checks():
    cases = [([1., -1., 0.], [2., -3., 4.], 5 / 9),
             ([1., 2.], [1., 2.], 1.), ([-1., -2.], [1., 2.], -1.),
             ([0., 0.], [1., 2.], 0.), ([1., 2.], [0., 0.], None)]
    results = []
    for s, v, expected in cases:
        actual = metrics(torch.tensor(s), torch.tensor(v))
        assert actual['rinf'] is None if expected is None else abs(actual['rinf'] - expected) < 1e-12
        results.append(actual)
    assert results[3]['cosine'] is None and results[3]['rinf'] == 0
    assert results[4]['cosine'] is None and results[4]['rinf'] is None
    assert abs(results[0]['cosine'] - 5 / (58 ** .5)) < 1e-12
    return results


if __name__ == '__main__':
    synthetic_checks()
    print('ok')
