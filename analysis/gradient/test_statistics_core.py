import unittest
import itertools
from fractions import Fraction
import numpy as np

import statistics_core as sc


class CoreTests(unittest.TestCase):
    def test_outcomes_boundaries_and_margin_units(self):
        z=sc.outcomes(np.array([1,2,18,19,4,5,25,26]),np.array([20]*4+[30]*4))
        np.testing.assert_array_equal(z['evasion'],[0,1,1,0,0,1,1,0])
        np.testing.assert_array_equal(z['margin_bits'],[-1,0,0,-1,-1,0,0,-1])
        np.testing.assert_array_equal(z['lower_tail_bits2'],np.ones(8))
        with self.assertRaises(ValueError): sc.outcomes(np.array([1.5]),np.array([20]))

    def test_weighted_ranks_replication_and_sign_ties_constant(self):
        x=np.array([1.,2.,2.,4.]); y=np.array([4.,2.,2.,1.])
        # Independent plain implementation: expand integer multiplicities, average ranks.
        w=np.array([2,1,3,2]); expanded=np.repeat(np.arange(4),w)
        ex=np.repeat(x,w); ey=np.repeat(y,w)
        rx=np.array([np.mean(np.flatnonzero(np.sort(ex)==v))+1 for v in np.sort(ex)])
        # Direct rank values for each expanded observation.
        def plain_rank(a): return np.array([1+np.sum(a<v)+(.5*(np.sum(a==v)-1)) for v in a])
        expected=np.corrcoef(plain_rank(ex),plain_rank(ey))[0,1]
        self.assertAlmostEqual(sc.weighted_spearman(x,y,w),expected)
        self.assertAlmostEqual(sc.weighted_spearman(x,x),1.)
        self.assertAlmostEqual(sc.weighted_spearman(x,-x),-1.)
        self.assertTrue(np.isnan(sc.weighted_spearman(np.ones(4),x)))
        self.assertEqual(sc.weighted_spearman(x,y),np.corrcoef(plain_rank(x),plain_rank(y))[0,1])

    def test_rows_duplicate_missing_and_hash_conflict(self):
        def row(i, src=2, msg='m', inp='i'):
            return dict(victim_cfg=0,victim_ckpt_sha256='vc',victim_index=1,
                        source_cfg=0,source_ckpt_sha256=f's{src}',dataset='DB',bits=20,
                        image_id=f'DB:{i}',source_index=src,message_sha256=msg,input_sha256=inp,
                        bit_errors=2,cosine=.1,rinf=-.2,canonical_binding='bound',receipt_id='receipt')
        rows=[row(i) for i in range(2)]
        self.assertFalse(sc.validate_rows(rows,formal=False)['effects_available'])
        with self.assertRaisesRegex(ValueError,'duplicate'): sc.validate_rows(rows+[rows[0]],formal=False)
        with self.assertRaisesRegex(ValueError,'hash conflict'): sc.validate_rows(rows+[row(0,msg='x')],formal=False)
        with self.assertRaisesRegex(ValueError,'verified'): sc.validate_rows(rows,formal=True)

    def test_draw_shapes_shared_and_interval_invalid(self):
        a=sc.draw_weights(8); b=sc.draw_weights(8)
        for k in a: np.testing.assert_array_equal(a[k],b[k])
        np.testing.assert_array_equal(a['image'].sum(2),100)
        np.testing.assert_array_equal(a['source_config'].sum(2),50)
        np.testing.assert_array_equal(a['same_method'].sum(2),50)
        self.assertFalse(sc.interval([1,np.nan])['available'])
        self.assertTrue(sc.interval([1,2,3])['available'])

    def test_rank_association_separates_victims(self):
        x=np.tile(np.arange(5.),(2,256,1)); y=x.copy(); y[1]=-y[1]
        result=sc.rank_associations(x,y)
        self.assertAlmostEqual(result['victim1']['overall']['run'],1.)
        self.assertAlmostEqual(result['victim2']['overall']['run'],-1.)
        self.assertAlmostEqual(result['victim1']['overall']['within'],1.)
        self.assertAlmostEqual(result['combined']['overall']['run'],sc.weighted_spearman(x.ravel(),y.ravel()))

    def test_combined_is_not_mean_of_correlations(self):
        x=np.tile(np.arange(3.),(2,256,1)); y=x.copy()
        x[1]+=100; y[1]-=100
        result=sc.rank_associations(x,y)
        self.assertAlmostEqual(result['victim1']['overall']['run'],1.)
        self.assertAlmostEqual(result['victim2']['overall']['run'],1.)
        self.assertLess(result['combined']['overall']['run'],0)
        self.assertAlmostEqual(result['combined']['overall']['run'],sc.weighted_spearman(x.ravel(),y.ravel()))

    def test_factor_coefficients_against_explicit_contrasts(self):
        metadata=[dict(zip(('method','arch','bits','dataset'),v)) for v in itertools.product(range(2),repeat=4)]
        maps=sc.configuration_coefficients(metadata); coefficients=maps['coefficients']
        rng=np.random.default_rng(5); matrix=rng.normal(size=(16,16))
        estimates=np.einsum('qvs,vs->q',coefficients,matrix)
        self.assertEqual(len(maps['estimand_names']),len(estimates))
        diagonal=np.trace(matrix)/16
        self.assertAlmostEqual(estimates[13],diagonal-(matrix.sum()-np.trace(matrix))/240)
        for f in range(4):
            alt=[v^(1<<(3-f)) for v in range(16)]
            expected=np.mean([matrix[v,v]-matrix[v,alt[v]] for v in range(16)])
            self.assertAlmostEqual(estimates[5+f],expected)
            same=[];different=[]
            for v in range(16):
                for s in range(16):
                    (same if metadata[v][list(metadata[v])[f]]==metadata[s][list(metadata[s])[f]] else different).append(matrix[v,s])
            self.assertAlmostEqual(estimates[9+f],np.mean(same)-np.mean(different))
        result=sc.summarize_hierarchy(np.stack([matrix,matrix]),metadata)
        self.assertEqual(result['combined']['dataset'][0].shape,(8,16))

    def test_source_exclusions_and_degenerate_pool(self):
        w=np.tile(np.arange(1,51),(16,1)); out=sc.normalize_source_weights(w,np.repeat([0,1],8))
        self.assertEqual(out.shape,(2,16,50))
        self.assertTrue((out[0,:,0]==0).all()); self.assertTrue((out[1,:,1]==0).all())
        np.testing.assert_allclose(out.sum(axis=2),1)
        self.assertAlmostEqual(out[0,0,1],2/(1275-1))
        z=np.zeros((16,50)); z[:,0]=50
        out=sc.normalize_source_weights(z,np.repeat([0,1],8))
        self.assertTrue(np.isnan(out[0,:,1:]).all())
        self.assertTrue(np.isfinite(out[1]).all())

    def test_weighted_within_reference(self):
        x=np.array([[1.,2,3],[3,1,2],[4,4,4]])
        y=np.array([[2.,1,3],[1,2,3],[1,1,1]])
        w=np.array([[1,4,2],[4,1,1],[1,2,3]])
        cov=xx=yy=0
        def rank(a):return np.array([np.sum(a<t)+.5*np.sum(a==t) for t in a])/len(a)
        for a,b,c in zip(x,y,w):
            ra=rank(np.repeat(a,c))-.5;rb=rank(np.repeat(b,c))-.5
            cov+=np.mean(ra*rb);xx+=np.mean(ra*ra);yy+=np.mean(rb*rb)
        self.assertAlmostEqual(sc._within_one(x,y,w),cov/np.sqrt(xx*yy))

    def test_exact_keys_and_margin_strata(self):
        big=2**60
        np.testing.assert_allclose(sc.weighted_midrank(np.array([big,big+1,big+2])),[1/6,1/2,5/6])
        np.testing.assert_allclose(sc.weighted_midrank(np.array([Fraction(1,3),Fraction(2,6),Fraction(1,2)],dtype=object)),[1/3,1/3,5/6])
        self.assertTrue(np.isnan(sc.weighted_spearman([1,2],[2,1],[0,0])))
        for w in ([-1,2],[np.nan,1],[np.inf,1]):
            with self.assertRaises(ValueError):sc.weighted_midrank([1,2],w)
        x=np.tile(np.arange(3.),(2,256,1)); ds=np.repeat(['db','mj'],128); bits=np.tile(np.repeat([20,30],64),2)
        result=sc.rank_associations(x,x,datasets=ds,bits=bits,outcome='margin_bits')
        self.assertNotIn('overall',result['combined'])
        self.assertEqual(len(result['combined']),4)

    def test_exact_config_aggregation_preserves_fractional_ties(self):
        numerator=np.zeros((2,256,3),dtype=np.int64)
        weights=np.ones_like(numerator)
        for c in range(256):
            numerator[:,c]=[0,1,1]
            weights[:,c]=[1,1,0] if c%2==0 else [2,1,1]
        x=np.broadcast_to(np.arange(256)[None,:,None],numerator.shape).astype(float)
        result=sc.rank_associations(x,numerator/100,weights,
                                   exact={'numerator':numerator,'denominator':100})
        for victim in ('combined','victim1','victim2'):
            # Both multiplicity patterns give exactly 1/200: outcome variance is zero.
            self.assertTrue(np.isnan(result[victim]['overall']['config']))
        with self.assertRaisesRegex(ValueError,'integer multiplicities'):
            sc.rank_associations(x,numerator/100,weights+.1,
                                 exact={'numerator':numerator,'denominator':100})


if __name__=='__main__': unittest.main()
