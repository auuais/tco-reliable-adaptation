import unittest

import audit_tco_reference_camera_consistency as a
import numpy as np


class TestCameraAudit(unittest.TestCase):
    def test_exact_plane_and_occlusion_sign(self):
        h,w=15,25
        K=np.repeat(np.array([[[20.,0,12],[0,20.,7],[0,0,1]]]),5,axis=0)
        e=np.tile(np.eye(4)[:3],(5,1,1))
        e[:,0,3]=np.arange(5)*.1
        v,u=np.indices((h,w))
        x=np.stack((u,v,np.ones_like(u)),axis=-1)
        points=np.stack([(x@np.linalg.inv(k).T*2.-ex[:,3])@ex[:,:3] for ex,k in zip(e,K)])
        result=a.depth_check(points,np.ones((5,h,w),bool),e,K,100,24)
        self.assertEqual(result["nonempty_pairs"],20)
        self.assertEqual(result["pooled"]["agreement_1pct"],1.)
        self.assertLess(result["pooled"]["med_abs_mm"],1e-8)
        s=a.stats(np.array([-.2,.0,.2]),np.ones(3))
        self.assertEqual([s[k] for k in ("possibly_occluded","near_surface","source_in_front")],[1,1,1])

    def test_correspondences_follow_independently_projected_ray(self):
        ka=np.array([[320.,0,250],[0,320.,160],[0,0,1.]])
        kb=np.array([[325.,0,250],[0,315.,160],[0,0,1.]])
        ea=np.eye(4)[:3].copy();eb=ea.copy();eb[:,3]=[-.23,.07,0.]
        X=np.array([[.1,.2,2.],[-.3,.4,3.],[.2,-.3,4.]])
        x=(X@ea[:,:3].T+ea[:,3])@ka.T;x/=x[:,2,None]
        y=(X@eb[:,:3].T+eb[:,3])@kb.T;y/=y[:,2,None]
        self.assertLess(float(a.sampson(x,y,ea,eb,ka,kb).max()),1e-9)
        self.assertGreater(float(np.median(a.sampson(x,y,ea,eb,ka,kb,True))),1.)


if __name__=="__main__":
    unittest.main()
