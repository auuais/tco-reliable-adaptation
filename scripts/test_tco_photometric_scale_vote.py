"""Synthetic-only checks for the two-scale census readout selector."""
import json
import unittest

import numpy as np

from tco_photometric_scale_vote import choose_scale


def plane():
    # Each physical view is shifted four pixels along a textured frontoparallel plane.
    h,w=128,160
    texture=np.random.default_rng(1409).uniform(0,1,(3,h,w+16)).astype(np.float32)
    images=np.stack([texture[:,:,4*i:4*i+w] for i in range(5)])
    raw=np.ones((5,h,w),dtype=np.float32)
    ext=np.broadcast_to(np.eye(4),(5,4,4)).copy()
    ext[:,0,3]=-np.arange(5)*0.1
    k=np.broadcast_to([[80.,0.,w/2],[0.,80.,h/2],[0.,0.,1.]],(5,3,3)).copy()
    return images,raw,ext[:,:3],k


class PhotometricScaleVoteTest(unittest.TestCase):
    def test_translation_plane_selects_geometrically_correct_scale(self):
        scene=plane()
        for final,start,label in ((1.,2.,'starting'),(2.,1.,'final')):
            with self.subTest(label=label):
                vote=choose_scale(*scene,final,start)
                self.assertEqual(vote['selected'],label)
                self.assertEqual(vote['selected_scale'],2.)
                self.assertEqual(vote['valid_pairs'],20)
                self.assertEqual(vote['valid_source_views'],list(range(5)))
                self.assertEqual(len({(p['source'],p['target']) for p in vote['pairs']}),20)
                for p in vote['pairs']:
                    self.assertEqual(p[label+'_loss'],0.)
                    self.assertGreater(p['common_centers'],32)
                    self.assertGreaterEqual(p['eligible_signs'],2*p['common_centers'])
                json.dumps(vote,allow_nan=False)

    def test_identity_and_equal_scale_ties_select_final(self):
        images,raw,ext,k=plane()
        for camera,first,second in ((np.repeat(ext[:1],5,axis=0),1.,2.),(ext,2.,2.)):
            vote=choose_scale(images,raw,camera,k,first,second)
            self.assertEqual(vote['selected'],'final')
            self.assertEqual(vote['valid_pairs'],20)
            self.assertEqual(vote['median_final_minus_starting'],0.)
            self.assertEqual(vote['pairs_favoring_starting'],0)

    def test_rotated_slanted_depth_and_unequal_intrinsics(self):
        # Direct analytic ray/plane intersection, without using the selector's projector.
        h,w=128,160
        y,x=np.mgrid[:h,:w]
        images=[]; depths=[]; extrinsics=[]; intrinsics=[]
        for i in range(5):
            angle=(i-2)*0.023
            c,s=np.cos(angle),np.sin(angle)
            cam_to_world=np.array([[c,0,s],[0,1,0],[-s,0,c]])
            center=np.array([i*.14,.035*(i-2),0.])
            fx,fy=87+3*i,90-i
            cx,cy=w/2+i-2,h/2-i+2
            k=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
            rays=np.stack(((x-cx)/fx,(y-cy)/fy,np.ones_like(x)),axis=-1)@cam_to_world.T
            z=(2.2+.17*center[0])/(rays[:,:,2]-.17*rays[:,:,0])
            world=center+z[:,:,None]*rays
            intensity=.44+.17*np.sin(13*world[:,:,0]+7*world[:,:,1])+.16*np.cos(8*world[:,:,0]-11*world[:,:,1])
            # Monotonic view-specific exposure offsets preserve census signs.
            images.append(np.repeat((intensity+.025*i)[None,:,:],3,axis=0))
            depths.append(z/2)
            extrinsics.append(np.column_stack((cam_to_world.T,-cam_to_world.T@center)))
            intrinsics.append(k)
        vote=choose_scale(np.array(images),np.array(depths),np.array(extrinsics),np.array(intrinsics),1.,2.)
        self.assertEqual(vote['selected'],'starting')
        self.assertEqual(vote['valid_pairs'],20)
        self.assertGreater(vote['median_final_minus_starting'],.1)
        self.assertLess(max(p['starting_loss'] for p in vote['pairs']),.03)

    def test_minimum_32_centers_is_inclusive(self):
        _,_,ext,k=plane()
        ext=np.repeat(ext[:1],5,axis=0)
        y,x=np.mgrid[:128,:64]
        field=.5+.21*np.sin(np.pi*x/4+.4)+.21*np.sin(np.pi*y/4+.4)
        rgb=np.broadcast_to(field,(5,3,128,64))
        raw=np.ones((5,128,64))
        valid=choose_scale(rgb,raw,ext,k,1.,1.)
        self.assertTrue(all(p['common_centers']==32 and p['valid'] for p in valid['pairs']))
        raw[0,8,8]=0
        limited=choose_scale(rgb,raw,ext,k,1.,1.)
        self.assertTrue(all(p['common_centers']==31 and not p['valid'] for p in limited['pairs'] if p['source']==0))

    def test_flat_invalid_and_small_support(self):
        images,raw,ext,k=plane()
        for rgb,z in ((np.full_like(images,.4),raw),(images,np.full_like(raw,np.nan)),
                      (images,np.full_like(raw,-1)),(images[:,:,:64,:64],raw[:,:64,:64])):
            vote=choose_scale(rgb,z,ext,k,1.,2.)
            self.assertEqual(vote['selected'],'final')
            self.assertEqual(vote['valid_pairs'],0)
            self.assertIsNone(vote['median_final_minus_starting'])
            self.assertTrue(all(p['final_loss'] is None and p['starting_loss'] is None for p in vote['pairs']))
            json.dumps(vote,allow_nan=False)
        # Two source views can produce many consistent directed pairs but cannot carry the vote.
        raw[2:]=0
        missing=choose_scale(images,raw,ext,k,1.,2.)
        self.assertEqual(missing['valid_source_views'],[0,1])
        self.assertEqual(missing['valid_pairs'],8)
        self.assertEqual(missing['pairs_favoring_starting'],8)
        self.assertEqual(missing['selected'],'final')

    def test_per_neighbor_depth_and_common_visibility(self):
        images,raw,ext,k=plane()
        # A missing left-neighbor depth invalidates the whole five-point stencil,
        # including when its source center is still valid and high contrast.
        raw[0,8::16,6::16]=np.nan
        vote=choose_scale(images,raw,ext,k,1.,2.)
        self.assertTrue(all(not p['valid'] for p in vote['pairs'] if p['source']==0))
        finite=choose_scale(images,np.ones_like(raw),ext,k,1.,2.)
        p=next(p for p in finite['pairs'] if p['source']==0 and p['target']==4)
        self.assertLess(p['common_centers'],p['eligible_source_centers'])
        self.assertGreater(p['final_mismatches'],0)
        self.assertEqual(p['starting_mismatches'],0)

    def test_world_origin_and_scale_units(self):
        images,raw,ext,k=plane()
        first=choose_scale(images,raw,ext,k,1.,2.)
        # Change raw depth units independently, change supplied camera translations
        # to a new metric unit and origin, and retain identical projection rays.
        other=ext.copy()
        other[:,:,3]=(other[:,:,3]+[.2,-.1,.25])*8
        scaled=choose_scale(images,raw/4,other,k,32.,64.)
        self.assertEqual(first['selected'],scaled['selected'])
        self.assertEqual(first['pairs'],scaled['pairs'])

    def test_bad_calibration_or_scales_are_explicit(self):
        images,raw,ext,k=plane()
        for value in (0,-1,np.inf,np.nan):
            with self.assertRaises(ValueError):
                choose_scale(images,raw,ext,k,1.,value)
        k[0]=0.
        with self.assertRaises(ValueError):
            choose_scale(images,raw,ext,k,1.,2.)


if __name__=='__main__':
    unittest.main()
