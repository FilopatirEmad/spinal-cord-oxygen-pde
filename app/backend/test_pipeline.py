import sys, struct, gzip, time; sys.path.insert(0,'.')
import numpy as np
from scipy import ndimage as ndi
import nii, volume, analysis, solver

def write_nii(vol, A):
    h = bytearray(352); struct.pack_into('<i',h,0,348)
    struct.pack_into('<8h',h,40,3,*vol.shape,1,1,1,1)
    struct.pack_into('<h',h,70,16); struct.pack_into('<h',h,72,32)
    struct.pack_into('<8f',h,76,1,0.6,0.6,0.6,0,0,0,0)
    struct.pack_into('<f',h,108,352); struct.pack_into('<ff',h,112,1,0)
    struct.pack_into('<h',h,254,1)
    for r in range(3): struct.pack_into('<4f',h,280+16*r,*A[r])
    h[344:348]=b'n+1\0'
    return gzip.compress(bytes(h)+vol.astype('<f4').tobytes(order='F'))

# synthetic head-neck volume: tilted elliptical cord in CSF, 0.6 mm voxels, RAS affine
shape=(64,160,200); A=np.eye(4); A[:3,:3]=np.diag([0.6,0.6,0.6]); A[:3,3]=[-19,-48,-60]
I,J,K=np.meshgrid(*[np.arange(n) for n in shape],indexing='ij'); W=volume.world(A,np.stack([I,J,K],-1).reshape(-1,3).astype(float)).reshape(*shape,3)
cy=lambda z: 5+0.15*z; t=np.array([0,0.15,1.0]); t/=np.linalg.norm(t)
d=W-np.array([0,0,0.0]); along=(d*t).sum(-1); perp=d-along[...,None]*t
off=np.array([0,5,0.0])
perp=perp-off
e1=np.array([1,0,0.]); e2=np.cross(t,e1)
a=(perp*e1).sum(-1); b=(perp*e2).sum(-1)
cord=((a/4.5)**2+(b/3.2)**2)<=1
vol=np.where(cord,300.,900.)+np.random.default_rng(0).normal(0,15,shape); vol[:, :, :]=ndi.gaussian_filter(vol,0.6)
mask=cord.astype(np.float32)
t2b=write_nii(vol,A); mkb=write_nii(mask,A)
v,A2=nii.read(t2b); assert v.shape==shape and np.allclose(A2,A), "reader"
mk,_=nii.read(mkb); print("reader ok; mask vox",int(mk.sum()))
C=volume.centerline_from_mask(mk,A2); print("centerline pts",len(C),"len mm",len(C))
true_area=np.pi*4.5*3.2; print("true area",round(true_area,2))
for pos in (20,len(C)//2):
    s=volume.extract(C,pos,v,A2,mk,0.1); print("mask path  pos",pos,"area",round(s['area'],2),"tilt",round(s['tilt'],1),s['mask'].shape)
s2=volume.extract(C,len(C)//2,v,A2,None,0.1,0.18); print("grow path area",round(s2['area'],2),s2['method'])
# solve + range
t0=time.time(); r=analysis.run(s,np.ones(s['mask'].shape),[dict(x=-1.0,y=0.5,r=2.1,depth=0.7)],1.0,10.0,{})
print("solve %.2fs"%(time.time()-t0),"pmin %.2f pmean %.3f H10 %.2f rho %.3f Fq %.2f"%(r['pmin'],r['pmean'],r['H']['H10'],r['rho'],r['Fq_rho']),r['solver']['iters'],r['range'])
u=analysis.run(s,np.ones(s['mask'].shape),[],1.0,10.0,{}); print("uniform pmean",round(u['pmean'],3),"H10",u['H']['H10'])
# perfusion map path: synthetic map with deficit
perf=np.ones(shape,np.float32)*50; 
bump=((W[...,0]+2)**2+(W[...,1]-5)**2<1.5**2)&(abs(W[...,2]-(-60+0.6*100))<8); perf[bump]=10
q=volume.perfusion_q(s2,perf,A2); print("perf q min %.2f mean %.2f"%(q[s2['mask']].min(),q[s2['mask']].mean()))
pts=[[ 5+0.15*z, z] for z in (-40,40)]; Cp=volume.centerline_from_points([[0,p[0],p[1]] for p in pts]); print("click-centerline",len(Cp))

# ---- assertions (python test_pipeline.py exits non-zero on failure)
assert abs(u['pmean']-26.005)<0.01 and u['H']['H10']==0, "uniform baseline must give 26.005 mmHg"
assert abs(s['area']-true_area)/true_area<0.05 and abs(s['tilt']-np.degrees(np.arctan(0.15)))<1.5, "section area/tilt"
assert r['solver']['converged'] and r['solver']['balance']<1e-9, "solver/oxygen balance"
assert abs(r['H']['H10']-r['Fq_rho'])<1.0, "CDF collapse should hold within 1 point"
n=analysis.run(s,np.ones(s['mask'].shape),[dict(x=-1.0,y=0.5,r=2.1,depth=0.7)],1.0,10.0,{},0.1)
assert n['range']['high']['H']-n['range']['low']['H'] < r['range']['high']['H']-r['range']['low']['H'], "narrow box -> narrower range"
print("ALL CHECKS PASSED; +-10% range:",round(n['range']['low']['H'],2),"-",round(n['range']['high']['H'],2))
