import gzip, struct, numpy as np
def load(f):
    raw=gzip.open(f).read()
    dim=struct.unpack('<8h',raw[40:56]); dt=struct.unpack('<h',raw[70:72])[0]
    off=int(struct.unpack('<f',raw[108:112])[0])
    dtype={2:np.uint8,4:np.int16,16:np.float32,64:np.float64,512:np.uint16,8:np.int32}[dt]
    n=dim[1]*dim[2]*dim[3]
    a=np.frombuffer(raw,dtype=dtype,count=n,offset=off).reshape((dim[3],dim[2],dim[1])).transpose(2,1,0)
    return a
import os
U=os.environ.get('CORD_DATA_DIR','/mnt/user-data/uploads/')  # folder holding the two .nii.gz files; override with CORD_DATA_DIR
if not U.endswith('/'): U+='/'
img=load(U+'sub-002_ses-headNormal_T2w_nii.gz'); seg=load(U+'sub-002_ses-headNormal_T2w_seg-manual_nii.gz')
