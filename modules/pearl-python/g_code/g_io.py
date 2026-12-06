"""Portable input/output helpers; no reference data is used during inference."""
from pathlib import Path
import argparse,json,time,sys
import numpy as np
import cv2
from PIL import Image
import g_motion as m

def validate_gray(gray0,gray1):
    a,b=(np.asarray(v,dtype=np.float32) for v in (gray0,gray1))
    if a.ndim!=2 or b.shape!=a.shape or min(a.shape)<16:
        raise ValueError('Expected two same-size 2D mip4 grayscale arrays, dimensions >=16.')
    if any(not np.isfinite(v).all() or v.min()<-1e-6 or v.max()>1+1e-6 for v in (a,b)):
        raise ValueError('Grayscale must be finite float32 in [0,1], not 0..255.')
    return np.ascontiguousarray(a),np.ascontiguousarray(b)

def read_image(path):
    path=Path(path)
    if path.suffix.lower()=='.npy':values=np.load(path,allow_pickle=False)
    else:
        with Image.open(path) as im:values=np.array(im.convert('RGB'),dtype=np.float32)
    values=np.asarray(values,dtype=np.float32)
    if values.ndim not in (2,3) or (values.ndim==3 and values.shape[2]!=3):
        raise ValueError('Input must be RGB HxWx3 (0..255) or grayscale HxW (0..1).')
    if not np.isfinite(values).all():raise ValueError('Input contains non-finite values.')
    if values.ndim==3 and (values.min()<0 or values.max()>255):raise ValueError('RGB must be in 0..255.')
    return values

def make_mip4(rgb):
    if rgb.ndim!=3:raise ValueError('Original-image mode expects RGB; use mip4 mode for gray NPY.')
    h,w=rgb.shape[:2];ow,oh=w//16,h//16
    if min(ow,oh)<16:raise ValueError('Original image too small for this mip4 prototype.')
    if h%16==0 and w%16==0:
        return rgb.reshape(oh,16,ow,16,3).mean(axis=(1,3),dtype=np.float32),'16x16 RGB area mean'
    return cv2.resize(rgb,(ow,oh),interpolation=cv2.INTER_AREA),'full-frame INTER_AREA to floor(W/16),floor(H/16); no crop'

def load_pair(p0,p1,level):
    images=[read_image(p) for p in (p0,p1)]
    if images[0].shape!=images[1].shape:raise ValueError('Both input images must have identical shape/type.')
    original_wh=[images[0].shape[1],images[0].shape[0]];preprocess='supplied mip4; no resizing'
    if level=='original':
        outputs=[make_mip4(im) for im in images];images=[v[0] for v in outputs];preprocess=outputs[0][1]
    gray=[m.gray(v) if v.ndim==3 else v for v in images];a,b=validate_gray(*gray)
    return a,b,{'input_level':level,'input_wh':original_wh,'mip4_wh':[a.shape[1],a.shape[0]],
                'preprocess':preprocess,'gray_formula':'(0.2126 R + 0.7152 G + 0.0722 B) / 255',
                'gray_input':'2D NPY bypasses RGB conversion and must already be in 0..1'}

def serialize(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v).__name__)

def run_cli(estimator,variant):
    parser=argparse.ArgumentParser(description='G global motion at mip4. Frame0 -> frame1; +x right, +y down.')
    parser.add_argument('frame0');parser.add_argument('frame1')
    parser.add_argument('--input-level',choices=['mip4','original'],default='mip4',help='mip4 does no resize; original builds mip4 before estimating')
    parser.add_argument('--out',required=True,help='New output directory; existing results are never overwritten')
    args=parser.parse_args();out=Path(args.out)
    if out.exists():parser.error('Output already exists; choose a new --out directory to preserve versions.')
    a,b,meta=load_pair(args.frame0,args.frame1,args.input_level)
    start=time.perf_counter();result=estimator(a,b);elapsed=(time.perf_counter()-start)*1000
    h,w=a.shape;G=np.asarray(result['G']);flow=m.dense_field(G,h,w).astype(np.float32)
    out.mkdir(parents=True)
    np.save(out/'G_mip4.npy',G)
    np.save(out/'flow_mip4.npy',flow)
    np.savez_compressed(out/'result.npz',G=G,H=m.homogeneous(G),flow=flow,mask=result['mask'],valid=np.bool_(result['valid']))
    Image.fromarray(np.uint8(result['mask'])*255).save(out/'coarse_mask.png')
    meta.update({'variant':variant,'direction':'frame0 -> frame1','coordinates':'pixel centres, +x right, +y down',
        'flow_unit':'mip4 pixels','G_shape':[2,3],'flow_shape':list(flow.shape),
        'valid':bool(result['valid']),'single_call_ms':elapsed,
        'timing_scope':'unwarmed single API call from preloaded grayscale; excludes RGB conversion, mip creation and disk I/O; not the published benchmark',
        'runtime':{'python':sys.version,'numpy':np.__version__,'opencv':cv2.__version__},
        'caveat':'Global background prior, not object-specific optical flow or calibrated confidence.'})
    for name,value in [('result.json',meta),('diagnostics.json',result)]:
        (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=serialize,allow_nan=False),encoding='utf-8')
    print(json.dumps({'output':str(out.resolve()),'variant':variant,'G':G.tolist(),'valid':bool(result['valid']),
                      'ecc_attempts':len(result['refinement'])},ensure_ascii=False,indent=2))
