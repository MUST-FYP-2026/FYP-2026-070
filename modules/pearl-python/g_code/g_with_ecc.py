"""G with ECC. Packaged from the 2026-10-26 multi-scene experiment."""
import numpy as np
import cv2
import g_motion as m
from g_matching import masked_ncc_candidates,evaluate

def estimate(a,b,coarse):
    h,w=a.shape;mask=coarse['mask'];entries=[]
    # Keep the initial linear transformations, including the identity translation.
    linears=[m.IDENTITY.copy()]
    for candidate in coarse['candidates']:
        g=np.array(candidate['G']).copy();g[:,2]=0
        if any(np.max(np.abs(g[:2,:2]-v[:2,:2]))<.005 for v in linears):continue
        center=np.array([(w-1)/2,(h-1)/2]);g[:,2]=center-g[:2,:2]@center
        linears.append(g)
    for i,g0 in enumerate(linears):
        aa=cv2.warpAffine(a,g0,(w,h));ma=cv2.warpAffine(mask.astype(np.float32),g0,(w,h))>.99
        peaks=masked_ncc_candidates(aa,b,ma,mask)
        for peak in peaks:
            g=g0.copy();g[:,2]+=peak['shift']
            stats=evaluate(a,b,g,mask)
            entries.append({'G':g,'stats':stats,'origin':'masked_linear_ncc','linear_index':i,'peak':peak})
    # Preserve the frequency-only estimate as a selectable candidate, not a trusted fallback.
    entries.append({'G':coarse['G'].copy(),'stats':evaluate(a,b,coarse['G'],mask),'origin':'frequency_candidate'})
    entries.sort(key=lambda v:v['stats']['score'],reverse=True)
    best=entries[0];g=best['G'].copy();before=best['stats'];refines=[]
    # ECC is an optional affine refinement at the SAME mip4 resolution.
    # Try up to three hypotheses; decisions use image evidence, no reference points.
    for candidate in entries[:3]:
        init=np.array(candidate['G'],np.float32)
        try:
            cc,prop=cv2.findTransformECCWithMask(a,b,mask.astype(np.uint8)*255,mask.astype(np.uint8)*255,init,cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,50,1e-5),3)
            score=evaluate(a,b,prop,mask)
            ok=m.plausible(prop) and score['overlap']>=.20 and score['span'][0]>=.18*w and score['span'][1]>=.18*h
            refines.append({'G':prop,'stats':score,'accepted_geometry':bool(ok),'cc':float(cc)})
            if ok and score['score']>before['score']+.005:g=prop;before=score
        except cv2.error as err:refines.append({'error':str(err)})
    valid=before['overlap']>=.20 and before['ncc']>=.65 and before['mard']<=.60 and before['span'][0]>=.18*w and before['span'][1]>=.18*h
    return {'G':g,'valid':bool(valid),'kind':'masked_linear_ncc_ecc','mask':mask,'stats':before,'candidates':entries,'refinement':refines,'initial':best}

ECC_ENABLED=True

def estimate_forward(gray0,gray1):
    """Two equally sized mip4 grayscale arrays, float32 [0,1].

    Returns G (2x3 source-to-target matrix), valid (uncalibrated image gate),
    mask, initial candidate, full candidate list and ECC attempt diagnostics.
    No reference correspondences or learned weights are required.
    """
    from g_io import validate_gray
    a,b=validate_gray(gray0,gray1)
    if ECC_ENABLED and not hasattr(cv2,'findTransformECCWithMask'):
        raise RuntimeError('This exact ECC variant requires cv2.findTransformECCWithMask; see requirements.txt.')
    coarse=m.global_motion(a,b)
    result=estimate(a,b,coarse)
    result['ecc_enabled']=ECC_ENABLED
    return result

if __name__=='__main__':
    from g_io import run_cli
    run_cli(estimate_forward,'g_with_ecc')
