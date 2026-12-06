"""Shared masked linear ZNCC and candidate scoring, unchanged."""
import numpy as np
import cv2
import g_motion as m

def masked_ncc_candidates(a,b,ma,mb,top=6):
    h,w=a.shape
    if not ma.any() or not mb.any() or a[ma].std()<1e-5 or b[mb].std()<1e-5:return []
    shape=(cv2.getOptimalDFTSize(2*h-1),cv2.getOptimalDFTSize(2*w-1))
    ma=ma.astype(float);mb=mb.astype(float)
    fa=[np.fft.rfftn(z,s=shape,axes=(0,1)) for z in [ma,ma*a,ma*a*a]]
    fb=[np.fft.rfftn(z,s=shape,axes=(0,1)) for z in [mb,mb*b,mb*b*b]]
    def cc(i,j):return np.fft.irfftn(fb[j]*fa[i].conj(),s=shape,axes=(0,1)).real
    n=cc(0,0);sa=cc(1,0);sb=cc(0,1);saa=cc(2,0);sbb=cc(0,2);sab=cc(1,1)
    safe=np.maximum(n,1);va=np.maximum(saa-sa*sa/safe,0);vb=np.maximum(sbb-sb*sb/safe,0)
    ncc=(sab-sa*sb/safe)/np.maximum(np.sqrt(va*vb),1e-9)
    yy,xx=np.mgrid[:shape[0],:shape[1]]
    dx=np.where(xx>w-1,xx-shape[1],xx);dy=np.where(yy>h-1,yy-shape[0],yy)
    valid=(np.abs(dx)<w)&(np.abs(dy)<h)&(n>=max(80,.20*min(ma.sum(),mb.sum())))&(va/safe>.0004)&(vb/safe>.0004)
    work=np.where(valid,ncc,-np.inf)
    out=[]
    for _ in range(top):
        y,x=np.unravel_index(np.argmax(work),work.shape)
        if not np.isfinite(work[y,x]):break
        delta=[]
        for prev,nex in [(work[y,(x-1)%shape[1]],work[y,(x+1)%shape[1]]),(work[(y-1)%shape[0],x],work[(y+1)%shape[0],x])]:
            den=prev-2*work[y,x]+nex
            delta.append(float(np.clip(.5*(prev-nex)/den,-.5,.5)) if np.isfinite(den) and abs(den)>1e-9 else 0.)
        out.append({'shift':[float(dx[y,x]+delta[0]),float(dy[y,x]+delta[1])],'ncc':float(ncc[y,x]),'support':float(n[y,x]),'support_fraction':float(n[y,x]/min(ma.sum(),mb.sum()))})
        work[(np.abs(dx-dx[y,x])<=4)&(np.abs(dy-dy[y,x])<=4)]=-np.inf
    return out

def evaluate(a,b,g,mask):
    warped,valid=m.warp_target_to_source(a,b,g)
    h,w=a.shape;y,x=np.mgrid[:h,:w].astype(np.float32)
    tx=g[0,0]*x+g[0,1]*y+g[0,2];ty=g[1,0]*x+g[1,1]*y+g[1,2]
    targetmask=cv2.remap(mask.astype(np.uint8),tx.astype(np.float32),ty.astype(np.float32),cv2.INTER_NEAREST)>0
    support=mask&valid&targetmask;n=int(support.sum())
    if n<80:return {'score':-1.,'ncc':-1.,'overlap':float(n/max(1,mask.sum())),'mard':1.,'mae':1.,'span':[0,0]}
    av=a[support].astype(float);bv=warped[support].astype(float)
    ncc=float(np.corrcoef(av,bv)[0,1]) if min(av.std(),bv.std())>.0001 else -1.
    err=np.abs(av-bv);mard=float(np.mean(1-np.exp(-err/.06)))
    # Overlap is a rejection gate; avoid overwhelming the evidence of a large shift
    # with a strong preference for zero motion. Small penalty only breaks near ties.
    overlap=float(n/max(1,mask.sum()))
    score=ncc-.08*(1-overlap)-.15*mard
    sy,sx=np.where(support)
    return {'score':score,'ncc':ncc,'overlap':overlap,'mard':mard,'mae':float(err.mean()),'span':[int(np.ptp(sx)),int(np.ptp(sy))]}
