"""Unmodified G call-path functions extracted from the experiment snapshot.
Unused A/B/block refinement and the unrelated 60-iteration ECC helper are omitted.
Coordinates: frame0 -> frame1; mip4 pixel centres; +x right, +y down.
"""
import numpy as np
import cv2
cv2.setNumThreads(1)
cv2.setRNGSeed(7)
IDENTITY=np.array([[1.,0.,0.],[0.,1.,0.]])

def transform(g,points):return np.asarray(points)@np.asarray(g)[:2,:2].T+np.asarray(g)[:2,2]

def homogeneous(g):return np.vstack([g,[0.,0.,1.]]) if np.asarray(g).shape==(2,3) else np.asarray(g)

def gray(rgb):return np.asarray(rgb,dtype=np.float32)@np.array([.2126,.7152,.0722],np.float32)/255

def phase_candidates(a,b,top=4,window=True):
    a=np.asarray(a,np.float32);b=np.asarray(b,np.float32)
    if a.std()<1e-7 or b.std()<1e-7:return []
    h,w=a.shape
    if window:
        win=np.outer(np.hanning(h),np.hanning(w)).astype(np.float32)
        a=(a-a.mean())*win;b=(b-b.mean())*win
    else:a=a-a.mean();b=b-b.mean()
    f0=np.fft.fft2(a);f1=np.fft.fft2(b)
    cross=f1*np.conj(f0);cross/=np.maximum(np.abs(cross),1e-12)
    corr=np.fft.ifft2(cross).real
    work=corr.copy();peaks=[]
    def delta(left,center,right):
        den=left-2*center+right
        return float(np.clip(.5*(left-right)/den,-.5,.5)) if abs(den)>1e-12 else 0.
    for _ in range(top):
        y,x=np.unravel_index(np.argmax(work),work.shape)
        quality=float(corr[y,x])
        if not np.isfinite(work[y,x]):break
        dx=x+delta(corr[y,(x-1)%w],quality,corr[y,(x+1)%w])
        dy=y+delta(corr[(y-1)%h,x],quality,corr[(y+1)%h,x])
        if dx>w/2:dx-=w
        if dy>h/2:dy-=h
        peaks.append((float(dx),float(dy),quality))
        for oy in range(-3,4):
            for ox in range(-3,4):work[(y+oy)%h,(x+ox)%w]=-np.inf
    return peaks

def background_mask(h,w):
    y,x=np.mgrid[:h,:w];xn=(x+.5)/w;yn=(y+.5)/h
    mask=(xn>.02)&(xn<.98)&(yn>.10)&(yn<.95)
    # Fixed screen-space UI/character exclusion, identical across all seven pairs.
    # Defined by inspecting the supplied inputs, not reference flow or variant errors.
    boxes=[(0,0,.18,.31),(.74,0,1,.41),(0,.41,.16,.63),
           (.13,.60,.27,.88),(0,.80,.15,1),(.32,.50,.55,1),
           (.33,.79,.69,1),(.75,.58,1,1),(.88,.41,1,.66),
           (.475,.445,.525,.55)]
    for x0,y0,x1,y1 in boxes:mask&=~((xn>=x0)&(xn<=x1)&(yn>=y0)&(yn<=y1))
    return mask

def warp_target_to_source(a,b,g):
    h,w=a.shape;y,x=np.mgrid[:h,:w].astype(np.float32)
    xx=g[0,0]*x+g[0,1]*y+g[0,2];yy=g[1,0]*x+g[1,1]*y+g[1,2]
    valid=(xx>=1)&(xx<w-2)&(yy>=1)&(yy<h-2)
    warped=cv2.remap(b,xx.astype(np.float32),yy.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    return warped,valid

def score_transform(a,b,g,mask):
    warped,valid=warp_target_to_source(a,b,g)
    support=mask&valid;overlap=float(support.sum()/max(mask.sum(),1))
    if support.sum()<15:return {'score':2.,'mard':1.,'mae':1.,'overlap':overlap}
    err=np.abs(a-warped)
    mard=float(np.mean(1-np.exp(-err[support]/.06)))
    # Missing correspondences explicitly penalized instead of rewarding tiny overlap.
    score=mard+.25*(1-overlap)
    if overlap<.65:score+=1
    return {'score':float(score),'mard':mard,'mae':float(err[support].mean()),'overlap':overlap}

def logpolar_spectrum(image,nangle=180,nradius=96):
    h,w=image.shape;side=cv2.getOptimalDFTSize(max(h,w))
    win=np.outer(np.hanning(h),np.hanning(w)).astype(np.float32)
    values=(image-image.mean())*win
    padded=np.zeros((side,side),np.float32)
    y0=(side-h)//2;x0=(side-w)//2;padded[y0:y0+h,x0:x0+w]=values
    mag=np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(padded)))).astype(np.float32)
    logspan=np.log((side/2-2)/2)
    rho=2*np.exp(np.linspace(0,logspan,nradius));angle=np.arange(nangle)*np.pi/nangle
    xx=side//2+np.cos(angle[:,None])*rho[None,:];yy=side//2+np.sin(angle[:,None])*rho[None,:]
    polar=cv2.remap(mag,xx.astype(np.float32),yy.astype(np.float32),cv2.INTER_LINEAR)
    polar-=polar.mean(axis=0,keepdims=True)
    polar*=np.hanning(nradius)[None,:]
    return polar,logspan/(nradius-1)

def global_motion(a,b,mode='similarity',use_mask=True):
    a=np.asarray(a,np.float32);b=np.asarray(b,np.float32);h,w=a.shape
    mask=background_mask(h,w) if use_mask else np.ones((h,w),bool)
    yy,xx=np.mgrid[:h,:w];train=mask&(((xx//5+yy//5)%2)==0);validmask=mask&~train
    if np.std(a[mask])<.002 or np.std(b[mask])<.002:
        return {'G':IDENTITY.copy(),'valid':False,'kind':'flat_reject','candidates':[],'mask':mask}
    rectangles=[(0,0,w,h)]
    if use_mask:rectangles.append((int(.12*w),int(.12*h),int(.88*w),int(.78*h)))
    linear=[(0.,1.,'translation')]
    if mode=='similarity':
        for ri,(x0,y0,x1,y1) in enumerate(rectangles):
            p0,step=logpolar_spectrum(a[y0:y1,x0:x1]);p1,_=logpolar_spectrum(b[y0:y1,x0:x1])
            for dx,dy,quality in phase_candidates(p0,p1,4,False):
                angle=-dy;scale=float(np.exp(-dx*step))
                if abs(angle)<=65 and .68<scale<1.45:
                    if all(abs(angle-v[0])>.5 or abs(scale-v[1])>.012 for v in linear):linear.append((angle,scale,f'FM_roi{ri}'))
    candidates=[]
    for angle,scale,label in linear:
        g0=cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),angle,scale)
        rotated=cv2.warpAffine(a,g0,(w,h),flags=cv2.INTER_LINEAR)
        shifts=[(0.,0.,0.)]
        for x0,y0,x1,y1 in rectangles:
            shifts.extend(phase_candidates(rotated[y0:y1,x0:x1],b[y0:y1,x0:x1],4,True))
        for dx,dy,peak in shifts:
            g=g0.copy();g[:,2]+=[dx,dy]
            if any(np.max(np.abs(g-v['G']))<.1 for v in candidates):continue
            stats=score_transform(a,b,g,train)
            candidates.append({'G':g,'score':stats['score'],'stats':stats,'angle':float(angle),'scale':scale,'peak':float(peak),'origin':label})
    candidates.sort(key=lambda c:c['score'])
    best=candidates[0];full=score_transform(a,b,best['G'],mask);held=score_transform(a,b,best['G'],validmask)
    ok=full['overlap']>=.65 and full['mard']<.8
    return {'G':best['G'],'valid':bool(ok),'kind':best['origin'],'candidates':candidates,'mask':mask,'stats':full,'heldout':held}

def plausible(g):
    if not np.isfinite(g).all():return False
    sv=np.linalg.svd(g[:2,:2],compute_uv=False)
    return bool(.5<sv.min() and sv.max()<1.7 and np.linalg.det(g[:2,:2])>0)

def dense_field(g,h,w):
    y,x=np.mgrid[:h,:w];p=np.stack([x,y],-1)
    return transform(g,p)-p
