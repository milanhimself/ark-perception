"""Sparse Lucas–Kanade in NumPy. Coordinates are (x,y), indexing is [y,x]."""
import numpy as np

def gray(rgb):
    return np.asarray(rgb, np.float32) @ np.array([.299,.587,.114],np.float32)

def gradients(a):
    x=np.zeros_like(a)
    y=np.zeros_like(a)
    x[:,1:-1]=(a[:,2:]-a[:,:-2])*.5
    y[1:-1]=(a[2:]-a[:-2])*.5
    return x,y

def box(a,r):
    # Integral image: a window sum in four lookups.
    s=np.pad(a.astype(float),r)
    s=np.pad(s.cumsum(0).cumsum(1),((1,0),(1,0)))
    k=2*r+1
    return s[k:,k:]-s[k:,:-k]-s[:-k,k:]+s[:-k,:-k]

def corners(im,n=20,gap=5):
    x,y=gradients(im)
    a,b,c=[box(t,2) for t in (x*x,x*y,y*y)]
    score=(a+c-np.hypot(a-c,2*b))*.5
    score[:3]=score[-3:]=0
    score[:,:3]=score[:,-3:]=0
    picks=[]
    for _ in range(n):
        j,i=np.unravel_index(score.argmax(),score.shape)
        if score[j,i]<10: break
        picks.append((i,j))
        score[max(0,j-gap):j+gap+1,max(0,i-gap):i+gap+1]=0
    return np.array(picks,float).reshape(-1,2)

def sample(a,x,y):
    # Subpixel bilinear resampling. Edge tracks are rejected separately.
    x=np.clip(x,0,a.shape[1]-1.001)
    y=np.clip(y,0,a.shape[0]-1.001)
    i=x.astype(int)
    j=y.astype(int)
    u=x-i
    v=y-j
    return (1-v)*((1-u)*a[j,i]+u*a[j,i+1])+v*((1-u)*a[j+1,i]+u*a[j+1,i+1])

def lk(old,new,points,initial=(0,0),radius=5):
    """Inverse compositional translation. Solve the two normal equations per patch."""
    p=np.asarray(points,float).reshape(-1,2)
    d=np.broadcast_to(initial,p.shape).astype(float).copy()
    dy,dx=np.mgrid[-radius:radius+1,-radius:radius+1]
    x=p[:,0,None]+dx.ravel()
    y=p[:,1,None]+dy.ravel()
    gx,gy=gradients(old)
    ix,iy,ref=[sample(a,x,y) for a in (gx,gy,old)]
    def dot(a,b):return np.sum(a*b,axis=1)
    a,b,c=dot(ix,ix),dot(ix,iy),dot(iy,iy)
    det=a*c-b*b
    good=(a+c-np.hypot(a-c,2*b))*.5>60
    det=np.where(good,det,1.)
    for _ in range(8):
        it=sample(new,x+d[:,0,None],y+d[:,1,None])-ref
        u,v=-dot(ix,it),-dot(iy,it)
        delta=np.column_stack(((c*u-b*v)/det,(a*v-b*u)/det))
        delta[~good]=0
        d+=np.clip(delta,-1.5,1.5)
        if np.max(abs(delta),initial=0)<.02:break
    err=abs(sample(new,x+d[:,0,None],y+d[:,1,None])-ref).mean(1)
    for q in [p,p+d]:
        good &= (q>radius+1).all(1)&(q<np.array(old.shape[::-1])-radius-2).all(1)
    return p+d,good&(err<28),err

def verified(a,b,p,seed=(0,0)):
    q,ok,err=lk(a,b,p,seed)
    back,rev,_=lk(b,a,q,p-q)
    ok &= rev & (np.linalg.norm(back-p,axis=1)<2.0)
    return p[ok],q[ok],err[ok]

def forecast(t,xy):
    """Two linear regressions and the future minimizer of squared separation."""
    design=np.c_[t-t[-1],np.ones(len(t))]
    velocity,origin=np.linalg.lstsq(design,xy.reshape(len(t),4),rcond=None)[0].reshape(2,2,2)
    r=origin[0]-origin[1]
    v=velocity[0]-velocity[1]
    if v@v<1e-8 or r@v>=0: raise ValueError('No unique future approach')
    dt=-(r@v)/(v@v)
    q=origin+velocity*dt
    return dict(point=q.mean(0).tolist(),time=float(t[-1]+dt),
                gap=float(np.linalg.norm(q[0]-q[1])),velocity=velocity.tolist(),origin=origin.tolist())
