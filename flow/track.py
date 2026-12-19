"""Run from the repository root. Pass the original MP4 or a folder of numbered PNGs."""
import argparse,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from lk import gray,corners,verified,forecast,box

START,END=154,222
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
COL=['#45fff2','#ffad58']
def source(path):
    if path.is_dir():
        for f in sorted(path.glob('*.png')):
            yield Image.open(f).convert('RGB')
    else:
        import cv2
        cap=cv2.VideoCapture(str(path))
        if not cap.isOpened():raise ValueError('Cannot open the clip')
        while True:
            ok,bgr=cap.read()
            if not ok:break
            yield Image.fromarray(bgr[:,:,::-1])
        cap.release()

def anchor(rgb,c,side):
    # The subjects are darker and less green than the cliff. Local search only.
    x0,x1=[(88,420),(426,753)][side]
    r,g,b=np.asarray(rgb,dtype=np.float32)[257:310,x0:x1].transpose(2,0,1)
    mask=(r-g>-19)&(g<90)&(b>g-10) if side==0 else (r-g>5)&(g<164)
    y,x=np.where(mask)
    if len(x)<4:return c.copy()
    return np.array([np.median(x)+x0,np.median(y)+257])
def update(old,new,c,target):
    x,y=np.rint(c).astype(int)
    p=corners(old[y-12:y+13,x-16:x+17],14,3)+[x-16,y-12]
    p,q,_=verified(old,new,p,target-c)
    if not len(p):return target,p,q
    med=np.median(q-p,0)
    keep=np.linalg.norm(q-p-med,axis=1)<4
    if not keep.any():return target,p[:0],q[:0]
    est=c+np.median((q-p)[keep],0)
    # Mix shape evidence into the motion prediction to limit drift.
    return target+.65*np.clip(est-target,-5.,5.),p[keep],q[keep]

def font(n):
    for name in ['DejaVuSans.ttf','arial.ttf','/System/Library/Fonts/Helvetica.ttc']:
        try:return ImageFont.truetype(name,n)
        except OSError:pass
    return ImageFont.load_default(size=n)

def arrow(d,a,b,col):
    v=b-a
    length=np.linalg.norm(v)
    if length<.45:return
    u=v/length
    normal=np.array([-u[1],u[0]])
    end=a+u*min(32,length*2.5)
    d.line([tuple(a),tuple(end)],fill=col,width=2)
    d.polygon([tuple(end),tuple(end-5*u+3*normal),tuple(end-5*u-3*normal)],fill=col)

def dot(d,p,color,r=4):
    x,y=p
    d.ellipse((x-r,y-r,x+r,y+r),fill=color,outline='#162337')

def label(d,p,txt,color='white',sz=15):
    d.text(tuple(p),txt,font=font(sz),fill=color,stroke_width=2,stroke_fill='#102237')

def annotated(image,i,tracks,arrows,fc=None):
    out=image.copy()
    d=ImageDraw.Draw(out)
    d.rectangle((0,0,848,36),fill='#102237')
    label(d,(14,8),f'SPARSE FLOW     /     frame {i:03}     /     arrows 2.5x, capped at 32 px',sz=14)
    for k,(p,q) in enumerate(arrows):
        for a,b in zip(p,q):
            dot(d,a,COL[k],2)
            arrow(d,a,b,COL[k])
    if len(tracks):
        for j,color in enumerate(COL):
            path=[tuple(pt[j]) for pt in tracks]
            d.line(path,fill=color,width=2)
            x,y=path[-1]
            d.ellipse((x-19,y-19,x+19,y+19),outline=color,width=2)
            label(d,(x-6,y-43),'AB'[j],color)
    if fc:
        x,y=fc['point']
        for j in range(2):
            a=tracks[-1][j]
            b=np.array([x,y])
            for u in np.arange(0,1,.14):d.line([tuple(a+u*(b-a)),tuple(a+(u+.07)*(b-a))],fill=COL[j],width=2)
        d.line((x-9,y,x+9,y),fill='#ffee56',width=3)
        d.line((x,y-9,x,y+9),fill='#ffee56',width=3)
        label(d,(x-95,y-68),f"Forecast  ({x:.1f}, {y:.1f})",'#ffee56',16)
        d.line((x,y-44,x,y-13),fill='#ffee56',width=1)
    return out

def mapping(a,b):
    # Correlate local features in two similar frames with the same LK solver.
    im=Image.new('RGB',(848,480),'#102237')
    d=ImageDraw.Draw(im)
    for offset,f,idx in [(0,a,200),(245,b,202)]:
        im.paste(f.crop((0,120,848,315)),(0,offset+35))
        label(d,(18,offset+8),f'FRAME {idx}    /    shared features, y = 120 to 314')
    pts=[]
    ga,gb=gray(a),gray(b)
    for x in range(90,730,55):
        p=corners(ga[140:286,x:x+55],6,6)+[x,140]
        p,q,e=verified(ga,gb,p)
        if len(e):
            k=e.argmin()
            pts.append([*p[k],*q[k],e[k]])
    for j,(x,y,u,v,e) in enumerate(pts):
        a1=(x,y-85)
        b1=(u,v+160)
        d.line([a1,b1],fill=COL[j%2],width=2)
        for pt in [a1,b1]:dot(d,pt,COL[j%2],5)
    d.rectangle((0,231,848,279),fill='#102237')
    label(d,(18,245),'FRAME 202    /    shared features, y = 120 to 314')
    im.save(OUT/'matches.png')
    np.savetxt(OUT/'matches.csv',pts,delimiter=',',header='x200,y200,x202,y202,mean_abs_error',comments='',fmt='%.4f')

def plot(t,tracks,fc,ids,name):
    im=Image.new('RGB',(1280,570),'#f6f8f9')
    d=ImageDraw.Draw(im)
    ink='#142c43'
    def txt(p,s,n=18,col=ink):d.text(p,s,font=font(n),fill=col)
    txt((68,24),'Image-plane paths   /   '+('A and B' if len(ids)>1 else 'Subject '+'AB'[ids[0]]),30)
    txt((70,76),'Frames 154–222    •    x right, y down (px)    •    vertical axis expanded    •    dashed lines extrapolate',19)
    def coord(p):return (90+(p[0]-75)*1.57,132+(p[1]-210)*2.8)
    for x in range(100,751,100):
        xx,_=coord([x,0])
        d.line((xx,130,xx,470),fill='#ccd8df')
        txt((xx-15,477),str(x))
    for y in range(220,331,20):
        _,yy=coord([0,y])
        d.line((90,yy,1189,yy),fill='#ccd8df')
        txt((39,yy-11),str(y))
    for j in ids:
        color=['#007674','#bc4b18'][j]
        path=[coord(z) for z in tracks[:,j]]
        d.line(path,fill=color,width=4)
        for a in path[::5]:dot(d,a,color,4)
        txt((path[0][0]-12,path[0][1]+18),'AB'[j],22,color)
        a,b=np.array(fc['origin'][j]),np.array(fc['velocity'][j])
        for u in np.arange(0,1,.1):
            d.line([coord(a+k*(fc['time']-t[-1])*b) for k in [u,u+.06]],fill=color,width=3)
    x,y=coord(fc['point'])
    dot(d,(x,y),'#ffca4d',9)
    txt((x-126,y-47),'Closest approach',21)
    txt((70,522),'Forecast    (%.1f, %.1f) px     /     %.3f s     /     center gap %.1f px'%(*fc['point'],fc['time'],fc['gap']),21)
    im.save(OUT/name)

def main(path):
    OUT.mkdir(exist_ok=True)
    times=np.loadtxt(ROOT/'pts.txt')
    history=[]
    counts=[]
    movie=[]
    vectors=[]
    for i,image in enumerate(source(path)):
        if image.size!=(848,392):raise ValueError('Expected the original 848 x 392 video')
        current=gray(image)
        arrows=[]
        if i==START:
            centers=np.array([anchor(image,np.array(p),k) for k,p in enumerate([[119.,284.],[730.,284.]])])
            arrows=[(np.empty((0,2)),np.empty((0,2)))]*2
        elif START<i<=END:
            for k,c in enumerate(centers):
                target=anchor(image,c,k)
                centers[k],p,q=update(prev,current,c,target)
                arrows.append((p,q))
                vectors.extend([[i,k,*a,*b] for a,b in zip(p,q)])
        elif i>0 and abs(prev-current).mean()<31:
            # Sample across the frame and reset on edits. No cross-shot identities.
            for x in (80,424):
                p=corners(prev[40:350:2,x:x+340:2],28,6)*2+[x,40]
                p,q,_=verified(prev,current,p)
                arrows.append((p,q))
        if START<=i<=END:
            history.append(centers.copy())
            counts.append([len(p) for p,q in arrows])
        if i==200:first=image.copy()
        if i==202:mapping(first,image)
        fc=None
        if i==END:
            tr=np.array(history)
            t=times[START:END+1]
            fits={n:forecast(t[-n:],tr[-n:]) for n in (5,7,9,12,16)}
            fc=fits[7]
            print(json.dumps(fits,indent=1))
            (OUT/'forecast.json').write_text(json.dumps(fits,indent=2))
            for ids,name in [([0,1],'paths.png'),([0],'A.png'),([1],'B.png')]:
                plot(t,tr,fc,ids,name)
            np.savetxt(OUT/'tracks.csv',np.c_[np.arange(START,END+1),t,tr.reshape(-1,4),counts],delimiter=',',
                       fmt=['%d','%.7f','%.3f','%.3f','%.3f','%.3f','%d','%d'],header='frame,seconds,Ax,Ay,Bx,By,nA,nB',comments='')
            np.savetxt(OUT/'vectors.csv',vectors,delimiter=',',fmt='%.4f',header='end_frame,id_0A_1B,x0,y0,x1,y1',comments='')
        out=annotated(image,i,history if START<=i<=END else [],arrows,fc)
        if i==END:out.save(OUT/'forecast.png')
        if i==219:out.save(OUT/'vectors.png')
        movie.append(out.quantize(128))
        prev=current
    if len(movie)!=len(times):raise ValueError('Video length differs from the assigned clip')
    duration=np.maximum(10,np.diff(np.round(np.r_[times,times[-1]+.04]*100))*10).astype(int)
    movie[0].save(OUT/'flow.gif',save_all=True,append_images=movie[1:],duration=duration.tolist(),loop=0,optimize=False)
    movie[START].save(OUT/'approach.gif',save_all=True,append_images=movie[START+1:END+1],duration=[90]*(END-START)+[1700],loop=0,optimize=False)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('clip',type=Path)
    main(parser.parse_args().clip)
