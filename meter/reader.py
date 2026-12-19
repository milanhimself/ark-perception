"""Single-row, fixed-position meter. Only NumPy and Pillow are used by the fast path."""
from time import perf_counter
from pathlib import Path
import numpy as np
from PIL import Image
from train import NAMES

# Order is top, upper right, lower right, bottom, lower left, upper left, center.
PATTERNS=['1111110','0110000','1101101','1111001','0110011',
          '1011011','1011111','1110000','1111111','1111011']
DIGITS={s:str(i) for i,s in enumerate(PATTERNS)}
DIGITS['0000001']='-'
POS=np.array([[.50,.09],[.85,.27],[.85,.73],[.50,.91],[.15,.73],[.15,.27],[.50,.50]])

def unpack(tensor,detail):
    scale,zero=detail['quantization']
    return (tensor.astype(np.float32)-zero)*scale if scale else tensor.astype(np.float32)

def decode(output,side,scale,pad,shape,threshold=.30):
    """YOLOv8 raw TFLite output, 4 box coordinates + 15 independent class scores."""
    a=output[0]
    if a.shape[0]==4+len(NAMES):a=a.T
    if a.shape[1]!=4+len(NAMES):raise ValueError(f'Unexpected YOLO shape {a.shape}')
    score=a[:,4:].max(axis=1)
    chosen=[]
    for i in np.argsort(-score):
        if score[i]<threshold:break
        x,y,w,h=a[i,:4]
        if max(x,y,w,h)<=2:x,y,w,h=a[i,:4]*side
        x,y=(x-pad[0])/scale,(y-pad[1])/scale
        w,h=w/scale,h/scale
        rect=np.clip([x-w/2,y-h/2,x+w/2,y+h/2],0,[shape[1],shape[0]]*2).round().astype(int)
        left,top,right,bottom=rect
        if right-left<2 or bottom-top<2:continue
        duplicate=False
        for _,(l,t,r,b) in chosen:
            overlap=max(0,min(r,right)-max(l,left))*max(0,min(b,bottom)-max(t,top))
            union=(right-left)*(bottom-top)+(r-l)*(b-t)-overlap
            if overlap>.45*union:duplicate=True
        if not duplicate:chosen.append((NAMES[a[i,4:].argmax()],tuple(map(int,rect))))
    return sorted(chosen,key=lambda p:p[1][0])

class Detector:
    def __init__(self,path):
        try:from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            try:from tflite_runtime.interpreter import Interpreter
            except ImportError:from tensorflow.lite import Interpreter
        self.net=Interpreter(model_path=str(path),num_threads=2)
        self.net.allocate_tensors()
        self.inp=self.net.get_input_details()[0]
        self.out=self.net.get_output_details()[0]

    def __call__(self,rgb):
        detail=self.inp
        _,side,width,ch=detail['shape']
        if side!=width or ch!=3:raise ValueError('Expected NHWC export. Use the pinned converter.')
        h,w=rgb.shape[:2]
        scale=min(side/w,side/h)
        size=round(w*scale),round(h*scale)
        pad=(int(side)-size[0])//2,(int(side)-size[1])//2
        canvas=Image.new('RGB',(int(side),int(side)),(114,)*3)
        canvas.paste(Image.fromarray(rgb).resize(size,Image.Resampling.BILINEAR),pad)
        inp=np.asarray(canvas,np.float32)[None]/255
        s,z=detail['quantization']
        if s:
            limits=np.iinfo(detail['dtype'])
            inp=np.clip(np.rint(inp/s+z),limits.min,limits.max)
        self.net.set_tensor(detail['index'],inp.astype(detail['dtype']))
        self.net.invoke()
        return decode(unpack(self.net.get_tensor(self.out['index']),self.out),int(side),scale,pad,(h,w))

def intensity(rgb):
    return rgb.max(axis=2).astype(np.float32)

def segments(gray,rect,cut,bright):
    x,y,r,b=rect
    points=np.rint(POS*[r-x,b-y]+[x,y]).astype(int)
    k=max(1,int(min(r-x,b-y)*.045))
    values=[np.median(gray[max(0,j-k):j+k+1,max(0,i-k):i+k+1]) for i,j in points]
    bits=''.join(str(int((val>cut)==bright)) for val in values)
    return DIGITS.get(bits,'?')

class Reader:
    """Use YOLO for acquisition. Invalidate stale geometry before exposing any reading."""
    def __init__(self,detect,bright=True,refresh=150):
        self.detect=detect
        self.bright=bright
        self.refresh=refresh
        self.boxes=[]
        self.calls=0
        self.age=0
        self.pending=None
        self.invalid=0

    def acquire(self,rgb):
        self.calls+=1
        boxes=self.detect(rgb)
        digits=[r for c,r in boxes if c.isdigit()]
        if not digits:
            self.boxes=[]
            return None
        self.boxes=boxes
        self.age=0
        self.invalid=0
        # Learn an intensity threshold in the current illumination.
        levels=np.concatenate([intensity(rgb[t:b,l:r]).ravel() for l,t,r,b in digits])
        lo,hi=np.percentile(levels,[5,95])
        if hi-lo<22:
            self.boxes=[]
            return None
        self.cut=(hi+lo)/2
        # Downsample a ring of housing pixels around the row. Ignore changing glyphs.
        a=np.array([r for _,r in boxes])
        l,t=a[:,:2].min(0)
        r,b=a[:,2:].max(0)
        h,w=rgb.shape[:2]
        yy,xx=np.mgrid[max(t-24,0):min(b+24,h):3,max(l-24,0):min(r+24,w):3]
        keep=(xx<l-2)|(xx>=r+2)|(yy<t-2)|(yy>=b+2)
        self.ring=(yy[keep],xx[keep])
        self.reference=rgb[self.ring].astype(float)
        self.shape=rgb.shape
        self.pending=None
        return ''.join(c for c,_ in boxes)

    def step(self,rgb):
        if not self.boxes or self.age>=self.refresh or rgb.shape!=self.shape:
            return self.acquire(rgb),'detect'
        delta=abs(rgb[self.ring].astype(float)-self.reference)
        if not delta.size or delta.mean()>14 or (delta>36).mean()>.09:
            return self.acquire(rgb),'relock'
        self.age+=1
        chars=[]
        for char,rect in self.boxes:
            l,t,r,b=rect
            if char.isdigit():
                chars.append(segments(intensity(rgb[t:b,l:r]),(0,0,r-l,b-t),self.cut,self.bright))
            elif char=='.':
                if (np.median(intensity(rgb[t:b,l:r]))>self.cut)==self.bright:chars.append('.')
            else:chars.append(char)
        value=''.join(chars)
        if '?' in value:
            self.invalid+=1
            self.pending=None
            if self.invalid>=3:return self.acquire(rgb),'relock'
            return None,'uncertain'
        self.invalid=0
        if value!=self.pending:
            self.pending=value
            return None,'settling'
        return value,'sample'

def main():
    import argparse,cv2,csv
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('--source',default='0')
    p.add_argument('--dark',action='store_true')
    p.add_argument('--frames',type=int,default=900)
    p.add_argument('--csv',default='readings.csv')
    args=p.parse_args()
    reader=Reader(Detector(args.model),bright=not args.dark)
    cap=cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():raise ValueError('Camera or video unavailable')
    timings=[]
    start=perf_counter()
    with open(args.csv,'w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['frame','seconds','reading','mode','processing_ms'])
        for n in range(args.frames):
            ok,bgr=cap.read()
            if not ok:break
            before=perf_counter()
            value,mode=reader.step(bgr[:,:,::-1])
            timings.append(1000*(perf_counter()-before))
            writer.writerow([n,perf_counter()-start,value,mode,timings[-1]])
            if value is not None:print(value,mode)
    cap.release()
    if timings:print('FPS including acquisition',len(timings)/(perf_counter()-start),'p95 ms',np.percentile(timings,95),'detector calls',reader.calls)
if __name__=='__main__':main()
