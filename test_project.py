"""Run with python test_project.py. No network or trained weights required."""
import sys,unittest
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root/'meter'),str(root/'flow')]
from lk import verified,forecast
from reader import Reader,decode,segments,intensity,PATTERNS,POS,unpack

def panel(value,offset=0,bright=True):
    bg,fg=(19,243) if bright else (243,19)
    im=Image.new('RGB',(230,126),(120,134,156))
    d=ImageDraw.Draw(im)
    d.rectangle((11+offset,8,176+offset,117),fill=(bg,)*3)
    boxes=[]
    for n,c in enumerate(value):
        l=23+offset+48*n
        t=22
        rect=l,t,l+40,t+80
        boxes.append((c,rect))
        for i,bit in enumerate(PATTERNS[int(c)]):
            x,y=(POS[i]*[40,80]+[l,t]).round().astype(int)
            w,h=(11,4) if i in (0,3,6) else (4,13)
            d.rounded_rectangle((x-w,y-h,x+w,y+h),radius=3,fill=((fg if bit=='1' else bg),)*3)
    return np.asarray(im),boxes

class Verification(unittest.TestCase):
    def test_translation(self):
        rng=np.random.default_rng(9)
        a=rng.normal(120,40,(80,80))
        a=sum(np.roll(a,(i,j),(0,1)) for i in range(3) for j in range(3))/9
        b=np.roll(a,(1,1),(0,1))
        p,q,_=verified(a,b,np.array([[21,26],[44,44],[50,55]],float))
        self.assertEqual(len(q),3)
        np.testing.assert_allclose(q-p,1,atol=.08)

    def test_flat(self):
        a=np.ones((50,50))
        self.assertEqual(len(verified(a,a,np.array([[20,20]]))[0]),0)

    def test_approach(self):
        t=np.arange(4.)
        p=np.array([[[x,2],[10-x,2]] for x in t])
        self.assertAlmostEqual(forecast(t,p)['time'],5)
        with self.assertRaises(ValueError):forecast(t,p[::-1])

    def test_segments(self):
        for bright in (True,False):
            for i in range(10):
                img,boxes=panel(str(i),bright=bright)
                self.assertEqual(segments(intensity(img),boxes[0][1],120,bright),str(i))

    def test_detector_tensor(self):
        tensor=np.zeros((1,19,3),np.int8)
        tensor[0,:4,:]=np.array([[30,30,70],[50,50,50],[20,20,20],[50,50,50]])
        tensor[0,7,0]=95
        tensor[0,6,1]=85
        tensor[0,4,2]=99
        pred=unpack(tensor,dict(quantization=(.01,0)))
        self.assertEqual([x[0] for x in decode(pred,100,1,(0,0),(100,100))],['3','0'])

    def test_recovery(self):
        # A deterministic stub isolates the state machine from YOLO accuracy.
        img,boxes=panel('380')
        moved,new_boxes=panel('234',30)
        answers=iter([boxes,new_boxes])
        r=Reader(lambda _:next(answers))
        self.assertEqual(r.step(img),('380','detect'))
        changed,_=panel('234')
        self.assertEqual(r.step(changed)[1],'settling')
        self.assertEqual(r.step(changed),('234','sample'))
        self.assertEqual(r.step(moved),('234','relock'))
        self.assertEqual(r.calls,2)

    def test_no_detection(self):
        self.assertIsNone(Reader(lambda _:[]).step(panel('2')[0])[0])

if __name__=='__main__':unittest.main(verbosity=2)
