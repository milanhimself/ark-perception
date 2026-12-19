"""Synthetic test of the fast path, with known rectangles in place of YOLO."""
import csv,sys
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from test_project import panel,Reader
from time import perf_counter
import numpy as np
base=Path(__file__).parent/'meter'
def main():
    display=Image.new('RGB',(1040,232),'#112c41')
    draw=ImageDraw.Draw(display)
    try:font=ImageFont.truetype('arial.ttf',18)
    except OSError:font=ImageFont.load_default(size=18)
    boxes=[]
    reader=Reader(lambda frame:boxes)
    timings=[]
    with (base/'demo.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['frame','truth','output','mode','elapsed_ms'])
        for i in range(120):
            value=['380','234','609','957'][i//30]
            frame,boxes=panel(value,offset=30 if i>=60 else 0)
            before=perf_counter()
            result,mode=reader.step(frame)
            ms=1000*(perf_counter()-before)
            writer.writerow([i,value,result,mode,round(ms,4)])
            if mode=='sample':timings.append(ms)
            if result is not None:assert result==value
            if i in [0,32,60,92]:
                x=15+(i//30)*256
                display.paste(Image.fromarray(frame),(x,48))
                draw.text((x,12),f'Frame {i}   /   {mode}',font=font,fill='#81e7cd')
                draw.text((x,190),f'Reading    {result}',font=font,fill='white')
    display.save(base/'demo.png')
    print('Synthetic test • stub detections',reader.calls,'stable samples',len(timings),'median ms',np.median(timings))
if __name__=='__main__':main()
