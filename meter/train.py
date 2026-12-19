"""Validate the ARK dataset, fine-tune YOLOv8n, then export and inspect full integer TFLite."""
from pathlib import Path
import argparse,json,hashlib,shutil
import numpy as np

NAMES=list('0123456789.')+['A','V','U','-']

def prepare(root,out):
    import yaml
    from PIL import Image
    cfg=yaml.safe_load((root/'data.yaml').read_text())
    classes=cfg['names']
    if isinstance(classes,dict):classes=[classes.get(i,classes.get(str(i))) for i in range(len(classes))]
    if list(map(str,classes))!=NAMES:raise ValueError(f'Verify the original class order before use: {classes}')
    seen=set()
    stats={}
    for split in ['train','val']:
        files=[f for f in (root/'images'/split).rglob('*') if f.suffix.lower() in ('.jpg','.jpeg','.png','.webp','.bmp')]
        if not files:raise ValueError(f'Missing images/{split}')
        counts=np.zeros(len(NAMES),int)
        duplicates=0
        for f in sorted(files):
            with Image.open(f) as img:img.verify()
            digest=hashlib.sha256(f.read_bytes()).hexdigest()
            if split=='val' and digest in seen:duplicates+=1
            if split=='train':seen.add(digest)
            label=root/'labels'/split/f.relative_to(root/'images'/split).with_suffix('.txt')
            if not label.exists():raise ValueError(f'Missing label {label}. Check negatives before continuing.')
            for line in label.read_text().splitlines():
                if not line.strip():continue
                k,x,y,w,h=map(float,line.split())
                if not (k.is_integer() and 0<=k<len(NAMES) and 0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1):
                    raise ValueError(f'Invalid box in {label}: {line}')
                counts[int(k)]+=1
        stats[split]=dict(images=len(files),labels=dict(zip(NAMES,counts.tolist())),train_overlap=duplicates)
    (out/'audit.json').write_text(json.dumps(stats,indent=2))
    if stats['val']['train_overlap']:raise ValueError('Identical images across splits. See audit.json and resolve leakage.')
    cfg=dict(path=str(root.resolve()),train='images/train',val='images/val',names=NAMES)
    path=out/'data.yaml'
    path.write_text(yaml.safe_dump(cfg,sort_keys=False))
    return str(path.resolve())

def main(args):
    from ultralytics import YOLO
    import torch
    out=args.out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    cfg=prepare(args.dataset,out)
    device=0 if torch.cuda.is_available() else 'cpu'
    if args.checkpoint:
        checkpoint=args.checkpoint
    else:
        model=YOLO('yolov8n.pt')
        model.train(data=cfg,epochs=args.epochs,imgsz=416,batch=args.batch,device=device,
                    project=str(out),name='fit',seed=19,plots=True,workers=2,
                    fliplr=0,flipud=0,degrees=3,scale=.15,mosaic=.25,patience=10,amp=False)
        checkpoint=Path(model.trainer.best)
        shutil.copy2(checkpoint,out/'best.pt')
    model=YOLO(str(checkpoint))
    if list(model.names.values())!=NAMES:raise ValueError('Unexpected class order')
    metrics=model.val(data=cfg,imgsz=416,device=device,project=str(out),name='eval',plots=True)
    report={'checkpoint_mAP50':float(metrics.box.map50),'checkpoint_mAP50_95':float(metrics.box.map)}
    (out/'validation.json').write_text(json.dumps(report,indent=2))
    exported=Path(model.export(format='tflite',int8=True,data=cfg,imgsz=416,batch=1,device='cpu',nms=False))
    import tensorflow as tf
    for path in [exported,*sorted(exported.parent.glob('*int8*.tflite'))]:
        if not path.is_file():continue
        lite=tf.lite.Interpreter(model_path=str(path))
        lite.allocate_tensors()
        io=lite.get_input_details()+lite.get_output_details()
        if not all(x['dtype'] in [np.int8,np.uint8] and x['quantization'][0]>0 for x in io):continue
        if any(d['dtype']==np.float32 and len(d['shape'])>=2 for d in lite.get_tensor_details()):continue
        target=out/'meter_int8.tflite'
        shutil.copy2(path,target)
        report.update(bytes=target.stat().st_size,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                      tensors=[dict(shape=d['shape'].tolist(),dtype=d['dtype'].__name__,quant=d['quantization']) for d in io])
        (out/'validation.json').write_text(json.dumps(report,indent=2))
        print(report)
        return
    raise RuntimeError('No verified integer model found. Check the converter logs and tensor dtypes.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset',type=Path)
    p.add_argument('--out',type=Path,default=Path('meter/run'))
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--checkpoint',type=Path,help='Evaluate and export a trained checkpoint without retraining')
    main(p.parse_args())
