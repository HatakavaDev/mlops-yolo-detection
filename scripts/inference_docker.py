import argparse,json,sys
from pathlib import Path
from time import perf_counter
import torch,ultralytics
from ultralytics import YOLO

def main():
    parser=argparse.ArgumentParser()
    for k,v in dict(model='/app/models/best.pt',source='/app/input',output='/app/output',imgsz=416,conf=0.25,device='cpu').items():
        parser.add_argument('--'+k,default=v,type=type(v))
    args=parser.parse_args()
    dest=Path(args.output)
    dest.mkdir(exist_ok=True,parents=True)
    model=YOLO(args.model)
    start=perf_counter()
    results=model.predict(source=args.source,conf=args.conf,imgsz=args.imgsz,device=args.device,
                          project=str(dest.parent.resolve()),name=dest.name,exist_ok=True,save=True,verbose=False)
    seconds=perf_counter()-start
    n=len(results)
    if not n:
        raise ValueError('No input images')
    summary=dict(vars(args),python=sys.version.split()[0],torch=torch.__version__,ultralytics=ultralytics.__version__,
                 images=n,detections=sum(len(r.boxes) for r in results),inference_seconds=seconds,
                 throughput=n/seconds,average_model_inference_ms=sum(r.speed['inference'] for r in results)/n,
                 files={Path(r.path).name:len(r.boxes) for r in results})
    (dest/'inference_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))
if __name__=='__main__':
    main()
