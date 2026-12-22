import argparse
from pathlib import Path
from ultralytics import YOLO
p=argparse.ArgumentParser()
for k,v in dict(model='artifacts/lab03/model/best.pt',source='datasets/construction-ppe-small/images/val',conf=.25,project='runs/lab03_prediction',name='predictions_best_model',imgsz=320).items():
    p.add_argument('--'+k,default=v,type=type(v))
a=vars(p.parse_args())
a['project']=str(Path(a['project']).resolve())
model=YOLO(a.pop('model'))
for r in model.predict(**a,device='cpu',save=True,stream=True,verbose=False):
    print(len(r.boxes),Path(r.path).name)
