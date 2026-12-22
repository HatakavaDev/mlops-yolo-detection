import argparse,json,subprocess,datetime
from pathlib import Path
import torch,ultralytics
from ultralytics import YOLO
p=argparse.ArgumentParser()
for k,v in dict(model='yolo11n.pt',data='configs/construction-ppe-small.yaml',epochs=10,imgsz=320,batch=1,device='cpu',project='runs/lab03_script',name='yolo11n_construction_ppe_small',workers=2,seed=42).items():
    p.add_argument('--'+k,type=type(v),default=v)
p.add_argument('--track',action='store_true')
a=vars(p.parse_args())
tracking=a.pop('track')
if tracking:
    from ultralytics import settings
    settings.update({'mlflow':False})
a['project']=str(Path(a['project']).resolve())
meta=dict(args=a,started=datetime.datetime.now().isoformat(),torch=torch.__version__,ultralytics=ultralytics.__version__,git_base=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),dataset=Path('datasets/construction-ppe-small.dvc').read_text())
model=YOLO(a['model'])
model.train(**{k:v for k,v in a.items() if k!='model'})
(model.trainer.save_dir/'metadata.json').write_text(json.dumps(meta,indent=2))

if tracking:
    from track import track
    track(model.trainer.save_dir)
