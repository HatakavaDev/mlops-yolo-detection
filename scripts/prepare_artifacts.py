from pathlib import Path
import argparse,shutil
p=argparse.ArgumentParser()
p.add_argument('--run-dir',type=Path,required=True)
p.add_argument('--prediction-dir',type=Path,required=True)
p.add_argument('--output-dir',type=Path,default='artifacts/lab03')
p.add_argument('--max-predictions',type=int,default=5)
a=p.parse_args()
r=a.run_dir
def save(folder,paths):
    dest=a.output_dir/folder
    dest.mkdir(exist_ok=True,parents=True)
    for f in paths:
        shutil.copy2(f,dest/f.name)
save('model',[r/'weights/best.pt',r/'weights/last.pt'])
save('metrics',[r/'results.csv'])
save('metadata',[r/'metadata.json',r/'args.yaml'])
save('plots',list(r.glob('*.svg'))+list(r.glob('*.png'))+list(r.glob('val_batch*.jpg')))
save('predictions',sorted(a.prediction_dir.glob('*.jpg'))[:a.max_predictions])
