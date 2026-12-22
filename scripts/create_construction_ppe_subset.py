import argparse, shutil, random, yaml
from pathlib import Path
p=argparse.ArgumentParser()
for split,n in zip(('train','val','test'),(100,30,0)):
    p.add_argument('--'+split,type=int,default=n)
p.add_argument('--overwrite',action='store_true')
a=p.parse_args()
src=Path('datasets/construction-ppe')
dst=src.with_name('construction-ppe-small')
cfg=yaml.safe_load((src/'data.yaml').read_text())
cfg['path']=str(src.resolve())
Path('configs/construction-ppe.yaml').write_text(yaml.safe_dump(cfg))
cfg['path']=str(dst.resolve())
rng=random.Random(42)
if dst.exists():
    if not a.overwrite: p.error('Use --overwrite to replace subset')
    shutil.rmtree(dst)
for part in ('train','val','test'):
    images={f.stem:f for f in (src/'images'/part).glob('*') if f.suffix.lower() in ('.png','.jpg','.jpeg')}
    labels={f.stem:f for f in (src/'labels'/part).glob('*.txt')}
    keys=sorted(images.keys() & labels.keys())
    n=getattr(a,part)
    print(part,'images',len(images),'labels',len(labels),'paired',len(keys),'selected',n)
    if not n:
        cfg.pop(part,None)
        continue
    cfg[part]='images/'+part
    for folder in ('images','labels'):
        (dst/folder/part).mkdir(parents=True)
    for key in rng.sample(keys,n):
        for row in labels[key].read_text().splitlines():
            cls,*coords=row.split()
            if int(cls) not in cfg['names'] or len(coords)!=4 or not all(0<=float(x)<=1 for x in coords):
                raise ValueError((key,row))
        for folder,f in [('images',images[key]),('labels',labels[key])]:
            shutil.copy2(f,dst/folder/part/f.name)
(dst/'data.yaml').write_text(yaml.safe_dump(cfg))
Path('configs/construction-ppe-small.yaml').write_text(yaml.safe_dump(cfg))
