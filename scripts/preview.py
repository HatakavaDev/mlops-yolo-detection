from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import yaml
root=Path(__file__).resolve().parents[1]
base=root/'datasets/construction-ppe-small'
names=yaml.safe_load((base/'data.yaml').read_text())['names']
f=next(f for f in sorted((base/'images/train').glob('*')) if 4<=len((base/'labels/train'/f.with_suffix('.txt').name).read_text().splitlines())<=8)
im=Image.open(f).convert('RGB')
w,h=im.size
draw=ImageDraw.Draw(im)
for line in (base/'labels/train'/f.with_suffix('.txt').name).read_text().splitlines():
    c,x,y,b,a=map(float,line.split())
    l,t=(x-b/2)*w,(y-a/2)*h
    draw.rectangle((l,t,l+b*w,t+a*h),outline='lime',width=3)
    draw.text((l,max(0,t-22)),names[int(c)],fill='white',stroke_fill='black',stroke_width=2,font=ImageFont.load_default(size=20))
print(f.name)
im.save(root/'reports/dataset_preview_example.png')
