import argparse,json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
p=argparse.ArgumentParser()
p.add_argument('--results',required=True,type=Path)
p.add_argument('--output-dir',default='artifacts/lab03/metrics',type=Path)
a=p.parse_args()
a.output_dir.mkdir(parents=True,exist_ok=True)
df=pd.read_csv(a.results)
df.columns=df.columns.str.strip().str.replace('metrics/','',regex=False).str.replace('(B)','',regex=False)
df=df.set_index('epoch')[['precision','recall','mAP50','mAP50-95']]
best=int(df['mAP50-95'].idxmax())
summary=dict(best_epoch=best,best_metrics=df.loc[best].to_dict(),last_epoch=int(df.index[-1]),last_epoch_metrics=df.iloc[-1].to_dict())
(a.output_dir/'metrics_summary.json').write_text(json.dumps(summary,indent=2))
df.loc[[best,df.index[-1]]].assign(stage=['best','last']).to_csv(a.output_dir/'metrics_summary.csv')
for name,cols in [('precision_recall',df.columns[:2]),('map',df.columns[2:])]:
    ax=df[cols].plot(marker='o',grid=True,figsize=(9,4))
    ax.axvline(best,ls='--',color='gray')
    plt.tight_layout()
    plt.savefig(a.output_dir/(name+'_plot.png'),dpi=140)
    plt.close()
print(json.dumps(summary,indent=2))
