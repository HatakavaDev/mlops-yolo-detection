import mlflow,yaml,pandas as pd,subprocess,json
from pathlib import Path

def track(folder,local=False):
    folder=Path(folder)
    if local:
        base=Path('data/mlflow-local').resolve()
        base.mkdir(exist_ok=True,parents=True)
        mlflow.set_tracking_uri('sqlite:///'+str(base/'mlflow.db'))
    name='Construction-PPE-'+('local' if local else 'server')
    if local and not mlflow.get_experiment_by_name(name):
        mlflow.create_experiment(name,artifact_location=(base/'artifacts').as_uri())
    mlflow.set_experiment(name)
    args=yaml.safe_load((folder/'args.yaml').read_text())
    df=pd.read_csv(folder/'results.csv')
    df.columns=df.columns.str.replace('metrics/','',regex=False).str.replace('(B)','',regex=False)
    cols=['precision','recall','mAP50','mAP50-95']
    best=df.loc[df['mAP50-95'].idxmax()]
    dataset=yaml.safe_load(Path('datasets/construction-ppe-small.dvc').read_text())['outs'][0]['md5']
    tags={'dataset_dvc':dataset,'git_base':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'source_dir':str(folder),'student':'Shvets RI-31'}
    with mlflow.start_run(run_name='YOLO11n-'+str(args['imgsz'])+'px',tags=tags) as run:
        mlflow.log_params({k:args[k] for k in ['model','epochs','batch','imgsz','device','seed','workers']})
        for _,row in df.iterrows():
            mlflow.log_metrics(row[cols].to_dict(),step=int(row.epoch))
        mlflow.log_metrics(dict(best_epoch=int(best.epoch),best_map=float(best['mAP50-95']),train_seconds=float(df.time.iloc[-1])))
        for f in [folder/'results.csv',folder/'args.yaml',folder/'weights/best.pt',*folder.glob('*.svg')]:
            mlflow.log_artifact(str(f))
        info=dict(id=run.info.run_id,experiment=run.info.experiment_id,params={k:args[k] for k in ['imgsz','batch','epochs']},dataset=dataset,seconds=float(df.time.iloc[-1]),best_epoch=int(best.epoch),**best[cols].to_dict())
        Path('reports/recv4/'+('local' if local else 'server')+str(args['imgsz'])+'.txt').write_text(json.dumps(info,indent=2))
        print(info)
