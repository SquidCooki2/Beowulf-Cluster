import json, statistics, subprocess
from pathlib import Path
root = Path(__file__).resolve().parent
runs = json.loads((root/'submissions.json').read_text())
rows=[]
for r in runs:
 d=Path(r['results'])
 n=r['nodes']
 partition=json.loads((d/'weights/partition.json').read_text())
 hosts=[]
 for i in range(n):
  tr=json.loads((d/f'train_stage{i}.json').read_text())
  inf=json.loads((d/f'infer_stage{i}.json').read_text())
  assert len(tr['epochs'])==10
  assert tr['config']['limit'] is None and tr['config']['seed']==0
  assert tr['system']['device']=='cpu' and tr['system']['torch_threads']==8
  assert inf['config']['layer_counts']==partition['layer_counts']
  assert (d/f'weights/stage{i}.pt').stat().st_size>0
  hosts.append(tr['system']['hostname'])
 assert len(set(hosts))==n
 tr=json.loads((d/'train_stage0.json').read_text())
 rows.append(dict(**r,hosts=hosts,partition=partition,median_images_per_s=statistics.median(e['images_per_s'] for e in tr['epochs'])))
summary=[]
for model in ('malaria_mobilenet','scienceqa_smolvlm'):
 for n in (3,4):
  values=[r['median_images_per_s'] for r in rows if r['model']==model and r['nodes']==n]
  assert len(values)==3
  summary.append(dict(model=model,nodes=n,run_medians=values,median=statistics.median(values),minimum=min(values),maximum=max(values),sample_stddev=statistics.stdev(values)))
(root/'summary.json').write_text(json.dumps(dict(runs=rows,summary=summary),indent=2))
ids=','.join(r['job_id'] for r in runs)
accounting=subprocess.check_output(['sacct','-j',ids,'--format=JobID,State,ExitCode,NodeList,AllocCPUS,ReqMem,Elapsed,MaxRSS','--parsable2'],text=True)
(root/'accounting.txt').write_text(accounting)
print(json.dumps(summary,indent=2))
