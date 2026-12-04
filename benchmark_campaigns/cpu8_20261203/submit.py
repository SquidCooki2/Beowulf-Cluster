import json, os, subprocess, shlex
from pathlib import Path
root=Path(__file__).resolve().parent
out=root/'submissions.json'
if out.exists(): raise SystemExit('Campaign already submitted; refusing duplicates')
runs=[]; previous=None
for model in ('malaria_mobilenet','scienceqa_smolvlm'):
 for n in (3,4):
  for repeat in (1,2,3):
   run_id=f'full-cpu8-20261203-{model}-{n}node-r{repeat}-seed0'
   env=dict(os.environ,PYTHONPATH=str(Path('.benchmark_deps').resolve()),MODEL=model,MODE='train',EPOCHS='10',SEED='0',RUN_ID=run_id,RESULTS_DIR=str(Path('results').resolve()),DATA_DIR=str(Path('data').resolve()),TORCH_HOME=str(Path('.torch_cache').resolve()),HF_HOME=str(Path('.hf_cache').resolve()),CONDA_ENV='beowulf',CONDA_MODULE='anaconda3',SKIP_ENV_SETUP='0')
   cmd=['sbatch','--parsable','--partition=Centaurus',f'--nodes={n}','--ntasks-per-node=1','--cpus-per-task=8','--mem=32G','--time=06:00:00']
   if previous: cmd += [f'--dependency=afterok:{previous}','--kill-on-invalid-dep=yes']
   cmd+=['hpc/pipeline_cpu.slurm']
   previous=subprocess.check_output(cmd,env=env,text=True).strip().split(';')[0]
   runs.append(dict(job_id=previous,model=model,nodes=n,repeat=repeat,seed=0,cores_per_stage=8,nonexclusive=True,run_id=run_id,results=str(Path('results',run_id).resolve()),command=shlex.join(cmd),environment={k:env[k] for k in ('PYTHONPATH','MODEL','MODE','EPOCHS','SEED','RUN_ID','RESULTS_DIR','DATA_DIR','TORCH_HOME','HF_HOME','CONDA_ENV','CONDA_MODULE','SKIP_ENV_SETUP')}))
   out.write_text(json.dumps(runs,indent=2));print(previous,run_id,flush=True)
cmd=['sbatch','--parsable','--partition=Centaurus','--nodes=1','--ntasks=1','--cpus-per-task=1','--mem=1G','--time=00:05:00',f'--dependency=afterok:{previous}','--kill-on-invalid-dep=yes',f'--output={root}/summary-slurm-%j.out','--wrap='+shlex.join(['/usr/bin/python3',str(root/'summarize.py')])]
(root/'summary_job.txt').write_text(subprocess.check_output(cmd,text=True))
