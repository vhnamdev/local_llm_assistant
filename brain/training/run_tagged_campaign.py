"""Durable sequential Decision -> predicted tags -> tagged SLM -> regression campaign."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
START='<!-- epoch500:start -->'
END='<!-- epoch500:end -->'


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def write_text(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(value);temp.replace(path)


def write_json(path,value):write_text(path,json.dumps(value,indent=2)+'\n')


def latest_epoch(folder):
    path=folder/'epochs.jsonl'
    if not path.exists():return None
    for line in reversed(path.read_text().splitlines()):
        try:return json.loads(line)
        except json.JSONDecodeError:continue
    return None


def stages(run,epochs):
    name=run.name
    decision=ROOT/'brain/checkpoints'/('intent_router_'+name)
    tagged=ROOT/'brain/data'/('intent_vnext_'+name+'_tagged')
    slm=ROOT/'brain/checkpoints'/('intent_vnext_'+name+'_tagged')
    common=[sys.executable,'-m']
    return [
      ('decision',decision,common+['training.train_intent_router','--data',str(ROOT/'brain/data/intent_vnext_20261215_hard'),
       '--init',str(ROOT/'brain/checkpoints/intent_router_20261215_hard/best.pt'),'--out',str(decision),'--epochs',str(epochs),'--steps','512','--lr','0.00005']),
      ('prepare_tags',tagged,common+['data.generators.prepare_tagged_intents','--data',str(ROOT/'brain/data/intent_vnext_20261215_hard'),
       '--decision',str(decision/'best.pt'),'--out',str(tagged)]),
      ('slm',slm,common+['training.train_intent_vnext','--data',str(tagged),'--init',str(ROOT/'brain/checkpoints/intent_vnext_20261215_hard_tagged/best.pt'),
       '--out',str(slm),'--epochs',str(epochs),'--steps','512','--batch-size','8','--lr','0.00005','--teacher-weight','0','--defer-test']),
      ('evaluate',run/'evaluation',common+['evaluation.evaluate_intent_routing','--device','cuda','--decoder',str(slm/'best.pt'),
       '--router',str(decision/'best.pt'),'--data',str(tagged),'--out',str(run/'evaluation')])]


def update_docs(run,state):
    body=f"{START}\n## 500-epoch PC campaign\n\nState: **{state['state']}**; stage: `{state.get('stage','pending')}`. "
    body+=f"Requested {state['epochs_requested']} epochs EACH for Decision then SLM, 512 steps per epoch. "
    body+=f"Live status: `{run.relative_to(ROOT)}/status.json`; final report: `{run.relative_to(ROOT)}/REPORT.md`. "
    body+='Best weights use validation only; the existing 500-case test is exposed regression. No automatic deployment or Pi changes.\n'
    if state.get('error'):body+='Error: '+state['error']+'\n'
    body+=END
    for name in ('PROJECT_STATUS.md','GOAL.md'):
        path=ROOT/name;text=path.read_text()
        if START in text and END in text:
            begin=text.index(START);end=text.index(END,begin)+len(END)
            write_text(path,text[:begin]+body+text[end:])
        else:
            index=text.find('\n## ')
            if index<0:raise ValueError('Missing documentation insertion point')
            write_text(path,text[:index]+'\n\n'+body+'\n'+text[index:])


def report(run,state):
    text='# 500-epoch campaign\n\n'+f"State: {state['state']}. Requested {state['epochs_requested']} epochs per model, 512 steps per epoch.\n\n"
    for item in state.get('completed_stages',[]):
        text+=f"- {item['stage']}: completed; latest epoch {item.get('epoch','not applicable')}. Output: `{item['output']}`.\n"
    result=run/'evaluation/selection.json';test=run/'evaluation/synthetic_regression.json'
    if result.exists() and test.exists():
        chosen=json.loads(result.read_text())['selected'];s=json.loads(test.read_text())['stats']
        text+=f"\nValidation exact: {chosen['stats']['exact']}/{chosen['stats']['samples']}; language gate: {chosen['language_gate_passed']}.\n"
        text+=f"Exposed test: {s['utterances_all_states_exact']}/{s['unique_utterances']} utterances correct in both capability states; "
        text+=f"{s['exact']}/{s['samples']} capability rows exact, {s['non_no_action_on_no_action']} false-action rows, {s['missed_stop']} missed-stop rows.\n"
    if state.get('error'):text+='\nError: '+state['error']+'\n'
    text+='\nNo production weight/schema switch, Pi files, motor/servo commands or physical trials. Checkpoints are research candidates regardless of score.\n'
    (run/'REPORT.md').write_text(text)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--epochs',type=int,default=500);a=p.parse_args()
    run=a.out.resolve()
    if a.epochs<1 or run.exists() or not run.is_relative_to(ROOT):p.error('Positive epochs and a new output directory inside the repository required')
    plan=stages(run,a.epochs)
    if any(folder.exists() for phase,folder,cmd in plan):p.error('Campaign outputs already exist')
    if shutil.disk_usage(ROOT).free<3*1024**3:p.error('Need at least 3 GiB free for prepared data and rolling checkpoints')
    run.mkdir(parents=True)
    sources={str(path.relative_to(ROOT)):digest(path) for path in (ROOT/'brain').rglob('*.py') if not path.name.startswith('test_')}
    write_json(run/'sources.json',sources);write_json(run/'plan.json',[{'stage':n,'output':str(f),'command':c} for n,f,c in plan])
    state={'state':'running','pid':os.getpid(),'epochs_requested':a.epochs,'steps_per_epoch':512,
           'started_utc':datetime.now(timezone.utc).isoformat(),'completed_stages':[]}
    env={**os.environ,'PYTHONPATH':str(ROOT/'brain')+os.pathsep+str(ROOT)}
    child=None
    def cancelled(signum,frame):raise InterruptedError('Campaign cancelled by signal '+str(signum))
    signal.signal(signal.SIGTERM,cancelled)
    try:
        for name,folder,command in plan:
            for path,expected in sources.items():
                if digest(ROOT/path)!=expected:raise RuntimeError('Source changed during campaign: '+path)
            if shutil.disk_usage(ROOT).free<3*1024**3:raise RuntimeError('Free disk space dropped below 3 GiB')
            for key in ('latest_validation','epoch_elapsed_s','child_pid'):state.pop(key,None)
            state.update(stage=name,stage_started_utc=datetime.now(timezone.utc).isoformat(),epoch=0,best_epoch=None,output=str(folder))
            write_json(run/'status.json',state);update_docs(run,state)
            with (run/(name+'.log')).open('w') as log:
                child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                state['child_pid']=child.pid
                while child.poll() is None:
                    row=latest_epoch(folder) if name in ('decision','slm') else None
                    if row:
                        state.update(epoch=row['epoch'],best_epoch=row['best_epoch'],latest_validation=row['stats'],epoch_elapsed_s=row['elapsed_s'])
                    state['updated_utc']=datetime.now(timezone.utc).isoformat();write_json(run/'status.json',state)
                    time.sleep(10)
                if child.returncode:raise RuntimeError(f'{name} exited with code {child.returncode}; see {run/(name+".log")}')
            row=latest_epoch(folder) if name in ('decision','slm') else None
            if name in ('decision','slm') and (not row or row['epoch']!=a.epochs or not (folder/'last.pt').exists()):
                raise RuntimeError('Training ended without the requested final epoch/checkpoint: '+name)
            state['completed_stages'].append({'stage':name,'output':str(folder),'epoch':row['epoch'] if row else None,'best_epoch':row['best_epoch'] if row else None})
        state.update(state='completed',stage='finished',finished_utc=datetime.now(timezone.utc).isoformat())
    except BaseException as error:
        if child is not None and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        state.update(state='failed',error=str(error),finished_utc=datetime.now(timezone.utc).isoformat())
        (run/'failure.txt').write_text(traceback.format_exc())
    write_json(run/'status.json',state);report(run,state);update_docs(run,state)
    return 0 if state['state']=='completed' else 1


if __name__=='__main__':raise SystemExit(main())
