"""List or serially run the prescribed historical and added adaptation streams."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

from study_paths import REPOSITORY


def added_command(study, output, job):
    method, condition = job['method'],job['condition']
    if condition == 'dawn_sand':
        launch, specific = 'launch_native_dawn.py', ['--method',method]
    elif method == 'amrod':
        launch, specific = 'launch_native_amrod.py', ['--condition',condition]
    elif condition.startswith('coco_'):
        launch = 'launch_native_stfar_coco.py'
        specific = ['--corruption',condition.removeprefix('coco_').removesuffix('_s5')]
    else:
        launch, specific = 'launch_native_stfar_adapter.py', ['--condition',condition]
    args = ['--study-root',str(study),'--output',str(output/job['flow']),'--seed',job['seed']]
    return [str(REPOSITORY/'scripts'/launch),*specific,*args]


def historical_command(study, job):
    method, condition = job['method'],job['condition']
    options = ['--seed',job['seed']]
    entry = f'formal50_{method}_{condition}.py'
    if condition.startswith('coco_'):
        corruption = condition.removeprefix('coco_').removesuffix('_s5')
        if method == 'amrod':
            entry = 'formal50_amrod_coco.py'
            options += ['--corruption', corruption]
        else:
            entry = f'formal50_stfar_coco_{corruption}.py'
    return [str(study/'scripts'/entry),*options]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=REPOSITORY/'outputs/native')
    parser.add_argument('--cohort',choices=('historical','added','all'),default='added')
    parser.add_argument('--method',choices=('amrod','stfar'))
    parser.add_argument('--condition')
    parser.add_argument('--amrod-python',default='amrod-python')
    parser.add_argument('--stfar-python',default='stfar-python')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--execute',action='store_true')
    mode.add_argument('--preflight',action='store_true')
    args=parser.parse_args()
    study, output = args.study_root.resolve(),args.output.resolve()
    if study==output or study in output.parents:
        parser.error('Added-run output must be outside the study input tree')
    if args.preflight and args.cohort!='added':
        parser.error('Native launcher preflight is supported for the added cohort')
    with (REPOSITORY/'configs/stream_matrix.csv').open(newline='',encoding='utf-8') as handle:
        jobs=[j for j in csv.DictReader(handle) if (args.cohort=='all' or j['source']==args.cohort)
              and (not args.method or args.method==j['method']) and (not args.condition or args.condition==j['condition'])]
    if not jobs:
        parser.error('No matching stream')
    for job in jobs:
        method=job['method']
        executable = getattr(args, method+'_python')
        if args.execute or args.preflight:
            candidate=Path(executable)
            if candidate.is_file():
                executable=str(candidate.resolve())
        if job['source']=='added':
            command=[executable,*added_command(study,output,job)]
            if args.preflight: command.append('--preflight')
        else:
            command=[executable,*historical_command(study,job)]
        print(json.dumps({'flow':job['flow'],'candidates':int(job['candidates']),'command':command}),flush=True)
        if not (args.preflight or args.execute):
            continue
        root = ('AMROD/detectron2',) if method=='amrod' else ('STFAR/thirdparty/mmdetection','STFAR')
        libraries=[study/name for name in (*root,'scripts')]
        environment=os.environ.copy()
        environment.update(PYTHONPATH=os.pathsep.join(map(str,libraries)),DETECTRON2_DATASETS=str(study/'data'),
                           PYTHONDONTWRITEBYTECODE='1',TTA_STUDY_ROOT=str(study))
        subprocess.run(command,cwd=study,env=environment,check=True)


if __name__ == '__main__':
    main()
