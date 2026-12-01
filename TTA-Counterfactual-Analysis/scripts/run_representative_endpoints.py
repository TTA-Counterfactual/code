"""Run the missing native endpoints in the recorded seven-condition matrix."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from study_paths import REPOSITORY


def stages(job, study):
    method, condition, seed = job['method'].lower(), job['condition_id'], job['seed']
    code = REPOSITORY/'scripts'
    native = REPOSITORY/'runners/endpoints'
    work = REPOSITORY/'experiments/S2'
    train = study/'STFAR/tools/train.py'
    if job['dataset'] in ('COCO-C','PASCAL-C'):
        domain = 'coco' if job['dataset']=='COCO-C' else 'pascal'
        corruption = 'fog' if 'fog' in condition else 'gaussian_noise'
        scope = ('--corruption',corruption,'--severity','5','--seed',seed)
        if method=='stfar':
            config = work/'configs'/f'stfar_{domain}_c_{corruption}_s5_seed{seed}.py'
            entry=code/f'evaluate_stfar_s2_{domain}.py'
            return [('stfar',train,'--config',config,'--seed',seed),
                    ('stfar',entry,'predict',*scope),('analysis' if domain=='coco' else 'stfar',entry,'score',*scope)]
        entry=code/f'run_amrod_s2_{domain}.py'
        return [('amrod',entry,'adapt',*scope),('amrod',entry,'predict',*scope),('analysis',entry,'score',*scope)]
    if condition=='clipart_original':
        assert method=='stfar'
        return [('stfar',train,'--config',work/'configs'/f'stfar_clipart_seed{seed}.py','--seed',seed),
                ('stfar',native/'evaluate_stfar_clipart_student.py','--seed',seed)]
    domain = 'dawn_sand' if condition=='dawn_sand' else 'exdark'
    path=native/f'run_{method}_{"dawn_sand" if domain=="dawn_sand" else "real"}_endpoint.py'
    scope=('--dataset',domain,'--seed',seed)
    adapt = ('stfar',train,'--config',work/'configs'/f'stfar_{domain}_seed{seed}.py','--seed',seed) if method=='stfar' else (
        'amrod',path,*scope,'--method','amrod')
    return [adapt,(method,path,*scope,'--method',f'{method}_student')]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root',type=Path,required=True)
    parser.add_argument('--stfar-python',default='stfar-python')
    parser.add_argument('--amrod-python',default='amrod-python')
    parser.add_argument('--analysis-python',default=sys.executable)
    parser.add_argument('--method',choices=('stfar','amrod'))
    parser.add_argument('--condition')
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    study=args.study_root.resolve()
    path=REPOSITORY/'data/reference/endpoints/representative_endpoint_plan.csv'
    with path.open(encoding='utf-8-sig',newline='') as stream:
        jobs=list(csv.DictReader(stream))
    if len(jobs)!=42:
        raise ValueError('Expected 42 representative method-condition-seed combinations')
    for job in jobs:
        if (args.condition and args.condition!=job['condition_id']) or (args.method and args.method!=job['method'].lower()):
            continue
        commands=[]
        if job['evidence'].startswith('S2 '):
            commands=stages(job,study)
        print(json.dumps(dict(condition=job['condition_id'],method=job['method'],seed=job['seed'],
                             reference=job['evidence'],commands=[list(map(str,x)) for x in commands])),flush=True)
        if not args.execute:
            continue
        for kind, program, *options in commands:
            libraries=[REPOSITORY/'scripts',study/'scripts']
            if kind=='stfar':
                libraries += [study/'STFAR/thirdparty/mmdetection',study/'STFAR']
            elif kind=='amrod':
                libraries += [study/'AMROD/detectron2']
            environment=os.environ.copy()
            environment.update(TTA_STUDY_ROOT=str(study),TTA_S2_INPUT=str(study),
                               TTA_S2_OUTPUT=str(REPOSITORY/'experiments/S2'),
                               DETECTRON2_DATASETS=str(study/'data'),
                               PYTHONPATH=os.pathsep.join(map(str,libraries)),PYTHONDONTWRITEBYTECODE='1')
            if kind=='analysis':
                environment['CUDA_VISIBLE_DEVICES']=''
            executable=getattr(args,kind+'_python')
            if Path(executable).is_file():
                executable=str(Path(executable).resolve())
            if not program.is_file():
                raise FileNotFoundError(f'Prepare the native program and inputs before running {program}')
            working=study/'STFAR' if program.name=='train.py' else REPOSITORY
            subprocess.run([executable,str(program),*map(str,options)],cwd=working,env=environment,check=True)


if __name__=='__main__':
    main()
