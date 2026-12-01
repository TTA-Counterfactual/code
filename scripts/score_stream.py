"""Score one saved native stream with the archived COCO and TIDE routines."""

import argparse
import json
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root',type=Path,required=True)
    parser.add_argument('--flow-directory',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cohort',choices=('historical','added'),required=True)
    args=parser.parse_args()
    study, flow = args.study_root.resolve(),args.flow_directory.resolve()
    destination=args.output.resolve()
    if destination==flow or flow in destination.parents:
        parser.error('Choose a scored output directory outside the prediction directory')
    sys.path.insert(0,str(study/'analysis'))
    import formal50_event_errors as scoring

    scoring.R=study
    original_annotation=scoring.domain_annotation

    def resolve(name):
        if '_coco_' in name and args.cohort=='added':
            return study/'data/coco_c/severity_5/instances_val2017.json',None
        if name.startswith(('amrod_exdark_','stfar_exdark_','amrod_dawn_','stfar_dawn_')):
            domain=name.split('_')[1]
            manifest=study/'configs'/f'formal50_{name.split("_",1)[1].rsplit("_seed",1)[0]}_adapter.json'
            assets=study/'data'/domain/'prepared'
            receipt=assets/'AUDIT.json' if (assets/'AUDIT.json').is_file() else assets/'SUCCESS.json'
            return study/json.loads(manifest.read_bytes())['ann'],json.loads(receipt.read_bytes())['evaluation_category_ids']
        return original_annotation(name)

    scoring.domain_annotation=resolve
    destination.mkdir(parents=True,exist_ok=True)
    # The release CLI processes one stream per invocation. The study daemon's
    # Windows-only lock is unnecessary for separate caller-selected outputs.
    scoring._analyze_flow(flow,destination)


if __name__=='__main__':
    main()
