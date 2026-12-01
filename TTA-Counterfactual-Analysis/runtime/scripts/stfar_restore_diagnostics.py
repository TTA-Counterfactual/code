"""Record strict complete-state restore mismatches; never relax equality checks."""
import hashlib,json
from pathlib import Path
def verify(runner,payload,blob,out,validator):
    actual_aliases=validator.aliases(runner);actual=validator.components(runner);expected=payload['components']
    if actual_aliases==payload['aliases'] and actual==expected:return
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    changes={k:dict(expected=expected.get(k),actual=actual.get(k)) for k in sorted(set(actual)|set(expected)) if actual.get(k)!=expected.get(k)}
    report=dict(status='strict_restore_failed',changed_components=changes,aliases_equal=actual_aliases==payload['aliases'],blob_sha256=hashlib.sha256(blob).hexdigest(),runner_iter=runner.iter,runner_epoch=runner.epoch,blob_bytes=len(blob),policy='Preserve exact prestate and fail; no tolerance, skipped event or changed algorithm')
    (out/'RESTORE_FAILURE_DIAGNOSTICS.json').write_text(json.dumps(report,indent=2))
    (out/'restore_failure_prestate.pth').write_bytes(blob)
    raise AssertionError('Strict complete-state restore mismatch: '+repr(list(changes)[:30])+'; aliases_equal='+str(report['aliases_equal']))
