"""Read-only observer of actual official thresholded targets; no ground-truth access."""
import json,time,torch
import detectron2.modeling.meta_arch.amrod as official
class PseudoLabelObserver:
    def __init__(self,path,categories):
        self.file=path.open('w',encoding='utf8');self.categories=categories;self.context=None;self.calls=0;self.seconds=0.;self.parity_checked=False;self.original=official.process_pseudo_label
        official.process_pseudo_label=self.observe
    def observe(self,proposals,thresholds,dynamic=False):
        targets=self.original(proposals,thresholds,dynamic);start=time.perf_counter()
        assert self.context is not None and len(targets)==1
        if not self.parity_checked:
            cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state_all();expected=self.original(proposals,thresholds,dynamic)
            assert all(torch.equal(a.gt_boxes.tensor,b.gt_boxes.tensor) and torch.equal(a.gt_classes,b.gt_classes) and torch.equal(a.scores,b.scores) for a,b in zip(targets,expected))
            assert torch.equal(cpu_rng,torch.get_rng_state()) and all(torch.equal(a,b) for a,b in zip(cuda_rng,torch.cuda.get_rng_state_all()))
            self.parity_checked=True
        result=targets[0];height,width=result.image_size;records=[]
        boxes=result.gt_boxes.tensor.detach().cpu().tolist();classes=result.gt_classes.detach().cpu().tolist();scores=result.scores.detach().cpu().tolist()
        for box,cls,score in zip(boxes,classes,scores):
            records.append(dict(category_id=self.categories[cls]['id'],class_index=cls,box_xyxy_resized=box,confidence=score))
        row=dict(**self.context,target_image_size=[height,width],thresholds=[float(x) for x in thresholds] if dynamic else float(thresholds),dynamic=dynamic,selected_targets=records)
        self.file.write(json.dumps(row)+'\n');self.file.flush();self.calls+=1;self.seconds+=time.perf_counter()-start
        return targets
    def close(self,path):
        official.process_pseudo_label=self.original;self.file.close()
        path.write_text(json.dumps(dict(status='observations_saved',native_target_generation_calls=self.calls,first_actual_target_numerical_and_rng_parity=self.parity_checked,observer_seconds=self.seconds,labels_accessed=False,scope='Actual selected pseudo targets only after native monitor allowed candidate; rejected/no-valid branches do not generate targets. Observer time is included in measured adaptation latency; no GT or altered loss/threshold/optimizer.'),indent=2))
