from pathlib import Path
from mmdet.datasets.builder import DATASETS
from tta.clipart import ClipartDataset

@DATASETS.register_module()
class PascalCorruptionDataset(ClipartDataset):
    """Original VOC XML and evaluator; only image filenames change to PNG."""
    def load_annotations(self,ann_file):
        infos=super().load_annotations(ann_file)
        for info in infos:info['filename']=str(Path(info['filename']).with_suffix('.png'))
        return infos
