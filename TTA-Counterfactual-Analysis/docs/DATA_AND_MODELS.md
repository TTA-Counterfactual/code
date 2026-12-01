# Data, models, and software

## Origin and versions

| Evaluation data | Official source and study preparation |
| --- | --- |
| COCO-C | Acquire COCO 2017 validation images and instances annotations. Consult the corruption benchmark and STFAR's data links. For byte checks use the study's generation settings and the pristine annotation hash. [COCO](https://cocodataset.org/#download) · [Robust detection benchmark](https://github.com/bethgelab/robust-detection-benchmark) · [STFAR data links](https://github.com/Lans1ng/STFAR) |
| PASCAL-C | Acquire the PASCAL VOC 2007 test data with images, XML annotations, and the official test list. Use the author-supplied benchmark links or generate the corruption PNGs locally with the study script. [PASCAL VOC 2007](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/) · [STFAR data links](https://github.com/Lans1ng/STFAR) |
| Clipart | Use the VOC-style Clipart dataset released by the CVPR 2018 cross-domain detection authors and its released list. [Clipart dataset README](https://github.com/naoto0804/cross-domain-detection/blob/master/datasets/README.md) |
| ExDark | Use the authors' ExDark image set, object boxes, and official test split. The scripts take the split file from the local copy. Observer inputs exclude target labels. [ExDark downloads](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset/tree/master/Dataset) · [Terms](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset/blob/master/Dataset/DATASET_TERMS.md) |
| DAWN | Use DAWN v3 (Detection in Adverse Weather Nature). Preserve the four weather directories and VOC-style XML. The event condition is Sand and the original descriptive endpoint benchmark has broader weather coverage. [DAWN v3](https://data.mendeley.com/datasets/766ygrbt8y/3) |

STFAR's authors provide COCO and VOC source weights and feature statistics. AMROD uses a Detectron2 Faster R-CNN R50-FPN 1× COCO source and a VOC source converted from the STFAR VOC student. Place the acquired files at the names in `configs/model_checkpoint_fingerprints.csv` and `native-inputs.json`. Compare SHA-256 before relying on numerical parity. The Detectron2 v0.6 model-zoo entry has training ID `137257794`. Run `runtime/scripts/convert_voc_source_to_detectron2.py` after staging it under the native study tree to map the VOC predictor. A locally serialized conversion may produce a different file hash; the original native VOC parity receipt and validated source bytes remain required by the strict runners. [STFAR weights and statistics](https://github.com/Lans1ng/STFAR) · [Detectron2 v0.6 model zoo](https://github.com/facebookresearch/detectron2/blob/v0.6/MODEL_ZOO.md)

Use the upstream Git checkouts identified by the study:

```sh
git clone --recursive https://github.com/Lans1ng/STFAR.git inputs/study/STFAR
git -C inputs/study/STFAR checkout e371d762ebbc934433b02511f3d3f202dddf5f1c
git -C inputs/study/STFAR submodule update --init --recursive
git clone https://github.com/ShileiCao/AMROD.git inputs/study/AMROD
git -C inputs/study/AMROD checkout 199133286d603159c6bcae2ce4338dbc31fb50fd
```

The commits identify the upstream provenance. File-level SHA-256 entries in `native-inputs.json` identify the exact study configurations and assets wherever recorded. The archived Windows environment used compiled operators and compatibility configuration. Installation from a newer commit, a different build, or an unverified local conversion is a new reproduction environment and must be reported as such.

Use separate environments so the two detector forks resolve independently. Some historical and current runners also verify that the executable path includes the corresponding environment name.

| Environment | Recorded core versions |
| --- | --- |
| `stfar_env` | Python 3.8.20, PyTorch 1.13.1+cu117, torchvision 0.14.1+cu117, MMCV 1.7.2 with its operators, MMDetection fork based on 2.16.0, NumPy 1.23.1 |
| `amrod_env` | Python 3.8.20, PyTorch 1.13.1+cu117, torchvision 0.14.1+cu117, the AMROD Detectron2 fork and its compiled extension, NumPy 1.24.4, OpenCV 4.8.1.78, cloudpickle 3.0.0 |
| CPU | Python 3.10.21 and the versions in `requirements-analysis.txt`. Install `requirements-preprocessing.txt` as well for corruptions and raw TIDE scoring. |

```sh
conda create -n stfar_env python=3.8.20 pip
conda create -n amrod_env python=3.8.20 pip
conda run -n stfar_env python -m pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
conda run -n amrod_env python -m pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
```

Install STFAR's remaining dependencies and MMCV operators using its README, and install the AMROD fork following its README and Detectron2's build instructions. Use the fork's import path before any other MMDetection/Detectron2 installation. Build CUDA/C++ operators for the target hardware and run `python -m pip check` in each environment. [PyTorch version matrix](https://pytorch.org/get-started/previous-versions/) · [STFAR](https://github.com/Lans1ng/STFAR) · [MMCV 1.7.2](https://github.com/open-mmlab/mmcv/tree/v1.7.2) · [AMROD](https://github.com/ShileiCao/AMROD) · [Detectron2 build instructions](https://github.com/facebookresearch/detectron2/blob/v0.6/INSTALL.md)

## Layout and preprocessing

Choose a writable study directory separate from archived experiments. Relative paths below are from the study directory:

```text
STFAR/thirdparty/mmdetection/
AMROD/detectron2/
checkpoints/
configs/
data/coco/val2017/
data/coco/annotations/instances_val2017.json
data/pascal/VOCdevkit/VOC2007/
data/clipart/{JPEGImages,Annotations,ImageSets/Main}/
data/exdark/raw/{ExDark_images,ExDark_boxes}/
data/dawn/raw/
scripts/
analysis/
results/update_utility_formal50/
```

Stage the authored files with `python scripts/stage_study.py --study-root inputs/study`. In the CPU environment, generate corruptions one severity at a time:

```sh
python inputs/study/scripts/generate_coco_c.py --severity 5
python inputs/study/scripts/generate_pascal_c.py --severity 5
python scripts/prepare_formal50_coco.py inputs/study/data/coco_c/severity_5/instances_val2017.json inputs/study/configs
python scripts/preprocess_local.py --dataset dawn --project-root inputs/study --output outputs/preparation/dawn
python scripts/preprocess_local.py --dataset exdark --project-root inputs/study --exdark-split-file inputs/study/data/exdark/raw/ExDark_train_test.txt --output outputs/preparation/exdark
python scripts/partition_local.py --dataset dawn --prepared outputs/preparation/dawn/instances_test.json --output inputs/study/configs/formal50_dawn_partition.json
python scripts/partition_local.py --dataset exdark --prepared outputs/preparation/exdark/instances_test.json --output inputs/study/configs/formal50_exdark_partition.json
```

Use the actual official ExDark split filename supplied with your download. For the full synthetic endpoint benchmark repeat the corruption commands at severities 1 and 3. The settings and ordered corruption names are in `configs/corruptions/`. For formal experiments place locally prepared annotations in `data/{dawn,exdark}/prepared/`. After preparing the four data inputs, `python inputs/study/scripts/prepare_remaining_formal50_adapters.py --partitions-only` builds local VOC-style annotations and formal adapter partitions. Apply the study's native configuration and scoring receipts before attempting a checked GPU replay.

`configs/partitions.json` records the SHA-256 of compact JSON integer vectors, exact candidate packet order, and the historical manifest byte hashes. Generated timestamps, serialized local absolute image paths, and the raw partition files themselves depend on provenance. `python scripts/stage_study.py --study-root inputs/study --verify-manifests` checks externally supplied historical manifests and exact partition fingerprints. The strict native launchers verify additional files against `native-inputs.json`. The release includes only protocol metadata and hash fingerprints for protected or location-dependent inputs. Observe the dataset-specific terms for any local copies.
