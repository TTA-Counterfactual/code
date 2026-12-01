# Third-party sources and terms

This repository contains the study's adapters, experiment logic and numerical results. Upstream repositories, compiled extensions, weights, and benchmark media are acquired separately. When using upstream resources, retain their licenses and copyright notices and follow their own terms.

| Component | Provenance and terms |
| --- | --- |
| STFAR | Official author repository. The inspected root did not list a project-wide license. Obtain the code from the authors and seek explicit permission before redistributing STFAR files or patches derived from them. [STFAR](https://github.com/Lans1ng/STFAR) |
| AMROD | Official author repository. The nested Detectron2 tree contains an Apache-2.0 license. The inspected AMROD root did not list a separate project-wide license. Verify the applicability and scope of the nested license for the fork and any author modifications before redistribution. [AMROD](https://github.com/ShileiCao/AMROD) · [Nested Detectron2 tree](https://github.com/ShileiCao/AMROD/tree/main/detectron2) |
| MMDetection and MMCV | OpenMMLab projects under Apache-2.0. Use the MMDetection fork pinned by STFAR for the original method. [MMDetection license](https://github.com/open-mmlab/mmdetection/blob/main/LICENSE) · [MMCV 1.7.2](https://github.com/open-mmlab/mmcv/tree/v1.7.2) |
| Detectron2 | Apache-2.0. The study uses the AMROD fork; the upstream v0.6 project provides its licensing, build instructions, and model zoo. [Detectron2 license](https://github.com/facebookresearch/detectron2/blob/v0.6/LICENSE) · [Build instructions](https://github.com/facebookresearch/detectron2/blob/v0.6/INSTALL.md) |
| Benchmark data and weights | Acquire them under the terms at each official source. ExDark restricts redistribution of dataset files and metadata. DAWN v3 lists CC BY-NC 3.0; follow the publisher's terms and any underlying source rights. [ExDark terms](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset/blob/master/Dataset/DATASET_TERMS.md) · [DAWN v3](https://data.mendeley.com/datasets/766ygrbt8y/3) |

The authors are reviewing the license for their code and permission to release the reference results. The upstream terms apply independently.
