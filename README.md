# MoSTE: Mixture of Spatio-Temporal Experts for Deepfake Detection in Videos

Charbel Yahchouchi<sup>†</sup>, Nabyl Quignon<sup>†</sup>, Noemi Roggero, Laurent Saroul, Antitza Dantcheva

<sup>†</sup> Equal contribution

* Our paper is accepted at **WACV 2027** · [Paper](https://arxiv.org/pdf/2611.12443)

Official PyTorch implementation of MoSTE.

<p align="center">
  <img src="img/main_figure.png" width="100%" alt="MoSTE architecture: CLIP ViT blocks with MoSTE adapters, each routing tokens to spatial and temporal attention experts">
</p>

## Table of contents

- [Overview](#overview)
- [Main results](#main-results)
- [Setup](#setup)
- [Prepare the data](#prepare-the-data)
- [Pretrained weights](#pretrained-weights)
- [Evaluation](#evaluation)
- [Training](#training)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

## Overview

MoSTE turns a frozen CLIP ViT-L/14 image encoder into a video deepfake detector with lightweight
spatio-temporal mixture-of-experts adapters.

* After every CLIP transformer block, a bottleneck adapter projects the tokens to a small width
  and feeds them to two expert pools.
  * **Spatial experts** attend across the patches of each frame.
  * **Temporal experts** attend across the frames at each token position.
* Each pool has its own top-k router. Expert load is balanced without an auxiliary loss, by a
  per-expert routing bias updated after every step (as in DeepSeek-V3).
* The adapter's up-projection is zero-initialised, so training starts from the unchanged CLIP.
* A clip is scored by averaging the CLIP pooled features of its frames and applying a linear head.

Only the adapters, a per-frame temporal embedding and the linear head are trained. CLIP,
including its position embeddings, stays frozen.

## Main results

Cross-manipulation evaluation (Protocol-2): models are trained on FF++ and tested on CDF-domain
face-swap and face-reenactment manipulations from DF40. All methods use the official checkpoints
and settings released by their authors. Metric: video-level AUC (%). Best in **bold**, second best
<ins>underlined</ins>.

<table>
  <thead>
    <tr><th rowspan="2">Method</th><th colspan="5">Face swap</th><th colspan="4">Face reenactment</th></tr>
    <tr><th>BleFace</th><th>Inswap</th><th>Simswap</th><th>UniFace</th><th>Avg.</th><th>Wav2Lip</th><th>LIA</th><th>TPSM</th><th>Avg.</th></tr>
  </thead>
  <tbody>
    <tr><td>UCF</td><td>66.3</td><td>70.5</td><td>47.3</td><td>66.7</td><td>62.7</td><td>71.0</td><td>87.2</td><td>57.0</td><td>71.7</td></tr>
    <tr><td>ProDet</td><td>83.1</td><td>75.1</td><td>64.4</td><td>78.4</td><td>75.3</td><td>71.5</td><td>75.1</td><td>46.7</td><td>64.4</td></tr>
    <tr><td>DFD-FCG</td><td><b>95.4</b></td><td><ins>93.7</ins></td><td><ins>92.7</ins></td><td><b>97.9</b></td><td><ins>94.9</ins></td><td>57.4</td><td><b>98.5</b></td><td><b>89.5</b></td><td><ins>81.8</ins></td></tr>
    <tr><td>GenD</td><td>92.8</td><td>89.1</td><td>90.1</td><td>97.0</td><td>92.3</td><td><b>78.9</b></td><td>88.8</td><td>70.8</td><td>79.5</td></tr>
    <tr><td>EFFORT</td><td>89.7</td><td>87.8</td><td>86.9</td><td>92.8</td><td>89.3</td><td>64.5</td><td>79.6</td><td>62.2</td><td>68.8</td></tr>
    <tr><td>ForAda</td><td>82.8</td><td>89.1</td><td>75.9</td><td>86.0</td><td>83.4</td><td>57.8</td><td>79.5</td><td>62.7</td><td>66.7</td></tr>
    <tr><td><b>MoSTE (ours)</b></td><td><ins>93.7</ins></td><td><b>96.3</b></td><td><b>95.7</b></td><td><ins>97.7</ins></td><td><b>95.9</b></td><td><ins>78.4</ins></td><td><ins>97.4</ins></td><td><ins>82.4</ins></td><td><b>86.1</b></td></tr>
  </tbody>
</table>

## Setup

```bash
conda env create -f environment.yml
conda activate moste
```

Pinned versions: Python 3.10, PyTorch 2.3.1 / CUDA 12.1, transformers 4.44.2. Training used 4 × H100.

## Prepare the data

All data (preprocessed datasets and dataset JSON files) comes from
[DeepfakeBench](https://github.com/SCLBD/DeepfakeBench), and from [DF40](https://github.com/YZY-stack/DF40)
for the DF40 sets. Download them following their instructions, put the JSON files in
`dataset/dataset_json/`, and set `dataset_root_rgb` in the config to the folder holding the data.

## Pretrained weights

Weights trained on FF++: coming soon. Put the checkpoint in `weights/`.

## Evaluation

Set `test_dataset` in [config/test.yaml](config/test.yaml) (or pass `--test_dataset`) and run

```bash
python test.py --config_path ./config/test.yaml \
    --weights_path ./weights/moste_ffpp.pth \
    --test_dataset Celeb-DF-v2 DFDC DFDCP \
    --output ./results/moste_ffpp.json
```

or `WEIGHTS=./weights/moste_ffpp.pth bash test.sh`. The script prints AUC, EER, AP and accuracy
per dataset. Each test video gives `frame_num / clip_size` = 4 clips of 8 consecutive frames, and
metrics are computed over clips (`video_auc` equals `auc` for this model).

## Training

```bash
# FF++ c23 -> cross-dataset (4 GPUs)
torchrun --nproc_per_node=4 train.py --config_path ./config/train.yaml --ddp


# single GPU
python train.py --config_path ./config/train.yaml
```

`--train_dataset` / `--test_dataset` override the lists in the config. 



## Citation
Coming soon ...
<!-- ```bibtex
@inproceedings{yahchouchi2027moste,
  title     = {{MoSTE}: Mixture of Spatio-Temporal Experts for Deepfake Detection in Videos},
  author    = {Yahchouchi, Charbel and Quignon, Nabyl and Roggero, Noemi and Saroul, Laurent and Dantcheva, Antitza},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
``` -->

## Acknowledgements

This code builds on [DeepfakeBench](https://github.com/SCLBD/DeepfakeBench) (data pipeline,
training and evaluation loops) and uses data and splits from [DF40](https://github.com/YZY-stack/DF40).
The adapter design code follows [ST-Adapter](https://github.com/linziyi96/st-adapter), and the
auxiliary-loss-free load balancing follows [DeepSeek-V3](https://arxiv.org/abs/2412.19437).

