# Masked Prototype Learning for Multi-class Unsupervised Anomaly Detection

This repository contains the implementation of MPAD.

## Environment

Use Python 3.9 with the NVIDIA CUDA 11.8 PyTorch wheels. The benchmark evaluator uses ADEval on CUDA.

```bash
python -m pip install -r requirements.txt
```

## Datasets

Use the official training and test splits. Set `--data_path` to the directory containing the product category folders.

| Dataset | Directory layout |
| --- | --- |
| MVTec-AD | `<root>/<category>/train/good`, `<root>/<category>/test/<defect>`, and `<root>/<category>/ground_truth/<defect>` |
| VisA | The official 1-class split converted to the folder layout used for MVTec-AD |
| Real-IAD | `<root>/<category>/…` and `<root>/realiad_jsons/<category>.json`. Each JSON provides `train` and `test` records with image paths, anomaly classes, and mask paths for anomalous images |

## Training

The default configuration uses MPAD-B with a frozen DINOv2-R ViT-B/14 encoder. Select `--encoder dinov2reg_vit_small_14` for MPAD-S. The prototype count defaults to 32. Use `--INP_num 4` to reproduce the Real-IAD configuration reported in the paper. Both models use `--inp_mask 0.2` by default, a 448-pixel resize, a 392-pixel center crop, batch size 16, and 200 epochs.

```bash
python run.py --phase train --dataset MVTec-AD \
  --data_path /path/to/mvtec --device cuda:0 --save_dir runs/mvtec
```

The model loads the DINOv2-R checkpoint from `backbones/weights/` for training and evaluation. For offline use, place `dinov2_vitb14_reg4_pretrain.pth` or `dinov2_vits14_reg4_pretrain.pth` there before running. The loader downloads the selected checkpoint if it is missing. Training saves the final epoch to `model.pth` in the experiment directory. The directory is created under `--save_dir` and named after `--save_name` (default `MPAD`) followed by the dataset, encoder, and training configuration.

## Evaluation

Use the same model and experiment arguments as in training. The test phase reads the experiment's `model.pth` by default. Set `--checkpoint` to load a full MPAD checkpoint from another location.

```bash
python run.py --phase test --dataset MVTec-AD \
  --data_path /path/to/mvtec --device cuda:0 --save_dir runs/mvtec
```

The evaluator reports the seven image- and pixel-level metrics per category, their category macro averages, and mAD in the experiment's `test/log.txt`.

## Acknowledgements

Our implementation builds on the open-source code from [Dinomaly](https://github.com/guojiajeremy/Dinomaly) and [INP-Former](https://github.com/luow23/INP-Former). We thank the authors for sharing their work.
