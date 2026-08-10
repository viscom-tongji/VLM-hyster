# VLM-hyster

**Bootstrapping Vision-Language Model for Hysteroscopic Surgical Scene Segmentation**

This repository is the implementation of our manuscript, which has been accepted by **Biomedical Signal Processing and Control**.

## Installation

Use a PyTorch build matching the CUDA version on the training machine, then install the project:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,medclip]"
```

The optional `medclip` extra installs the upstream MedCLIP implementation and its compatible legacy Transformers range. The first construction of `VLMHyster.from_medclip()` may download the MedCLIP image/text backbone from the HuggingFace and MedCLIP caches. A local MedCLIP checkpoint directory can be supplied with `--medclip-checkpoint`.

## Training

The defaults match the paper: 576 x 576 inputs, batch size 32, 100 epochs, Adam, weight decay `5e-4`, 10 warm-up epochs, balanced category sampling, and AMP on CUDA.

```bash
python -m vlm_hyster.train \
  --config configs/vlm_hyster.yaml \
  --manifest /path/to/manifest.jsonl \
  --output runs/vlm-hyster \
  --medclip-checkpoint /path/to/pretrained/medclip-vit
```

## Evaluation and inference

```bash
python -m vlm_hyster.evaluate \
  --manifest /path/to/manifest.jsonl \
  --checkpoint runs/vlm-hyster/best.pt \
  --split test

python -m vlm_hyster.infer \
  --image /path/to/frame.jpg \
  --checkpoint runs/vlm-hyster/best.pt \
  --output predictions/frame.png
```

The inference output is an indexed PNG whose pixel values use the label ids above. The model does not use text prompts or the masked distillation branch at inference time.


