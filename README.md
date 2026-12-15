# KSVLP

**A Knowledge-enhanced Self-distillation Visual-language Pre-trained Foundation Model for Pathology**

Zhihao Kang and Jing Chen

[Training code](training/) · [Benchmark results](#benchmark-results) · [Citation](#citation)

## Overview

KSVLP combines disease-guided image–text alignment with cross-view visual self-distillation. During training, a UNI student encodes a crop and an exponential moving average teacher encodes the resized full image. The student CLS embedding is used for image–text alignment. In the mean-pooling configuration, patch tokens from each view are pooled, projected and compared with a batch contrastive loss. Inference uses the student CLS embedding.

Relative to the internally trained UNI baseline, KSVLP improves weighted F1 on four of six zero-shot classification datasets. Its retrieval hit rates are lower in both directions on ARCH PubMed and ARCH Books. QuiltNet-B-16-PMB provides a released external comparison.

![KSVLP teacher–student training architecture](resources/main_diagram.svg)

## Checkpoints

| Model | Evaluation checkpoint | Visual encoder and training setup |
| --- | --- | --- |
| UNI baseline | (Will be released later.) | Single UNI ViT-L/16. Uses the KEEP training procedure with Quilt-1M as its sole pathology image–text training dataset, without visual self-distillation. |
| KSVLP |(Will be released later.)| Teacher–student UNI ViT-L/16. Evaluation uses the student encoder. |
| QuiltNet-B-16-PMB | [Released checkpoint](https://huggingface.co/wisdomik/QuiltNet-B-16-PMB) | Quilt-1M-trained external model with a ViT-B/16 visual encoder and a PubMedBERT text tower. |

The internal checkpoints and datasets are stored separately from the source tree. The paths above are relative to the training directory in the study environment.

## Quick start

The study used Python 3.10 on Linux with CUDA-enabled PyTorch. Run the commands below from the repository root. The dependency list is in [training/requirements.txt](training/requirements.txt).

```bash
conda create -n ksvlp python=3.10 -y
conda activate ksvlp
cd training
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/path_open_clip:$PWD"
python -m path_training.main --help
```

### Evaluate an internal checkpoint

Copy `configs/keep_config.yml` to a separate evaluation configuration. Set `DATASET.TRAIN_DATA` to an empty string, set `MODEL.RESUME` to the desired checkpoint and set `MODEL.IMAGE_ENCODER` to `uni` for the baseline or `uni_ts` for KSVLP. Set the UNI weights directory in `MODEL.PRETRAINED_IMAGE` (include the trailing slash) and the local PubMedBERT directory in `MODEL.BERT_PRETRAIN`. With a complete model checkpoint in `MODEL.RESUME`, set `MODEL.KNOWLEDGE_BERT` to `null` unless a separate text initialization is needed. Point `DATASET.ZEROSHOT_CLS`, `DATASET.ZEROSHOT_CLS_IMDIR` and `DATASET.ZEROSHOT_CLS_PROMPTS` to the classification manifest, images and prompts. For caption-to-image retrieval, set `DATASET.ZEROSHOT_RET` and `DATASET.ZEROSHOT_RET_IMDIR`. Clear the manifest setting for any task you are skipping.

```bash
python -m path_training.main --config_file ./configs/eval.yml
```

Classification manifests use `image_name` and `label`. Retrieval manifests use `image_name` and `caption`. The classification prompt JSON groups class names and templates by index, with `CLASSNAME` marking where each class name is inserted.

The checked-in evaluator reports caption-to-image retrieval. The paper's bidirectional comparison was run with a separate evaluation script in the study environment. It uses the same normalized image–text similarity matrix to rank images for each caption and captions for each image.

## Vision–language pretraining

Start from [the example configuration](training/configs/keep_config.yml). Set the paths for the training image directory, semantic-group manifest, disease knowledge graph and initialization weights. The example points to the single-tower baseline. For the KSVLP mean-pooling configuration, set `MODEL.IMAGE_ENCODER: uni_ts`, `DATASET.TEACHER_GLOBAL_VIEW: true`, `LOSS.TEACHER_TARGET_MODE: mean`, and `SOLVER.ACCUM_FREQ: 1`. Enable the distillation loss with a positive `LOSS.LOCAL_TO_GLOBAL_WEIGHT`. Set `MODEL.RESUME` only when resuming a compatible run.

```bash
python -m path_training.main --config_file ./configs/ksvlp.yml
```

## Data

- Training resources include [Quilt-1M](https://quilt1m.github.io/) and the published [pathology semantic groups and disease knowledge graph](https://huggingface.co/datasets/Loie/KEEP_dataset).
- Zero-shot classification uses [BACH](https://iciar2018-challenge.grand-challenge.org/Dataset/), [Chaoyang](https://github.com/bupt-ai-cz/HSA-NRL), [Osteosarcoma Tumor Assessment](https://doi.org/10.7937/TCIA.2019.BVHJHDAS), [CRC-VAL-HE-7K](https://zenodo.org/records/1214456), [Kather Texture 2016](https://doi.org/10.5281/zenodo.53169) and the official [MHIST](https://bmirds.github.io/MHIST/) test split.
- Bidirectional retrieval uses the [ARCH](https://warwick.ac.uk/fac/cross_fac/tia/data/arch/) PubMed and Books subsets. Each query is scored against its designated partner in the paired manifest.

## Benchmark results

### Zero-shot classification

Scores are weighted F1 (%). Osteosarcoma scores are the median across 21 prompt sets and exclude 44 mixed-label tiles. Each other dataset uses one prompt per class.

| Dataset | Tiles | UNI baseline | KSVLP | QuiltNet-B-16-PMB |
| --- | ---: | ---: | ---: | ---: |
| BACH | 400 | 80.17 | 77.37 | 51.44 |
| Chaoyang | 2,139 | 52.93 | 59.37 | 42.27 |
| Osteosarcoma | 1,100 | 46.40 | 51.33 | 66.46 |
| CRC-VAL-HE-7K | 7,180 | 79.25 | 79.66 | 50.77 |
| Kather-2016 | 5,000 | 42.00 | 43.12 | 41.43 |
| MHIST-test | 977 | 52.32 | 35.63 | 52.22 |

### Bidirectional retrieval

Each cell reports Hit@10 / Hit@50 (%). The PubMed subset contains 3,309 pairs and Books contains 4,267 pairs. Sample-level overlap with pretraining data has not been audited.

| Dataset | Direction | UNI baseline | KSVLP | QuiltNet-B-16-PMB |
| --- | --- | ---: | ---: | ---: |
| ARCH PubMed | text → image | 18.34 / 37.53 | 15.74 / 34.72 | 51.07 / 79.78 |
| ARCH PubMed | image → text | 17.29 / 36.26 | 14.93 / 33.30 | 52.70 / 78.88 |
| ARCH Books | text → image | 28.43 / 56.62 | 23.67 / 49.80 | 25.80 / 49.21 |
| ARCH Books | image → text | 28.45 / 56.74 | 23.88 / 51.51 | 25.76 / 49.78 |



## Acknowledgments

We thank the developers of [KEEP](https://github.com/MAGIC-AI4Med/KEEP) and its upstream projects [MI-Zero](https://github.com/mahmoodlab/MI-Zero), [CLAM](https://github.com/mahmoodlab/CLAM) and [OpenCLIP](https://github.com/mlfoundations/open_clip), as well as all researchers whose work has advanced computational pathology, vision–language learning and related fields.

## Citation
ZHIHAO KANG, Jing Chen. A Knowledge-enhanced Self-distillation Visual-language Pre-trained Foundation Model for Pathology, 14 December 2026, PREPRINT (Version 1) available at Research Square [https://doi.org/10.21203/rs.3.rs-12055734/v1]
