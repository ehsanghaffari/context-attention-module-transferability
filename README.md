# Context and attention module transferability in crack segmentation

Controlled comparison of eight configurations in U-Net (ResNet-34) and SegFormer-B1, using Crack500, DeepCrack and GAPs384 with three seeds. The benchmark comprises 144 training runs and 432 test evaluations.

## Setup

Install Python 3.12 and a compatible CUDA-enabled PyTorch/torchvision build separately, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

The experiments used Python 3.12.10, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128 and segmentation-models-pytorch 0.5.0. A CUDA GPU, sufficient checkpoint storage and access to ImageNet-pretrained encoder weights are required.

Obtain the three datasets separately. Copy `benchmark_config.json` to `benchmark_config.local.json` and set the three dataset directories and output directory in the copy. Relative data and output paths are resolved from the repository directory. Absolute local paths are also supported; the local configuration is ignored by Git. Keep the dataset-relative filenames specified in `manifests/`. The three CSVs preserve the experimental partitions, parent identifiers and file hashes.

## Run

```bash
python campaign.py all --config benchmark_config.local.json
```

This trains the 144 models, selects configurations and thresholds using source validation only, evaluates each model on all three test sets, and generates statistical summaries and figures. Dataset contents are checked against the supplied manifests before training or testing. Completed runs and target evaluations are reused when the same command is relaunched. Keep inputs and code unchanged while a campaign runs. On Windows, `RUN_ALL.cmd --config benchmark_config.local.json` runs the same sequence.

Individual stages:

```bash
python campaign.py train --config benchmark_config.local.json
python campaign.py test --config benchmark_config.local.json
python campaign.py analyze --config benchmark_config.local.json
python campaign.py status --config benchmark_config.local.json
```

Outputs are written to `outputs/campaigns/<campaign_id>/` by default. Omit `--config` to use the default relative paths. Run all stages with the same configuration and software environment. The public launcher generates its own campaign identifier for new reproductions; it is not a byte-identical copy of the original execution launcher. The model implementations, numerical training/evaluation settings and original partition manifests are retained. GPU and software differences may affect numerical repeatability. No datasets, checkpoints or precomputed results are included.

## Paper summaries and figures

After the campaign analysis completes, regenerate the descriptive summaries, selection baselines, seed-ranking correlations, sensitivity comparison and five figures:

```bash
python make_paper_tables.py --analysis outputs/campaigns/<campaign_id>/analysis --output paper_outputs
```

The script reads the campaign analysis CSVs. No supplementary tables are required. The primary bootstrap analysis remains in `analyze_results.py`.

## License

The repository software is licensed under the MIT License. The original datasets and pretrained weights retain their respective licenses and are not redistributed here.
