# 2.5 CNN: Leveraging 2D CNNs to Pretrain 3D Models in Low-Data Regimes for COVID-19 Diagnosis

*Electronics* 14(13):2571, 2025 · [Paper](https://doi.org/10.3390/electronics14132571)

2.5 CNN is a two-stage pipeline for volumetric CT classification when 3D labels are scarce. Stage 1 trains a 2D CNN on individual CT slices, which expands the effective training set. Stage 2 freezes that backbone and fits a lightweight 3D head over stacked slice embeddings, recovering the volumetric context that pure 2D methods discard. On MosMed (1130 chest CT scans, 5-class severity) it reaches 94.73 % weighted and 95.35 % unweighted accuracy, surpassing both purely 2D and purely 3D pipelines trained on the same data.

## Install

```bash
git clone https://github.com/arnavgarg233/2.5CNN.git
cd 2.5CNN
conda create -n 25cnn python=3.10 -y && conda activate 25cnn
# install PyTorch for your CUDA / MPS / CPU build, then:
pip install -r requirements.txt
```

Tested with Python 3.10+, PyTorch ≥ 2.0, MONAI ≥ 1.2. A GPU is recommended for the 3D stage.

## Reproduce

```bash
python src/launch.py --config Configs/config.yaml        # 5-class severity (default)
python src/launch.py --config Configs/1v3.yaml           # CT-1 vs CT-3 binary
python src/evaluate.py --config Configs/config.yaml --checkpoint outputs/checkpoints/best.pt
```

Batch sweeps (the ablation tables in the paper) run through the GPU scheduler:

```bash
cd multiplexer && python config_generator.py && python scheduler.py
```

## Data

[MosMed](https://mosmed.ai/en/datasets/covid19_1110) volumes are converted into per-slice `.npy` arrays under `data/{train,val}/class_{0..4}` (CT-0 normal to CT-4 critical):

```bash
python Scripts/store_data_in_files.py --src /path/to/MosMed --dst data/
python Scripts/store_slices.py        --src data/ --dst data_slices/
```

Class imbalance is handled by `Data/weighted_sampler.py` and weighted cross-entropy. Splits are subject-level to prevent patient leakage.

## Repository layout

```
Configs/      YAML training configs, one per task / split
Data/         dataloaders, augmentations, weighted sampler
Models/       models2d.py (stage 1), models3d.py (baseline), models_half.py (2.5D)
Scripts/      volume to slice conversion, visualization, analysis
Utils/        helpers, timing, system checks
multiplexer/  GPU job scheduler for sweeps
src/          launch.py, evaluate.py
```

## Citation

```bibtex
@Article{electronics14132571,
  AUTHOR  = {Garg, Arnav and Garg, Aksh and Duncan, Dominique},
  TITLE   = {2.5 CNN: Leveraging 2D CNNs to Pretrain 3D Models in Low-Data Regimes for COVID-19 Diagnosis},
  JOURNAL = {Electronics},
  VOLUME  = {14},
  YEAR    = {2025},
  NUMBER  = {13},
  ARTICLE-NUMBER = {2571},
  DOI     = {10.3390/electronics14132571}
}
```

## License

MIT, see [LICENSE](LICENSE). The article is open access under CC BY 4.0.
