# ParkinsonAiResearch

Run these commands from the repository root.

| Task | Folder | Example command |
| --- | --- | --- |
| Train a baseline or a metric-learning experiment | `training/` | `python -m training.baseline --fold-id 1` |
| Evaluate checkpoints, select KNN settings, or pool validation results | `evaluation/` | `python -m evaluation.aggregate_validation --help` |
| Audit inputs, build folds, or validate the dataset | `data/` | `python -m data.validate_data` |
| Package code or datasets for Colab | `scripts/` | `python -m scripts.prepare_colab_code` |

Model definitions live in `model/`, configuration in `config/`, and reusable
helpers in `utils/`. The root-level baseline and dataset validation commands
also support the notebooks and research guides that call them.

### Training commands

| Experiment | One fold | Development fold range |
| --- | --- | --- |
| WideResNet baseline | `python -m training.baseline --help` | `python -m training.baseline folds --help` |
| OSM + KNN | `python -m training.train_osm_knn --help` | `python -m training.train_osm_knn folds --help` |
| CV04 contrastive + KNN | `python -m training.metric_knn contrastive --help` | `python -m training.metric_knn contrastive folds --help` |
| CV07 triplet + KNN | `python -m training.metric_knn triplet --help` | `python -m training.metric_knn triplet folds --help` |

Fold ranges default to the 25 development folds. Use `--fold-start` and
`--fold-end` to choose a subset. Find the OSM and GMML hyperparameter defaults
in [`config/experiments.py`](config/experiments.py).

WideResNet + CE / focal: [thesis comparison, implementation audit and run commands](README/WIDERESNET_BASELINES.md).
The complete [baseline notebook](notebooks/01_wideresnet50_2.ipynb) calls the same training scripts.
For focal-loss tuning, open the [gamma-1 notebook](notebooks/WideResNet_Focal_Gamma1_Colab.ipynb) in VS Code and select a Colab GPU kernel. Its compact checkpoints and reports stay on the Colab VM disk.
The [lower classifier learning rate notebook](notebooks/WideResNet_Focal_HeadLR3e-4_Colab.ipynb) tests a head learning rate of `3e-4` with gamma 2 and reports pooled metrics for every epoch.
The [gamma-2 epoch-15 Drive notebook](notebooks/WideResNet_Focal_Gamma2_Epoch15_Drive_Colab.ipynb) rebuilds all 25 color-spiral backbones and saves about 6.7 GB of verified weights to a new Drive run folder.
The [no-time spiral notebook](notebooks/WideResNet_NoTime_FromDrive_Colab.ipynb) trains the gamma-2 recipe on PNGs re-rendered from the original TXT traces. It reads `parkinson_no_time_spirals.zip` from My Drive and saves checkpoints on the Colab VM under `/content/ParkinsonNoTime`.

CV04: [thesis-guided contrastive learning + KNN](README/CV04_CONTRASTIVE_KNN.md),
including [the VS Code + Colab GPU notebook](notebooks/CV04_VSCode_ColabDisk_Recovery.ipynb), fold experiments,
development selection, frozen checkpoints, participant reports and unlabeled inference.
The [epoch-15 CV04 notebook](notebooks/WideResNet_Focal_Epoch15_Contrastive_KNN_Colab.ipynb) uses the original color spirals and the saved focal WideResNet weights on Drive. See the [epoch-15 run instructions](README/CV04_CONTRASTIVE_KNN.md#run-cv04-with-the-saved-epoch-15-weights).

CV07: [thesis-guided Triplet + KNN](README/CV07_TRIPLET_KNN.md),
including [the Colab notebook](notebooks/03_triplet_knn.ipynb), training/resume,
fold and margin experiments, development selection and unlabeled prediction.

The [OSM + KNN Colab notebook](notebooks/04_OSM_Training_Local.ipynb) includes its training code, loads the epoch-15 focal WideResNet checkpoints from Drive, and saves OSM checkpoints on the Colab VM. After changing the training code, refresh the notebook with `python -m scripts.prepare_colab_code --embed-osm-notebook`.

Thesis-oriented affine Deep-RBF: [architecture, thesis-fidelity limits and file map](README/DEEP_RBF_THESIS_ALIGNMENT_FA.md).
The implementation is organized like the other project components:
`training/deep_rbf.py`, `evaluation/deep_rbf.py`, `model/rbf.py`,
`data/rbf_augmentation.py`, and the shared `utils/rbf_*.py` modules.
Root-level `train_deep_rbf.py`, `eval_deep_rbf.py` and related commands are
thin compatibility wrappers for existing notebooks.

Metric learning (CV04/CV07) is a separate experiment, implemented in
`training/representation.py` and `evaluation/representation.py`; it is not the
Deep-RBF branch. The older [B4 metric/RBF handoff](README/ReadMEArya2.md) and
[metric-learning guide](README/METRIC_LEARNING_AND_RBF.md) are historical
documentation for the earlier learned-centre comparator.

Current input pipeline: [preprocessing and data loading](README/ReadMEArya1.md).

Arya's implementation handoff: [ReadMEArya1](README/ReadMEArya1.md), alongside the teammate's READMEs.

It preserves the complete spiral image, pads to 224 × 224, normalizes RGB channels, and loads only eligible images for the requested workbook fold. Start with a model-free input check:

```bash
source .venv/bin/activate
python -m utils.check_inputs --fold-id 1
python -m data.validate_data
python -m pytest -q
```

Preprocessing and loading live in `data/dataloader.py`, with settings in `config/data_config.py` and review utilities in `utils/`, following the supplied project layout.

See the preprocessing handoff for environment setup, data preparation requirements, sample/batch contracts, review outputs and known limitations. The [A-phase handoff](README/MOJI2.md) documents the original label/fold work; its descriptions of unfinished preprocessing are superseded by the preprocessing handoff. [MOJI1](README/MOJI1.MD) describes the historical random-split version.
