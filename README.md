# NicheEnergy

NicheEnergy is a disentanglement-based self-supervised framework for identifying spatial niches. It learns intrinsic and niche states within a variational autoencoder using disentangled representation learning and state-modulated Dirichlet energy. NicheEnergy provides label-free niche identification across tissues and modalities and is implemented with scvi-tools and PyTorch.

![NicheEnergy overview](https://raw.githubusercontent.com/ZzzsHuqiaAao/NicheEnergy/main/fig1_github.png)

## System requirements
### OS and hardware requirements
The tutorial uses an NVIDIA GPU (~2 GB GPU memory) and has been validated on Linux x86_64 with Python 3.10.14 and PyTorch 2.5.1. CPU execution is also supported for smaller datasets and testing.

### Dependencies
See [setup.cfg](https://github.com/ZzzsHuqiaAao/NicheEnergy/blob/main/setup.cfg) for package dependencies and [config.txt](https://github.com/ZzzsHuqiaAao/NicheEnergy/blob/main/config.txt) for the pinned package versions.

## Installation

NicheEnergy requires Python 3.10. Typical installation takes ~2–3 minutes in a clean Python 3.10 environment:

```bash
pip install nicheenergy
```

See the [installation guide](https://github.com/ZzzsHuqiaAao/NicheEnergy/blob/main/nicheenergy/INSTALL.md) for GPU setup and installation from source. The [MERFISH tutorial](https://github.com/ZzzsHuqiaAao/NicheEnergy/blob/main/nicheenergy/INSTALL.md#merfish-tutorial-dependencies) also uses `umap-learn` and `matplotlib`.

## Documentation
The [MERFISH tutorial](https://github.com/ZzzsHuqiaAao/NicheEnergy/blob/main/NicheEnergy_tutorial_MERFISH.ipynb) demonstrates end-to-end training, intrinsic (`z`) and niche (`s`) UMAP projections colored by cell type, reference cortical layers and batch, spatial niche identification, state-modulated Dirichlet energy mapping, and result export (~1 minute for 100 epochs on a single NVIDIA GPU for 11,059 cells and 4,000 genes). Study benchmarks and biological analyses are available in the companion [NicheEnergy_reproducibility](https://github.com/ZzzsHuqiaAao/NicheEnergy_reproducibility) repository.

## Usage

1. Download the three [human MERFISH MTG section `.h5ad` files](https://drive.google.com/drive/folders/1jeAZge-0wJ1gkHEKC4P6PIalumn2A68p?usp=sharing) (`H18.06.006.MTG.4000.expand.rep1.h5ad`, `rep2.h5ad`, and `rep3.h5ad`) into `~/nicheenergy_work/inputs/mtg_merfish/` (or set `NICHEENERGY_MTG_DATA` to your download directory).
2. Run [Getting Started with NicheEnergy](https://github.com/ZzzsHuqiaAao/NicheEnergy/blob/main/NicheEnergy_tutorial_MERFISH.ipynb) directly—the tutorial loads either the three downloaded `.h5ad` files directly or the prepared `~/nicheenergy_work/prepared/MTG` directory (`input.h5ad` and `obs.csv.gz`) produced by `python -m model.benchmarking.prepare --dataset MTG --data-root ~/nicheenergy_work/inputs --output ~/nicheenergy_work/prepared` in [NicheEnergy_reproducibility](https://github.com/ZzzsHuqiaAao/NicheEnergy_reproducibility/blob/main/benchmarking/nicheenergy_baseline_mtg.ipynb).

## Contact

Please feel free to [contact us](https://github.com/ZzzsHuqiaAao/NicheEnergy/issues) if you have any questions or need assistance.
