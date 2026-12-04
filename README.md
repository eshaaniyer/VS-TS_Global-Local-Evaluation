Analysis code for:

**Dopamine in the ventral and tail of striatum supports global and local evaluation in reward-threat conflict**
Isobel Green\*, Eshaan S. Iyer\*, Audrey Kang, Naoshige Uchida, Mitsuko Watabe-Uchida (\*equal contribution)

Each notebook reproduces the analyses and statistics of one figure, from behavioral tracking (DeepLabCut) and fiber photometry recordings of dopamine axons in ventral striatum (VS) and tail of striatum (TS) during foraging under threat.

## Contents

| File | Purpose |
|---|---|
| `Figure1.ipynb` – `Figure6.ipynb` | Main figures 1–6 |
| `SupplementaryFigure2.ipynb`, `3`, `4`, `5`, `6`, `8`, `9`, `11`, `12-13` | Supplementary figures S2–S6, S8, S9, S11–S13 |
| `HelperFunctions.py` | Loading, synchronizing and aligning behavior, video and photometry data |
| `CosineKernelRegression.py` | Raised-cosine kernel regression used to remove event-locked responses |
| `dlc_monster.py`, `dlc_monster_mat.py` | Readers for DeepLabCut tracks and session event files |
| `Lesion_Extent_3Sites.csv` | Histological ablation extent scores per animal |

`SupplementaryFigure9.ipynb` and `SupplementaryFigure12-13.ipynb` run the same models as `Figure4.ipynb` and `Figure6.ipynb`; these models include both no-monster and monster sessions.

Figure 7 is a schematic and Figure S1 is histology. Figures S7 and S10 plot the processed data and do not have a notebook here.

## Data

Behavioral and neural recording data are available on Dryad: https://doi.org/10.5061/dryad.tqjq2bwg1

The TS dopamine ablation analysis (Figure S4) uses a previously published dataset: https://datadryad.org/dataset/doi:10.5061/dryad.w6m905qzv

## Requirements

- Python 3.12 or later with `numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn`, `h5py`, `opencv-python`, `imageio`, `rpy2`
- R with `lme4`, `lmerTest`, `emmeans`, `performance`, `car`, `survival`, `coxme`, `ggplot2` (statistical models are run from the notebooks through `rpy2`)

## Usage

1. Download the data from Dryad.
2. Clone this repository and keep the `.py` files in the same folder as the notebooks.
3. Edit the data paths at the top of each notebook (and `Folder_Root` in `HelperFunctions.py`) to point to your copy of the data.
4. Run the notebook for the figure of interest from top to bottom.

## Contact

Mitsuko Watabe-Uchida (lead contact): mitsuko@mcb.harvard.edu
Eshaan S. Iyer: eshaanIyer@fas.harvard.edu
