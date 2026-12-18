[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jpvlinhares/hdac-selectivity-models/blob/main/HDAC_external_validation.ipynb)

# HDAC class I / class IIa selectivity models

Machine-learning models that predict whether a small molecule is selective for
**class I** HDACs (HDAC1) or **class IIa** HDACs (HDAC4 and HDAC7), trained on
public IC50 data from ChEMBL and PubChem.

This repository exists so that anyone can test the models on their own
measurements. **Click the badge above** — the notebook opens in Google Colab,
fetches the models itself, and walks you through it. You only supply a CSV.

Your SMILES stay with you. Nothing is sent back to us.

---

## What the models predict

| Column | Meaning |
|---|---|
| `IC50_HDAC1_nM` | predicted IC50 against HDAC1 (class I), in nM |
| `IC50_classIIa_nM` | predicted IC50 against class IIa (HDAC4 and HDAC7 pooled) |
| `fold_selectivity` | how many times more potent on one side than the other |
| `selective_for` | which side that is, or `neither` when within ten-fold |

**Selectivity is the point of the project.** A compound reported as 100x
`selective_for` class IIa is a hundred times more potent on HDAC4/HDAC7 than on
HDAC1.

The output also keeps the `predicted_*` columns in pIC50 — the log scale the
models actually work on, and what any further analysis will want. The two are
the same numbers: pIC50 = 9 − log10(IC50 in nM).

Treat these as an ordering, not as measurements. The selectivity ratio is
uncertain to roughly eight-fold either way.

HDAC4 and HDAC7 are pooled deliberately. On 391 public compounds measured against
both, the two correlate at 0.89, and not one is even 100-fold selective between
them. A model claiming to separate them could not be validated, so none is offered.

### Performance on chemistry the models have not seen

Scaffold-grouped cross-validation — whole chemical series held out, not random
rows:

| Model | n | RMSE | R² | Spearman ρ |
|---|---|---|---|---|
| HDAC1 | 10,026 | 0.747 | 0.614 | 0.784 |
| HDAC4 | 1,554 | 0.821 | 0.539 | 0.745 |
| HDAC7 | 592 | 0.756 | 0.484 | 0.714 |
| class IIa (pooled) | 1,691 | 0.799 | 0.551 | 0.752 |
| **window** | **959** | **0.907** | **0.656** | **0.797** |

The window model also gets the **direction right 96.8%** of the time on compounds
with a real (>10-fold) window.

---

## Running it

### Google Colab

Click the badge at the top. Then:

1. Run the setup cell — it installs rdkit and xgboost and clones this repository.
2. Upload your CSV when prompted.
3. Edit the one config cell to match your column names.
4. Run the rest.

Colab runs on Google's servers, so your SMILES are uploaded there. If that is a
problem, use the local route — the notebook is identical.

### Locally

```bash
git clone --depth 1 https://github.com/jpvlinhares/hdac-selectivity-models.git
```

```bash
cd hdac-selectivity-models && conda create -n hdac-eval -c conda-forge python=3.11 rdkit xgboost numpy pandas scipy matplotlib jupyterlab
```

```bash
conda activate hdac-eval && jupyter lab HDAC_external_validation.ipynb
```

Put your CSV in the cloned folder. The notebook detects that it is already inside
the repository and skips the clone.

---

## The input: paste your SMILES

Nothing to upload. Paste your SMILES straight into a cell in the notebook,
one per line, with an optional name after a space:

```
O=C(NO)CCCCCCC(=O)Nc1ccccc1                 my-compound-1
Nc1ccccc1NC(=O)c1ccc(CNC(=O)OCc2ccccc2)cc1  my-compound-2
```

### Two modes, chosen automatically

**SMILES only → it predicts.** Every compound gets a predicted window, a
call (class I-selective, class IIa-selective or non-selective), and a flag if we
had already trained on it. Nothing is scored, because there is nothing to score
against.

**Add your measurements → it also scores itself.** Paste a comma-separated table
with a header line instead of a plain list:

```
smiles,name,HDAC1 IC50 (uM),HDAC7 IC50 (uM)
O=C(NO)CCCCCCC(=O)Nc1ccccc1,my-compound-1,0.056,3.2
Cc1ccc(cc1)S(=O)(=O)N,my-compound-2,>50,0.41
```

Commas never appear in SMILES, so the notebook uses them to tell the two forms
apart.

- Column names and units are detected automatically, and every column chosen is
  printed, so a wrong guess is visible rather than silent.
- Units may be µM, nM or pIC50, inferred from the column name where possible.
- Censored values such as `>50` or `< 0.01` are understood. They are kept and
  counted, but left out of the correlations, because a bound cannot enter a rank
  statistic.
- SMILES that cannot be parsed are reported and skipped, not silently dropped.

Prefer a file? Leave the paste box empty and set `INPUT_FILE` instead. A `.csv`,
`.tsv`, `.smi` or `.txt` all work. See
[`example/template_input.csv`](example/template_input.csv) — the SMILES in
it are real compounds, but **the IC50 values are illustrative only**.

**Running it twice is the better experiment.** Predict from SMILES first,
then rerun with your measurements added. Predictions written before the
measurements were visible cannot have been tuned to them, and `predictions.csv`
from the first pass is your record of that.

---

## Two things that can invalidate the comparison

**1. The class IIa substrate.** HDAC4 and HDAC7 have almost no catalytic activity
on standard acetyl-lysine substrates. They need a trifluoroacetyl-lysine
substrate, such as Boc-Lys(TFA)-AMC. The training data comes overwhelmingly from
TFA-substrate assays. If your HDAC4/HDAC7 IC50 values came from an acetyl-lysine
assay, your compounds will look uniformly inactive for reasons unrelated to these
models.

**2. Biochemical or cell-based.** The training data mixes both — roughly a fifth
of the HDAC1 values are cell-based. A purely cell-based set is also measuring
permeability and efflux, and will agree less well.

---

## How to read the output

**Read the `strictly_novel` row**, which the notebook marks with a `*`.

Your compounds are sorted into three groups:

- **already in our training data** — matched by standard InChIKey after
  standardisation, so salts, charge states and stereoisomers are correctly
  recognised rather than counted as new.
- **close analogues** — a different structure, but within Tanimoto 0.90 of a
  training compound. Novel by InChIKey, yet they tell the model nothing. A
  compound differing by a single CH₂ scores 1.000 here: ECFP4 cannot tell it from
  the original, so neither can the model.
- **strictly novel** — neither of the above. These carry the result.

`in_domain_only` keeps compounds chemically close to the training set (Tanimoto ≥
0.35 on ECFP4). Outside that, the models are extrapolating.

Quote the interval, not the point estimate. Below about 30 strictly novel
compounds the interval is wide enough that a point estimate on its own misleads.
Groups of fewer than five compounds are not scored at all.

**What would be a good result.** We would not expect to reproduce ρ 0.797 on
another lab's assay. Rank agreement of roughly 0.5–0.7 on strictly novel
compounds, with the direction mostly right, would mean the models are usable for
triage. Much below that, and the honest conclusion is that they do not transfer to
your chemistry — worth knowing before anyone commits to synthesis.

---

## What the notebook writes

- `results.json` — summary statistics only, **no SMILES**
- `window_external.png`, `targets_external.png` — plots, **no compound identities**
- `predictions.csv` — per-compound predictions, plus the `strictly_novel`,
  `near_duplicate` and `nearest_training_tanimoto` columns; **this one does
  contain your SMILES**

The first three are safe to share without disclosing chemistry.

---

## What is in this repository

| Path | Contents |
|---|---|
| `HDAC_external_validation.ipynb` | The notebook. Start here. |
| `models/*.ubj` | Five XGBoost models in XGBoost's portable format |
| `models/impute_medians.npz` | Median values used to fill missing descriptors |
| `models/training_identities.csv` | InChIKeys of the 10,686 training compounds, for the overlap check |
| `models/training_fingerprints.npz` | Training fingerprints, for the applicability-domain check |
| `hdac_eval/` | Scoring code, and the exact feature code the models were trained with |
| `manifest.json` | Model provenance and held-out performance |
| `checksums.json` | SHA-256 prefixes, so a truncated download is caught |
| `example/template_input.csv` | A tiny input file in the expected format |

Nothing here is a pickle and nothing imports scikit-learn, so your library
versions do not need to match ours. The models are stored in XGBoost's UBJSON
format, which is portable across versions by design.

---

## Known limitations

- HDAC4 and HDAC7 are pooled and cannot be told apart.
- Training data mixes assay formats and laboratories.
- The models rank; they do not measure. Treat a predicted pIC50 as a sorting key,
  not a number to quote.
- The window carries about 0.9 log units of uncertainty.
- Compounds far from the training chemistry are extrapolation, and the notebook
  flags them.

---

## Data provenance

Training data was taken from **ChEMBL** and **PubChem**.

ChEMBL data is released under CC BY-SA 3.0. PubChem data is in the public domain.
Anyone reusing these models should check how the ChEMBL licence applies to their
situation; no licence is asserted here over the underlying measurements.
