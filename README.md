[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jpvlinhares/hdac-selectivity-models/blob/main/HDAC_external_validation.ipynb)

# HDAC class I / class IIa selectivity models

Models that predict whether a small molecule is more potent on **class I** HDACs
(HDAC1) or **class IIa** HDACs (HDAC4 and HDAC7), trained on public IC50 data
from ChEMBL and PubChem.

**Click the badge above.** Paste your SMILES, run three cells, read the table.
That is the whole thing.

Your SMILES stay with you. Nothing is sent back to us.

---

## What you get, per compound

| Column | Meaning |
|---|---|
| `HDAC1 IC50` | predicted potency against HDAC1 (class I), in nM |
| `class IIa IC50` | predicted potency against class IIa (HDAC4 and HDAC7 pooled) |
| `selectivity` | how many times more potent on one side than the other |
| `favours` | which side, or `neither` when within ten-fold |
| `in training` | whether this exact compound is already in our training data |
| `similarity` | Tanimoto to the nearest compound we did train on |
| `in domain` | `NO` means similarity below 0.35: the models are extrapolating |

Example output:

```
            compound  HDAC1 IC50 (nM)  class IIa IC50 (nM)  selectivity          favours  in training  similarity  in domain
 hydroxamate-example             49.2                3,162          12x  HDAC1 (class I)          yes       1.000        yes
aminoanilide-example              433               19,150         185x  HDAC1 (class I)          yes       1.000        yes
        tfmo-example            8,194                2,674          43x        class IIa           no       0.653        yes
```

The last three columns exist so you can tell which predictions to believe. A
compound marked `in training` **yes** is no test of anything — the models have
already seen it. A compound marked `in domain` **NO** is unlike anything they
were trained on, and its prediction is a guess.

A full `predictions.csv` is written alongside, with the per-isoform HDAC4 and
HDAC7 predictions, the underlying pIC50 values, and the novelty flags.

### Two things worth knowing about the numbers

**Selectivity comes from its own model.** It is predicted directly from the
structure by a model trained on the *difference* between the two potencies,
because that tested better than subtracting two separate predictions. So the
`selectivity` column will **not** equal the ratio of the two IC50 columns.
Both are kept in `predictions.csv`, as `fold_selectivity` and
`fold_from_IC50s`. When they disagree badly, the prediction is shaky.

**These are ranks, not measurements.** The selectivity ratio is uncertain to
roughly eight-fold either way. Use it to order compounds, not to quote a number.

---

## Performance on chemistry the models have not seen

Scaffold-grouped cross-validation, so whole chemical series were held out rather
than random rows:

| Model | n | RMSE (log units) | R² | Spearman ρ |
|---|---|---|---|---|
| HDAC1 | 10,026 | 0.747 | 0.614 | 0.784 |
| HDAC4 | 1,554 | 0.821 | 0.539 | 0.745 |
| HDAC7 | 592 | 0.756 | 0.484 | 0.714 |
| class IIa (pooled) | 1,691 | 0.799 | 0.551 | 0.752 |
| **selectivity** | **959** | **0.907** | **0.656** | **0.797** |

The selectivity model gets the direction right for **96.8%** of compounds that
have a real (>10-fold) difference.

---

## The input

One SMILES per line, with an optional name after a space:

```
O=C(NO)CCCCCCC(=O)Nc1ccccc1                 my-compound-1
Nc1ccccc1NC(=O)c1ccc(CNC(=O)OCc2ccccc2)cc1  my-compound-2
```

Paste that straight into the notebook. For hundreds of compounds, leave the box
empty and set `INPUT_FILE` to a `.csv`, `.tsv`, `.smi` or `.txt` uploaded to the
Colab file pane; column names are detected automatically and every column chosen
is printed.

SMILES that cannot be parsed are reported and skipped, not silently dropped.
Salts and charge states are stripped before anything else, the same way the
training set was built.

See [`example/template_input.csv`](example/template_input.csv).

---

## Running it on your own machine

If your compounds cannot go to Google's servers:

```bash
git clone --depth 1 https://github.com/jpvlinhares/hdac-selectivity-models.git
```

```bash
cd hdac-selectivity-models && conda create -n hdac-eval -c conda-forge python=3.11 rdkit xgboost numpy pandas scipy matplotlib jupyterlab
```

```bash
conda activate hdac-eval && jupyter lab HDAC_external_validation.ipynb
```

The notebook detects that it is already inside the repository and skips the
clone step.

---

## Limitations

- **HDAC4 and HDAC7 are pooled** and cannot be told apart. On 391 public
  compounds measured against both, the two correlate at 0.89 and not one is even
  100-fold selective between them, so a model separating them could not be
  validated.
- **Class IIa assays need a trifluoroacetyl-lysine substrate**, such as
  Boc-Lys(TFA)-AMC. These enzymes have almost no activity on standard
  acetyl-lysine substrates, and nearly all the class IIa training data uses a
  TFA substrate. Potencies measured any other way are not comparable to these
  predictions.
- Training data mixes biochemical and cell-based assays, and mixes laboratories.
  About a fifth of the HDAC1 values are cell-based.
- The models rank; they do not measure.
- Compounds far from the training chemistry are extrapolation, and the table
  flags them.

---

## What is in this repository

| Path | Contents |
|---|---|
| `HDAC_external_validation.ipynb` | The notebook. Start here. |
| `models/*.ubj` | Five XGBoost models in XGBoost's portable format |
| `models/impute_medians.npz` | Median values used to fill missing descriptors |
| `models/training_identities.csv` | InChIKeys of the 10,686 training compounds |
| `models/training_fingerprints.npz` | Training fingerprints, for the similarity check |
| `hdac_eval/` | Scoring code, and the exact feature code the models were trained with |
| `manifest.json` | Model provenance and held-out performance |
| `checksums.json` | SHA-256 prefixes, so a truncated download is caught |
| `example/template_input.csv` | A small input file in the expected format |

Nothing here is a pickle and nothing imports scikit-learn, so your library
versions do not need to match ours. The models are stored in XGBoost's UBJSON
format, which is portable across versions by design.

`hdac_eval` also contains code to score the predictions against measured values,
with overlap handling and bootstrap confidence intervals. The notebook does not
use it — if you have measurements and want that comparison, send the numbers and
we will run it.

---

## Data provenance

Training data was taken from **ChEMBL** and **PubChem**.

ChEMBL data is released under CC BY-SA 3.0. PubChem data is in the public
domain. Anyone reusing these models should check how the ChEMBL licence applies
to their situation; no licence is asserted here over the underlying
measurements.
