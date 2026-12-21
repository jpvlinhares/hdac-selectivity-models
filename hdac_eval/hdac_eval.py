"""External validation of the HDAC class I / class IIa models.

Runs anywhere rdkit, xgboost, numpy, pandas, scipy and matplotlib are
available: Google Colab, or a local environment. Nothing here imports
scikit-learn or unpickles anything, so it does not care what versions the
host has.

The three things this module insists on, because they are how external
validations usually go wrong:

1. **Overlap.** Compounds already in our training data are identified by
   standard InChIKey and scored separately. The novel-only number is the
   real result; the all-compounds number is not.
2. **Uncertainty.** Every statistic carries a bootstrap 95% interval and
   states its n. A Spearman of 0.7 on 20 compounds means very little and the
   output says so.
3. **Ranking, not measurement.** The headline metrics are Spearman and
   direction accuracy. RMSE is reported but is not the point: the window
   carries about 0.9 log units of uncertainty by construction.

Typical use (see the notebook):

    import hdac_eval as he
    pkg  = he.load_package("hdac_selectivity_eval")
    data = he.read_input("mydata.csv", smiles_col="smiles",
                         activity={"HDAC1": "h1_um", "HDAC7": "h7_um"},
                         units="uM")
    pred = he.predict(pkg, data)            # writes predictions before scoring
    res  = he.evaluate(pkg, pred)
    he.report(res)
"""

from __future__ import annotations

import io
import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from scipy.stats import spearmanr

try:
    from . import features as feat
except ImportError:  # running as a plain script / in a notebook
    import features as feat

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", category=RuntimeWarning)

TARGETS = ["HDAC1", "HDAC4", "HDAC7", "classIIa"]
CLASS_IIA = ["HDAC4", "HDAC7"]
CUT = 1.0            # log units; a "real" selectivity window
AD_MIN = 0.35        # Tanimoto to nearest training neighbour
NEAR_DUP = 0.90      # above this, a "novel" compound is the same chemistry as
                     # something we trained on. A homologue differing by one
                     # CH2 scores 1.000 here: a different InChIKey, but ECFP4
                     # cannot tell them apart and neither can the model.
N_BOOT = 2000
MIN_N = 5            # below this, a rank correlation is not worth printing
OUT_UNITS = "nM"     # unit for reported IC50s; "nM" or "uM"
PIC50_MIN, PIC50_MAX = 3.0, 12.0

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(
    radius=feat.ECFP_RADIUS, fpSize=feat.ECFP_BITS
)
_UNCHARGER = rdMolStandardize.Uncharger()


def ic50(pic50, units: str = OUT_UNITS):
    """pIC50 -> IC50. pIC50 = 9 - log10(IC50 in nM), so this inverts that."""
    nm = np.power(10.0, 9.0 - np.asarray(pic50, dtype=float))
    return nm if units == "nM" else nm / 1000.0


def fmt_ic50(value, units: str = OUT_UNITS) -> str:
    """Three significant figures, without scientific notation for normal values."""
    if value is None or not np.isfinite(value):
        return "-"
    if value >= 1e6:
        return f"{value:.3g}"
    if value >= 100:
        return f"{value:,.0f}"
    if value >= 10:
        return f"{value:.1f}"
    if value >= 1:
        return f"{value:.2f}"
    return f"{value:.3f}"


def fold(window) -> np.ndarray:
    """A window in log units is a fold-ratio. Always >= 1; direction is separate."""
    return np.power(10.0, np.abs(np.asarray(window, dtype=float)))


def fmt_fold(value) -> str:
    if value is None or not np.isfinite(value):
        return "-"
    return f"{value:,.0f}x" if value >= 10 else f"{value:.1f}x"


# --------------------------------------------------------------------------- #
# package
# --------------------------------------------------------------------------- #

@dataclass
class Package:
    path: Path
    manifest: dict
    boosters: dict = field(default_factory=dict)
    medians: dict = field(default_factory=dict)
    identities: pd.DataFrame | None = None
    fingerprints: np.ndarray | None = None


def load_package(path: str | Path) -> Package:
    path = Path(path)
    if not (path / "manifest.json").exists():
        raise FileNotFoundError(
            f"no manifest.json under {path!s}. Point this at the unzipped "
            f"hdac_selectivity_eval folder.")
    manifest = json.loads((path / "manifest.json").read_text())
    pkg = Package(path=path, manifest=manifest)

    for name, spec in manifest["models"].items():
        booster = xgb.Booster()
        booster.load_model(str(path / spec["file"]))
        pkg.boosters[name] = booster

    med = np.load(path / "models" / "impute_medians.npz")
    pkg.medians = {k: med[k] for k in med.files}
    pkg.identities = pd.read_csv(path / "models" / "training_identities.csv")
    pkg.fingerprints = np.load(
        path / "models" / "training_fingerprints.npz")["packed"]

    n = manifest["feature_spec"]["n_features"]
    print(f"loaded {len(pkg.boosters)} models, {n} features, "
          f"{len(pkg.identities)} training compounds "
          f"(built {manifest['built']})")
    return pkg


# --------------------------------------------------------------------------- #
# structures
# --------------------------------------------------------------------------- #

def standardise(smiles: str) -> tuple[str, str] | None:
    """Exactly the standardisation used to build the training set.

    Cleanup -> largest fragment -> neutralise. No tautomer canonicalisation.
    Must stay identical or the overlap check silently misses duplicates.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        mol = rdMolStandardize.Cleanup(mol)
        mol = rdMolStandardize.FragmentParent(mol)
        mol = _UNCHARGER.uncharge(mol)
    except Exception:
        return None
    if mol is None or mol.GetNumHeavyAtoms() == 0:
        return None
    key = Chem.MolToInchiKey(mol)
    if not key:
        return None
    return Chem.MolToSmiles(mol), key


_CENSOR_RE = re.compile(r"^\s*([<>]=?)?\s*([0-9]*\.?[0-9]+(?:[eE][-+]?\d+)?)\s*$")


def parse_activity(value, units: str) -> tuple[float, str]:
    """Return (pIC50, censor) where censor is '', '>' or '<'.

    Accepts plain numbers and strings such as ">10", "< 0.05", "10 uM".
    A ">" on IC50 means weaker than the bound, i.e. an UPPER bound on pIC50.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan, ""
    if isinstance(value, (int, float, np.floating)):
        rel, num = "", float(value)
    else:
        m = _CENSOR_RE.match(str(value).replace("uM", "").replace("nM", "")
                             .replace("µM", ""))
        if not m:
            return np.nan, ""
        rel = (m.group(1) or "").replace("=", "")
        num = float(m.group(2))
    if units == "pIC50":
        pic50 = num
        censor = {">": "<", "<": ">"}.get(rel, "")   # direction flips
    else:
        if num <= 0:
            return np.nan, ""
        nm = num * 1000.0 if units == "uM" else num
        pic50 = 9.0 - np.log10(nm)
        censor = {">": "<", "<": ">"}.get(rel, "")   # IC50 > x  =>  pIC50 < y
    if not np.isfinite(pic50):
        return np.nan, ""
    return pic50, censor


SMILES_HINTS = ("smiles", "canonical_smiles", "isomeric_smiles", "smi",
                "structure", "mol")
ID_HINTS = ("compound", "compound_id", "id", "name", "molecule",
            "molecule_name", "cmpd", "chembl_id", "code")
_ACT_RE = {t: re.compile(rf"hdac[\s_\-]*{t[4:]}(?!\d)", re.I)
           for t in ("HDAC1", "HDAC4", "HDAC7")}
_UNIT_RE = [(re.compile(r"\bpic50|\bpki|\bpotency_log", re.I), "pIC50"),
            (re.compile(r"\bnm\b|\(nm\)|_nm", re.I), "nM"),
            (re.compile(r"\bum\b|\(um\)|_um|µm|μm", re.I), "uM")]


def _load_table(source) -> tuple[pd.DataFrame, str]:
    """Accept a .csv/.tsv path, a .smi/.txt list, or pasted SMILES text."""
    text_block = (isinstance(source, str)
                  and ("\n" in source.strip() or not Path(source).exists())
                  and not str(source).lower().endswith((".csv", ".tsv")))
    if text_block:
        lines = [l.strip() for l in str(source).splitlines()]
        lines = [l for l in lines if l and not l.startswith("#")]
        if not lines:
            raise ValueError("no SMILES found in the pasted text")
        # A comma is never part of a SMILES string, so its presence means the
        # block is a pasted table with a header rather than a plain list.
        if "," in lines[0]:
            return pd.read_csv(io.StringIO("\n".join(lines))), "pasted table"
        rows = [l.split() for l in lines]
        return (pd.DataFrame({"smiles": [r[0] for r in rows],
                              "name": [" ".join(r[1:]) or None for r in rows]}),
                "pasted SMILES")

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    if path.suffix.lower() in (".smi", ".txt", ".ism"):
        rows = [l.split() for l in path.read_text().splitlines()
                if l.strip() and not l.startswith("#")]
        return (pd.DataFrame({"smiles": [r[0] for r in rows],
                              "name": [" ".join(r[1:]) or None for r in rows]}),
                str(path))
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    return pd.read_csv(path, sep=sep), str(path)


def _pick(columns, hints) -> str | None:
    lower = {c.lower().strip(): c for c in columns}
    for h in hints:
        if h in lower:
            return lower[h]
    for c in columns:                      # substring fallback
        if any(h in c.lower() for h in hints):
            return c
    return None


def read_input(source, smiles_col: str | None = None,
               activity: dict[str, str] | None = None,
               units: str = "uM", id_col: str | None = None) -> pd.DataFrame:
    """Read structures, and measurements if there are any.

    `source` may be a .csv/.tsv file, a .smi/.txt list, or a block of pasted
    SMILES text. Only structures are required: with no measurement columns the
    notebook simply predicts, which is also the cleaner experiment, since
    predictions made before the measurements are revealed cannot be tuned to
    them.

    Everything except `source` is optional and auto-detected from column
    names. Each decision is printed, so a wrong guess is visible rather than
    silent.
    """
    if units not in {"uM", "nM", "pIC50"}:
        raise ValueError('units must be "uM", "nM" or "pIC50"')
    src, origin = _load_table(source)
    if len(src.columns) == 1:
        smiles_col = smiles_col or src.columns[0]

    if smiles_col is None:
        smiles_col = _pick(src.columns, SMILES_HINTS)
        if smiles_col is None:
            raise ValueError(
                f"could not find a SMILES column in {list(src.columns)}. "
                f"Pass smiles_col='yourcolumn'.")
        print(f"  SMILES:     '{smiles_col}'")
    if smiles_col not in src.columns:
        raise ValueError(f"no column {smiles_col!r}. Found: {list(src.columns)}")

    if id_col is None:
        id_col = _pick([c for c in src.columns if c != smiles_col], ID_HINTS)
        if id_col:
            print(f"  names:      '{id_col}'")

    if activity is None:
        activity = {}
        for target, rx in _ACT_RE.items():
            hits = [c for c in src.columns if rx.search(c) and c != smiles_col]
            if len(hits) == 1:
                activity[target] = hits[0]
            elif len(hits) > 1:
                print(f"  note: several columns look like {target} ({hits}); "
                      f"pass activity={{'{target}': '...'}} to choose")
        if activity:
            for t, c in activity.items():
                print(f"  {t + ':':<11} '{c}'")

    out = pd.DataFrame()
    fallback = [f"cmpd_{i+1}" for i in range(len(src))]
    if id_col:
        ids = src[id_col]
        # a blank cell in the id column must not become the string "nan"
        out["input_id"] = [fallback[i] if pd.isna(v) or not str(v).strip()
                           else str(v) for i, v in enumerate(ids)]
    else:
        out["input_id"] = fallback
    out["input_smiles"] = src[smiles_col].astype(str)

    for target, col in activity.items():
        if target not in TARGETS:
            raise ValueError(f"unknown target {target!r}; use {TARGETS}")
        if col not in src.columns:
            raise ValueError(f"no column {col!r} for {target}")
        u = units
        for rx, guess in _UNIT_RE:
            if rx.search(col):
                u = guess
                break
        if u != units:
            print(f"  read {target} as {u} (from the column name)")
        parsed = [parse_activity(v, u) for v in src[col]]
        out[f"measured_{target}"] = [p for p, _ in parsed]
        out[f"censor_{target}"] = [c for _, c in parsed]

    std = [standardise(s) for s in out.input_smiles]
    out["smiles_std"] = [s[0] if s else None for s in std]
    out["inchikey"] = [s[1] if s else None for s in std]

    bad = out.inchikey.isna()
    if bad.any():
        print(f"  {int(bad.sum())} SMILES could not be parsed and are "
              f"dropped: {list(out.loc[bad, 'input_id'][:5])}"
              f"{' ...' if bad.sum() > 5 else ''}")
        out = out[~bad].reset_index(drop=True)
    if out.empty:
        raise ValueError("no usable SMILES were read")

    present = [t for t in CLASS_IIA if f"measured_{t}" in out.columns]
    if present and "measured_classIIa" not in out.columns:
        out["measured_classIIa"] = out[[f"measured_{t}" for t in present]].mean(
            axis=1, skipna=True)
        out["censor_classIIa"] = [
            ";".join(sorted({c for c in row if c})) for row in
            out[[f"censor_{t}" for t in present]].to_numpy()
        ]
        print(f"  pooled class IIa from {present} (mean of available pIC50)")

    for t in TARGETS:
        col = f"measured_{t}"
        if col in out.columns:
            odd = out[col].notna() & ~out[col].between(PIC50_MIN, PIC50_MAX)
            if odd.any():
                print(f"  warning: {int(odd.sum())} {t} values fall outside "
                      f"pIC50 {PIC50_MIN}-{PIC50_MAX}. Check the units.")

    dup = out.inchikey.duplicated(keep=False)
    if dup.any():
        print(f"  note: {int(dup.sum())} rows share a standard InChIKey with "
              f"another row (salts or stereoisomers collapsing together)")

    scoring = any(c.startswith("measured_") for c in out.columns)
    extra = "  (measurements supplied, so they will also be scored)" if scoring else ""
    print(f"read {len(out)} compounds from {origin}{extra}")
    return out


# --------------------------------------------------------------------------- #
# prediction
# --------------------------------------------------------------------------- #

def _impute(X: np.ndarray, med: np.ndarray) -> np.ndarray:
    bad = ~np.isfinite(X)
    if not bad.any():
        return X
    X = X.copy()
    X[bad] = np.take(med, np.where(bad)[1])
    return X


def predict(pkg: Package, data: pd.DataFrame,
            write_to: str | Path | None = "predictions.csv") -> pd.DataFrame:
    """Score the compounds, annotate overlap and applicability domain.

    Predictions are written to disk before any metric is computed, so there
    is a timestamped record of what the model said.
    """
    X, _, failed = feat.featurise(list(data.smiles_std))
    n_expected = pkg.manifest["feature_spec"]["n_features"]
    if X.shape[1] != n_expected:
        raise RuntimeError(
            f"feature mismatch: built {X.shape[1]}, models expect "
            f"{n_expected}. The features.py in this package must be the one "
            f"the models were trained with.")

    out = data.copy()
    for name in pkg.boosters:
        Xi = _impute(X, pkg.medians[name])
        col = "predicted_window" if name == "window" else f"predicted_{name}"
        out[col] = pkg.boosters[name].predict(xgb.DMatrix(Xi)).astype(float)

    out["predicted_window_subtraction"] = (
        out.predicted_HDAC1 - out.predicted_classIIa)

    # ---- overlap with our training data ----------------------------------
    ident = pkg.identities
    exact = set(ident.inchikey)
    skeleton = set(ident.inchikey_skeleton)
    out["in_training_exact"] = out.inchikey.isin(exact)
    out["in_training_skeleton"] = out.inchikey.str.split("-").str[0].isin(skeleton)
    out["is_novel"] = ~out.in_training_skeleton

    # ---- applicability domain --------------------------------------------
    # Unpack once into ExplicitBitVect so BulkTanimotoSimilarity can be used
    bits = np.unpackbits(pkg.fingerprints, axis=1)
    train_vecs = []
    for row in bits:
        bv = DataStructs.ExplicitBitVect(feat.ECFP_BITS)
        bv.SetBitsFromList(np.flatnonzero(row).tolist())
        train_vecs.append(bv)

    sims = []
    for smi in out.smiles_std:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            sims.append(np.nan)
            continue
        fp = _MORGAN.GetFingerprint(mol)
        sims.append(max(DataStructs.BulkTanimotoSimilarity(fp, train_vecs)))
    out["nearest_training_tanimoto"] = np.round(sims, 3)
    out["in_domain"] = out.nearest_training_tanimoto >= AD_MIN

    # Novel by InChIKey is not the same as novel to the model. A close analogue
    # of a training compound has a different key but tells us nothing new, so
    # it is separated out rather than being allowed to flatter the result.
    out["near_duplicate"] = out.is_novel & (
        out.nearest_training_tanimoto >= NEAR_DUP)
    out["strictly_novel"] = out.is_novel & ~out.near_duplicate

    # The actionable output when no measurements are supplied: which side of
    # the family the compound favours. CUT is one log unit, i.e. ten-fold.
    # Reported in IC50 and fold, which is how potency and selectivity are
    # actually quoted. The pIC50 columns stay in the file: they are the scale
    # the models work on and what the scoring code reads.
    for t in TARGETS:
        out[f"IC50_{t}_{OUT_UNITS}"] = np.round(
            ic50(out[f"predicted_{t}"]), 4)
    out["fold_selectivity"] = np.round(fold(out.predicted_window), 1)
    # The headline selectivity comes from the dedicated window model, so it
    # does NOT equal the ratio of the two IC50s above. That ratio is kept
    # alongside it: when the two disagree badly the prediction is shaky.
    out["fold_from_IC50s"] = np.round(fold(out.predicted_window_subtraction), 1)
    out["selective_for"] = np.select(
        [out.predicted_window > CUT, out.predicted_window < -CUT],
        ["HDAC1 (class I)", "class IIa"], default="neither")

    out["call"] = np.select(
        [out.predicted_window > CUT, out.predicted_window < -CUT],
        ["class I-selective", "class IIa-selective"], default="non-selective")

    # ---- measured window --------------------------------------------------
    if {"measured_HDAC1", "measured_classIIa"} <= set(out.columns):
        out["measured_window"] = out.measured_HDAC1 - out.measured_classIIa

    if write_to:
        out.to_csv(write_to, index=False)
        # The "before scoring" note is the audit trail for the two-pass
        # experiment; it only means anything when there is scoring to come.
        when = (" before any scoring"
                if any(c.startswith("measured_") for c in out.columns) else "")
        print(f"predictions written to {write_to} "
              f"({len(out)} compounds){when}")

    n_tr = int((~out.is_novel).sum())
    n_near = int(out.near_duplicate.sum())
    n_strict = int(out.strictly_novel.sum())
    print(f"  {n_tr} of {len(out)} are already in our training data "
          f"(same structure, salt, charge state or stereoisomer)")
    if n_near:
        print(f"  {n_near} are close analogues of training compounds "
              f"(Tanimoto >= {NEAR_DUP}) -- novel by structure, but not to "
              f"the model")
    tail = ("  <-- these carry the result"
            if any(c.startswith("measured_") for c in out.columns) else "")
    print(f"  {n_strict} of {len(out)} are new to the models{tail}")
    print(f"  {int(out.in_domain.sum())} of {len(out)} are inside the "
          f"applicability domain (Tanimoto >= {AD_MIN})")
    return out


def summary_table(pred: pd.DataFrame, units: str = OUT_UNITS) -> pd.DataFrame:
    """The whole answer in one frame: potency, selectivity, and how far the
    compound sits from what the models were trained on."""
    t = pd.DataFrame({
        "compound": pred.input_id,
        f"HDAC1 IC50 ({units})": [fmt_ic50(v, units)
                                  for v in pred[f"IC50_HDAC1_{units}"]],
        f"class IIa IC50 ({units})": [fmt_ic50(v, units)
                                      for v in pred[f"IC50_classIIa_{units}"]],
        "selectivity": [fmt_fold(v) for v in pred.fold_selectivity],
        "favours": pred.selective_for,
        "in training": np.where(pred.is_novel, "no", "yes"),
        "similarity": pred.nearest_training_tanimoto,
        "in domain": np.where(pred.in_domain, "yes", "NO"),
    })
    return t


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #

def _boot_ci(fn, true: np.ndarray, pred: np.ndarray,
             n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    if len(true) < 5:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(true), len(true))
        if len(np.unique(true[idx])) < 2:
            continue
        try:
            vals.append(fn(true[idx], pred[idx]))
        except Exception:
            continue
    if not vals:
        return (np.nan, np.nan)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def _spearman(a, b):
    return float(spearmanr(a, b).statistic)


def _rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _direction_acc(a, b):
    real = np.abs(a) > CUT
    if real.sum() == 0:
        return np.nan
    return float((np.sign(a[real]) == np.sign(b[real])).mean())


def _stat_block(true: np.ndarray, pred: np.ndarray, with_direction: bool) -> dict:
    ok = np.isfinite(true) & np.isfinite(pred)
    true, pred = true[ok], pred[ok]
    block: dict = {"n": int(len(true))}
    if len(true) < MIN_N:
        # Below this a rank correlation is noise: with n=3 it can only take a
        # handful of values and its bootstrap interval spans the whole range.
        block["note"] = f"fewer than {MIN_N} compounds, not scored"
        return block
    block["spearman"] = round(_spearman(true, pred), 3)
    lo, hi = _boot_ci(_spearman, true, pred)
    block["spearman_ci95"] = [round(lo, 3), round(hi, 3)]
    block["rmse"] = round(_rmse(true, pred), 3)
    lo, hi = _boot_ci(_rmse, true, pred)
    block["rmse_ci95"] = [round(lo, 3), round(hi, 3)]
    if with_direction:
        n_real = int((np.abs(true) > CUT).sum())
        block["n_with_real_window_over_10x"] = n_real
        if n_real >= MIN_N:
            block["direction_accuracy"] = round(_direction_acc(true, pred), 3)
            lo, hi = _boot_ci(_direction_acc, true, pred)
            block["direction_accuracy_ci95"] = [round(lo, 3), round(hi, 3)]
    return block


def evaluate(pkg: Package, pred: pd.DataFrame) -> dict:
    """Score every available comparison, split by overlap and domain.

    With no measurements supplied there is nothing to score, so this returns
    a prediction-only summary instead.
    """
    counts = {
        "n_compounds": int(len(pred)),
        "n_in_training": int((~pred.is_novel).sum()),
        "n_near_duplicate": int(pred.near_duplicate.sum()),
        "n_strictly_novel": int(pred.strictly_novel.sum()),
        "n_in_domain": int(pred.in_domain.sum()),
        "near_duplicate_tanimoto": NEAR_DUP,
    }
    if not any(c.startswith("measured_") for c in pred.columns):
        return {"mode": "prediction_only", **counts,
                "calls": {k: int(v) for k, v in
                          pred.call.value_counts().to_dict().items()},
                "cut_log_units": CUT}

    subsets = {
        "all": np.ones(len(pred), dtype=bool),
        "novel_by_inchikey": pred.is_novel.to_numpy(),
        "strictly_novel": pred.strictly_novel.to_numpy(),
        "strictly_novel_in_domain":
            (pred.strictly_novel & pred.in_domain).to_numpy(),
        "in_domain_only": pred.in_domain.to_numpy(),
    }

    results: dict = {
        "mode": "predict_and_score", **counts,
        "n_novel_by_inchikey": int(pred.is_novel.sum()),
        "cut_log_units": CUT,
        "comparisons": {},
    }

    def add(name: str, true_col: str, pred_col: str, with_direction: bool):
        if true_col not in pred.columns or pred_col not in pred.columns:
            return
        # censored measurements cannot enter a correlation
        cens_col = true_col.replace("measured_", "censor_")
        censored = (pred[cens_col].astype(str).str.len() > 0
                    if cens_col in pred.columns
                    else pd.Series(False, index=pred.index))
        entry = {"n_censored_excluded": int(censored.sum()), "subsets": {}}
        for sub, mask in subsets.items():
            m = mask & ~censored.to_numpy()
            entry["subsets"][sub] = _stat_block(
                pred.loc[m, true_col].to_numpy(dtype=float),
                pred.loc[m, pred_col].to_numpy(dtype=float),
                with_direction)
        results["comparisons"][name] = entry

    add("window", "measured_window", "predicted_window", True)
    add("window_by_subtraction", "measured_window",
        "predicted_window_subtraction", True)
    for t in TARGETS:
        add(t, f"measured_{t}", f"predicted_{t}", False)
    return results


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #

def _ci(pair, pct: bool = False) -> str:
    lo, hi = pair
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return ""
    return f" [{lo:.0%},{hi:.0%}]" if pct else f" [{lo:+.2f},{hi:+.2f}]"


def _fmt(block: dict) -> str:
    if "note" in block:
        return f"n={block.get('n', 0):<5} ({block['note']})"
    s = (f"n={block['n']:<5} ρ {block['spearman']:+.2f}"
         f"{_ci(block['spearman_ci95']):<16}"
         f"  RMSE {block['rmse']:.2f}")
    if "direction_accuracy" in block:
        s += (f"   direction {block['direction_accuracy']:.0%}"
              f"{_ci(block['direction_accuracy_ci95'], pct=True)}"
              f" on {block['n_with_real_window_over_10x']}")
    return s


def report_predictions(results: dict, pred: pd.DataFrame, top: int = 10,
                       save_to: str | Path | None = "results.json") -> None:
    """Summary when only structures were supplied."""
    print("=" * 78)
    print("PREDICTIONS  (no measurements supplied, so nothing is scored)")
    print("=" * 78)
    print(f"{results['n_compounds']} compounds")
    print(f"  {results['n_in_training']:>5} already in our training data")
    print(f"  {results['n_near_duplicate']:>5} close analogues of training "
          f"compounds (Tanimoto >= {results['near_duplicate_tanimoto']})")
    print(f"  {results['n_strictly_novel']:>5} strictly novel")
    print(f"  {results['n_in_domain']:>5} inside the applicability domain")

    print("\ncall (more than ten-fold apart):")
    for k in ("class IIa-selective", "class I-selective", "non-selective"):
        print(f"  {results['calls'].get(k, 0):>5}  {k}")

    # Each list is restricted to its own side, so a compound never appears in
    # both -- which it would on a small input if we just took the head.
    for label, asc, side in (("Most class IIa-selective", True,
                              pred.predicted_window < 0),
                             ("Most class I-selective", False,
                              pred.predicted_window > 0)):
        d = pred[side].sort_values("predicted_window", ascending=asc).head(top)
        print(f"\n{label}:")
        if d.empty:
            print("  none predicted on this side")
            continue
        u = OUT_UNITS
        print(f"  {'compound':<22}{'HDAC1 IC50':>12}{'classIIa IC50':>15}"
              f"{'selectivity':>14}{'Tc':>6}  novel")
        for _, r in d.iterrows():
            side = "class IIa" if r.predicted_window < 0 else "HDAC1"
            sel = f"{fmt_fold(r.fold_selectivity)} {side}"
            print(f"  {str(r.input_id)[:21]:<22}"
                  f"{fmt_ic50(r[f'IC50_HDAC1_{u}']) + ' ' + u:>12}"
                  f"{fmt_ic50(r[f'IC50_classIIa_{u}']) + ' ' + u:>15}"
                  f"{sel:>14}{r.nearest_training_tanimoto:>6.2f}"
                  f"  {'yes' if r.strictly_novel else 'no'}")

    print("\n" + "-" * 78)
    print("These are ranks, not measurements. The selectivity ratio is uncertain")
    print("to roughly eight-fold either way, so treat it as an ordering, not a")
    print("number to quote. Tc is similarity to the nearest compound we trained")
    print("on: below 0.35 the model is extrapolating.")
    print("Send measurements back and rerun to have the notebook score itself.")
    print("-" * 78)
    if save_to:
        Path(save_to).write_text(json.dumps(results, indent=2))
        print(f"\nsummary written to {save_to}")


def report(results: dict, save_to: str | Path | None = "results.json",
           pred: pd.DataFrame | None = None) -> None:
    if results.get("mode") == "prediction_only":
        if pred is None:
            raise ValueError("pass pred= to report() for prediction-only runs")
        return report_predictions(results, pred, save_to=save_to)
    print("=" * 78)
    print("EXTERNAL VALIDATION RESULT")
    print("=" * 78)
    print(f"{results['n_compounds']} compounds")
    print(f"  {results['n_in_training']:>5} already in our training data")
    print(f"  {results['n_near_duplicate']:>5} close analogues of training "
          f"compounds (Tanimoto >= "
          f"{results['near_duplicate_tanimoto']})")
    print(f"  {results['n_strictly_novel']:>5} strictly novel")
    print(f"  {results['n_in_domain']:>5} inside the applicability domain")

    for name, entry in results["comparisons"].items():
        print(f"\n--- {name} ---")
        if entry["n_censored_excluded"]:
            print(f"    ({entry['n_censored_excluded']} censored values "
                  f"excluded from the correlation)")
        for sub, block in entry["subsets"].items():
            mark = " *" if sub == "strictly_novel" else "  "
            print(f" {mark}{sub:<24} {_fmt(block)}")

    strict = (results["comparisons"].get("window", {})
              .get("subsets", {}).get("strictly_novel", {}))
    n = strict.get("n", 0)
    print("\n" + "-" * 78)
    print("* The starred row is the result to quote.")
    print("  'all' includes compounds we trained on. 'novel_by_inchikey' still")
    print("  includes close analogues of them, which have a different "
          "structure but\n  tell the model nothing new.")
    if results["n_near_duplicate"]:
        print(f"\n  {results['n_near_duplicate']} of your compounds are such "
              f"analogues. Without separating them out,\n  the novel figure "
              f"would have been flattered.")
    if n < 10:
        print("\nREAD THIS: fewer than 10 strictly novel compounds. The "
              "intervals are very\nwide and this test can neither confirm nor "
              "refute the models. Smoke test only.")
    elif n < 30:
        print("\nREAD THIS: with this few strictly novel compounds the "
              "intervals are wide.\nQuote the interval, never the point "
              "estimate alone.")
    print("Reference: on our own scaffold-held-out compounds the window model "
          "reached\nρ 0.797 and 96.8% direction accuracy (n=959).")
    print("-" * 78)

    if save_to:
        Path(save_to).write_text(json.dumps(results, indent=2))
        print(f"\nfull results written to {save_to}")


# --------------------------------------------------------------------------- #
# plots
# --------------------------------------------------------------------------- #

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8a84", "#e6e5e1"
S1, S2 = "#2a78d6", "#eb6834"


def _style(ax, grid="both"):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=3)
    ax.grid(True, axis=grid, color=GRID, linewidth=1.0)
    ax.set_axisbelow(True)


def _fold_axis(ax, lo: float, hi: float, which: str = "x") -> None:
    """Label a window axis in fold-ratio. 0 is 1x; +/-2 is 100x either way."""
    # Only ticks actually inside the axis, and thinned when there are many:
    # "100,000x" labels collide long before the numbers stop being readable.
    ticks = [t for t in range(int(np.ceil(lo)), int(np.floor(hi)) + 1)
             if lo <= t <= hi]
    if len(ticks) > 9:
        ticks = [t for t in ticks if t % 2 == 0]
    labels = ["1x" if t == 0 else f"{10 ** abs(t):,.0f}x" for t in ticks]
    (ax.set_xticks if which == "x" else ax.set_yticks)(ticks)
    (ax.set_xticklabels if which == "x" else ax.set_yticklabels)(labels)


def _ic50_axis(ax, lo: float, hi: float, which: str = "x") -> None:
    """Label a pIC50 axis with the IC50 it corresponds to."""
    ticks = [t for t in range(int(np.ceil(lo)), int(np.floor(hi)) + 1)
             if lo <= t <= hi]
    labels = []
    for t in ticks:
        nm = 10 ** (9 - t)
        labels.append(f"{nm:,.0f} nM" if nm < 1000 else
                      f"{nm/1000:,.0f} \u00b5M" if nm < 1e6 else
                      f"{nm/1e6:,.0f} mM")
    (ax.set_xticks if which == "x" else ax.set_yticks)(ticks)
    (ax.set_xticklabels if which == "x" else ax.set_yticklabels)(labels)


def plot_window(pred: pd.DataFrame, results: dict,
                save_to: str | Path | None = "window_external.png"):
    import matplotlib.pyplot as plt
    if "measured_window" not in pred.columns:
        print("no measured window to plot")
        return
    d = pred.dropna(subset=["measured_window", "predicted_window"])
    fig = plt.figure(figsize=(7.0, 6.2), facecolor=SURFACE, dpi=150)
    ax = fig.add_subplot(111)
    _style(ax)

    lim = float(max(np.abs(np.concatenate(
        [d.measured_window, d.predicted_window])).max(), 2.5)) + 0.4
    ax.axhline(0, color=GRID, linewidth=1.2)
    ax.axvline(0, color=GRID, linewidth=1.2)
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, linewidth=1.2, ls="--")
    # Three groups, because "novel by InChIKey" hides close analogues.
    # Near-duplicates are drawn hollow in the training colour: a different
    # structure, but the same chemistry the model has already learned.
    groups = [
        (~d.is_novel, dict(color=S2, alpha=0.75, linewidths=0),
         "already in training"),
        (d.near_duplicate, dict(facecolors="none", edgecolors=S2,
                                linewidths=1.4, alpha=0.9),
         f"close analogue (Tc>={NEAR_DUP})"),
        (d.strictly_novel, dict(color=S1, alpha=0.85, linewidths=0),
         "strictly novel"),
    ]
    for mask, style, label in groups:
        if not mask.any():
            continue
        ax.scatter(d.loc[mask, "measured_window"],
                   d.loc[mask, "predicted_window"], s=42,
                   label=f"{label} (n={int(mask.sum())})", **style)

    blk = results["comparisons"]["window"]["subsets"]["strictly_novel"]
    label = (f"strictly novel: ρ {blk['spearman']:+.2f}"
             f"{_ci(blk['spearman_ci95'])}" if "note" not in blk
             else f"strictly novel: {blk.get('note', 'none')}")
    ax.text(0.025, 0.975, label, transform=ax.transAxes, va="top",
            fontsize=9, color=INK2)

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    _fold_axis(ax, -lim, lim, "x")
    _fold_axis(ax, -lim, lim, "y")
    ax.set_xlabel("Measured selectivity  (\u2190 class IIa     HDAC1 \u2192)",
                  fontsize=9.5, color=INK2)
    # A symmetric fold axis reads identically above and below 1x, so both
    # axes have to carry the direction or the lower half is ambiguous.
    ax.set_ylabel("Predicted selectivity  (\u2191 HDAC1     class IIa \u2193)",
                  fontsize=9.5, color=INK2)
    ax.set_title("External validation: class I / class IIa selectivity window",
                 fontsize=11.5, color=INK, loc="left", pad=12)
    leg = ax.legend(frameon=False, fontsize=9, loc="lower right")
    for txt in leg.get_texts():
        txt.set_color(INK2)
    fig.tight_layout()
    if save_to:
        fig.savefig(save_to, facecolor=SURFACE)
        print(f"plot written to {save_to}")
    return fig


def plot_predictions(pred: pd.DataFrame,
                     save_to: str | Path | None = "predicted_windows.png"):
    """Where the predicted windows fall, when there is nothing to compare to."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(7.4, 4.6), facecolor=SURFACE, dpi=150)
    ax = fig.add_subplot(111)
    _style(ax, grid="y")

    w = pred.predicted_window.to_numpy(dtype=float)
    lim = float(max(np.abs(w).max(), 2.0)) + 0.2
    bins = np.linspace(-lim, lim, 36)

    # Shade the non-selective band rather than the two sides: hue is already
    # carrying novelty in the legend, and reusing it here read as a second
    # meaning for the same colour.
    ax.axvspan(-CUT, CUT, color=GRID, alpha=0.45, zorder=0)
    ax.hist([pred.loc[pred.strictly_novel, "predicted_window"],
             pred.loc[~pred.strictly_novel, "predicted_window"]],
            bins=bins, stacked=True, color=[S1, MUTED],
            label=[f"strictly novel (n={int(pred.strictly_novel.sum())})",
                   f"seen in training or close to it "
                   f"(n={int((~pred.strictly_novel).sum())})"])
    ax.axvline(0, color=GRID, linewidth=1.2)
    for x in (-CUT, CUT):
        ax.axvline(x, color=MUTED, linewidth=1.0, ls="--")

    ax.set_xlim(-lim, lim)
    _fold_axis(ax, -lim, lim)
    ax.set_xlabel("Predicted selectivity", fontsize=9.5, color=INK2)
    ax.set_ylabel("Compounds", fontsize=9.5, color=INK2)
    ax.set_title("Predicted class I / class IIa selectivity", fontsize=11.5,
                 color=INK, loc="left", pad=40)
    ax.text(0.5, -0.19, "\u2190 more potent on class IIa        "
            "shaded: within ten-fold        more potent on HDAC1 \u2192",
            transform=ax.transAxes, fontsize=8.5, color=MUTED, ha="center")
    leg = ax.legend(frameon=False, fontsize=9, ncol=2,
                    loc="lower left", bbox_to_anchor=(0, 1.085))
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.tight_layout()
    if save_to:
        fig.savefig(save_to, facecolor=SURFACE)
        print(f"plot written to {save_to}")
    return fig


def plot(pred: pd.DataFrame, results: dict):
    """Draw whichever figures the supplied data supports."""
    if results.get("mode") == "prediction_only":
        return [plot_predictions(pred)]
    return [plot_window(pred, results), plot_targets(pred)]


def plot_targets(pred: pd.DataFrame,
                 save_to: str | Path | None = "targets_external.png"):
    import matplotlib.pyplot as plt
    avail = [t for t in TARGETS
             if f"measured_{t}" in pred.columns
             and pred[f"measured_{t}"].notna().sum() >= 3]
    if not avail:
        print("no per-target measurements to plot")
        return
    fig = plt.figure(figsize=(4.2 * len(avail), 4.2), facecolor=SURFACE, dpi=150)
    for i, t in enumerate(avail, 1):
        ax = fig.add_subplot(1, len(avail), i)
        _style(ax)
        d = pred.dropna(subset=[f"measured_{t}", f"predicted_{t}"])
        lo = float(min(d[f"measured_{t}"].min(), d[f"predicted_{t}"].min())) - 0.3
        hi = float(max(d[f"measured_{t}"].max(), d[f"predicted_{t}"].max())) + 0.3
        ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=1.2, ls="--")
        seen = ~d.strictly_novel
        ax.scatter(d.loc[seen, f"measured_{t}"], d.loc[seen, f"predicted_{t}"],
                   s=34, color=S2, alpha=0.7, linewidths=0)
        ax.scatter(d.loc[d.strictly_novel, f"measured_{t}"],
                   d.loc[d.strictly_novel, f"predicted_{t}"],
                   s=34, color=S1, alpha=0.85, linewidths=0)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        _ic50_axis(ax, lo, hi, "x")
        _ic50_axis(ax, lo, hi, "y")
        ax.tick_params(labelsize=8)
        ax.set_title(t, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Measured IC50  (more potent \u2192)", fontsize=9,
                      color=INK2)
        if i == 1:
            ax.set_ylabel("Predicted IC50", fontsize=9, color=INK2)
    fig.suptitle("Per-target potency  (orange = seen in training or a close "
                 "analogue, blue = strictly novel)",
                 fontsize=11, color=INK, x=0.012, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    if save_to:
        fig.savefig(save_to, facecolor=SURFACE)
        print(f"plot written to {save_to}")
    return fig
