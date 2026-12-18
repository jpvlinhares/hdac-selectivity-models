"""Featurisation for the HDAC models.

Three blocks of features, each available on its own so their contributions can
be compared:

ecfp    Morgan fingerprint, radius 2, 2048 bits (the ECFP4 workhorse)
desc    ~15 interpretable physicochemical descriptors
warhead HDAC-specific zinc-binding-group flags from SMARTS

The warhead block is here for a reason. Which chemical group chelates the
active-site zinc is the single strongest determinant of HDAC isoform
preference: hydroxamic acids are broadly pan-HDAC, ortho-aminoanilides favour
class I, and the trifluoromethyl-oxadiazole (TFMO) group is the hallmark of
the class IIa-selective series (TMP269, TMP195). Giving the model these flags
explicitly makes its class I vs class IIa calls interpretable instead of
hiding that chemistry inside anonymous fingerprint bits.

Also provides Bemis-Murcko scaffolds, used to build honest train/test splits:
a random split lets near-identical analogues from the same paper sit on both
sides and badly overstates performance.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, QED, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ECFP_BITS = 2048
ECFP_RADIUS = 2

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(
    radius=ECFP_RADIUS, fpSize=ECFP_BITS
)

# Zinc-binding groups and other HDAC-relevant motifs.
WARHEADS: dict[str, str] = {
    # pan-HDAC chelator: vorinostat, trichostatin A, panobinostat ...
    "hydroxamic_acid": "[CX3](=O)[NX3][OX2H1]",
    "hydroxamate_any": "[CX3](=O)[NX3][OX2;H1,H0]",
    # class I preferring, slow-binding: entinostat, mocetinostat, chidamide
    "ortho_aminoanilide": "Nc1ccccc1[NX3;H1,H2]C(=O)",
    "benzamide": "c1ccccc1C(=O)[NX3]",
    # class IIa selective warhead: TMP269 / TMP195 series.
    # NOTE: the class IIa TFMO is the 1,2,4-oxadiazole (ring order C-N-O-C=N),
    # NOT the 1,3,4 isomer where the two nitrogens are adjacent. Getting these
    # two the wrong way round silently mislabels the entire class IIa series,
    # so both are kept as separate, explicitly named features.
    "tfmo_124_classIIa": "c1noc(n1)C(F)(F)F",
    "tfmo_134": "c1nnc(o1)C(F)(F)F",
    "oxadiazole_124": "c1nocn1",
    "oxadiazole_134": "c1nnco1",
    # other known chelators
    "thiol": "[SX2H1]",
    "thioester_prodrug": "[CX3](=O)[SX2][#6]",
    "trifluoromethyl_ketone": "[CX3](=O)C(F)(F)F",
    "mercaptoacetamide": "[SX2H1]CC(=O)[NX3]",
    # epoxyketone zinc binder: trapoxin and relatives
    "epoxyketone": "[CX3](=O)[CX4]1[OX2][CX4]1",
    # cap-group / linker chemistry that distinguishes series
    "cinnamamide": "[CX3](=O)/C=C/c1ccccc1",
    "sulfonamide": "[SX4](=O)(=O)[NX3]",
    "carbamate": "[NX3]C(=O)[OX2]",
    "ester": "[CX3](=O)[OX2][#6]",
}

_WARHEAD_PATTERNS = {
    name: Chem.MolFromSmarts(smarts) for name, smarts in WARHEADS.items()
}
_BAD = [n for n, p in _WARHEAD_PATTERNS.items() if p is None]
if _BAD:  # fail loudly rather than silently scoring zero for a broken SMARTS
    raise RuntimeError(f"invalid SMARTS for: {_BAD}")

DESCRIPTORS: dict[str, callable] = {
    "mw": Descriptors.MolWt,
    "clogp": Crippen.MolLogP,
    "tpsa": Descriptors.TPSA,
    "hbd": Descriptors.NumHDonors,
    "hba": Descriptors.NumHAcceptors,
    "rotatable_bonds": Descriptors.NumRotatableBonds,
    "rings": lambda m: m.GetRingInfo().NumRings(),
    "aromatic_rings": Descriptors.NumAromaticRings,
    "heavy_atoms": lambda m: float(m.GetNumHeavyAtoms()),
    "fraction_csp3": Descriptors.FractionCSP3,
    "heteroatoms": Descriptors.NumHeteroatoms,
    "formal_charge": lambda m: float(Chem.GetFormalCharge(m)),
    "qed": QED.qed,
    "molar_refractivity": Crippen.MolMR,
    "balaban_j": Descriptors.BalabanJ,
    "n_amide_bonds": Descriptors.NumAmideBonds,
}

DESC_NAMES = list(DESCRIPTORS)
WARHEAD_NAMES = list(WARHEADS)


def mol_from_smiles(smiles: str) -> Chem.Mol | None:
    return Chem.MolFromSmiles(smiles)


def scaffold_of(smiles: str) -> str:
    """Bemis-Murcko scaffold SMILES. Acyclic molecules return ''."""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles, includeChirality=False)
    except Exception:
        return ""


def ecfp(mol: Chem.Mol) -> np.ndarray:
    return np.asarray(_MORGAN.GetFingerprintAsNumPy(mol), dtype=np.float32)


def descriptors(mol: Chem.Mol) -> np.ndarray:
    out = np.empty(len(DESCRIPTORS), dtype=np.float32)
    for i, fn in enumerate(DESCRIPTORS.values()):
        try:
            value = fn(mol)
        except Exception:
            value = np.nan
        out[i] = np.nan if value is None else value
    return out


def warheads(mol: Chem.Mol) -> np.ndarray:
    return np.asarray(
        [1.0 if mol.HasSubstructMatch(p) else 0.0 for p in _WARHEAD_PATTERNS.values()],
        dtype=np.float32,
    )


def feature_names(blocks: tuple[str, ...]) -> list[str]:
    names: list[str] = []
    for block in blocks:
        if block == "ecfp":
            names += [f"ecfp_{i}" for i in range(ECFP_BITS)]
        elif block == "desc":
            names += [f"desc_{n}" for n in DESC_NAMES]
        elif block == "warhead":
            names += [f"wh_{n}" for n in WARHEAD_NAMES]
        else:
            raise ValueError(f"unknown feature block: {block}")
    return names


def featurise(
    smiles_list: list[str],
    blocks: tuple[str, ...] = ("ecfp", "desc", "warhead"),
) -> tuple[np.ndarray, list[str], list[int]]:
    """Return (X, feature_names, failed_row_indices)."""
    rows: list[np.ndarray] = []
    failed: list[int] = []
    for i, smiles in enumerate(smiles_list):
        mol = mol_from_smiles(smiles)
        if mol is None:
            failed.append(i)
            rows.append(np.zeros(0, dtype=np.float32))
            continue
        parts = []
        for block in blocks:
            if block == "ecfp":
                parts.append(ecfp(mol))
            elif block == "desc":
                parts.append(descriptors(mol))
            elif block == "warhead":
                parts.append(warheads(mol))
            else:
                raise ValueError(f"unknown feature block: {block}")
        rows.append(np.concatenate(parts))
    width = max((r.size for r in rows), default=0)
    X = np.zeros((len(rows), width), dtype=np.float32)
    for i, row in enumerate(rows):
        if row.size == width:
            X[i] = row
    return X, feature_names(blocks), failed
