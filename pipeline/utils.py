from pathlib import Path
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, MACCSkeys, Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

BASE_DIR = Path(__file__).parent

_fragment_chooser = rdMolStandardize.LargestFragmentChooser()
_tautomer_enum    = rdMolStandardize.TautomerEnumerator()

PIC50_ACTIVE_THRESHOLD   = 8.0
PIC50_INACTIVE_THRESHOLD = 7.0
AD_TANIMOTO_THRESHOLD    = 0.3
VS_PROBABILITY_THRESHOLD = 0.75
SMILES_COL_BIGDATA       = 'smiles'

def standardize_mol(smiles):
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None
        mol = rdMolStandardize.Cleanup(mol)
        mol = _fragment_chooser.choose(mol)
        mol = _tautomer_enum.Canonicalize(mol)
        return mol
    except Exception as e:
        print(f"Warning: standardize_mol failed for '{str(smiles)[:40]}': {e}")
        return None


def get_fingerprint(smiles, radius=2, n_bits=2048):
    try:
        mol = standardize_mol(smiles)
        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
            arr = np.zeros((n_bits,), dtype=np.int8)
            DataStructs.ConvertToNumpyArray(fp, arr)
            return arr
    except Exception as e:
        print(f"Warning: get_fingerprint failed: {e}")
    return np.full(n_bits, np.nan)


def get_explicit_fp(smiles, radius=2, n_bits=2048):
    try:
        mol = standardize_mol(smiles)
        if mol is not None:
            return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    except Exception as e:
        print(f"Warning: get_explicit_fp failed: {e}")
    return None


def get_extended_features(smiles):
    N_TOTAL = 4269
    try:
        mol = standardize_mol(smiles)
        if mol is None:
            return np.full(N_TOTAL, np.nan)

        arr_ecfp4 = np.zeros(2048, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(
            AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048), arr_ecfp4
        )

        arr_ecfp6 = np.zeros(2048, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(
            AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=2048), arr_ecfp6
        )

        arr_maccs = np.zeros(167, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), arr_maccs)

        scalars = np.array([
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            rdMolDescriptors.CalcTPSA(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumRotatableBonds(mol),
        ], dtype=np.float32)

        return np.concatenate([arr_ecfp4, arr_ecfp6, arr_maccs, scalars])

    except Exception as e:
        print(f"Warning: get_extended_features failed: {e}")
    return np.full(N_TOTAL, np.nan)


def get_explicit_fp_from_mol(mol, radius=2, n_bits=2048):
    try:
        return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    except Exception as e:
        print(f"Warning: get_explicit_fp_from_mol failed: {e}")
    return None


def get_extended_features_from_mol(mol):
    N_TOTAL = 4269
    try:
        arr_ecfp4 = np.zeros(2048, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(
            AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048), arr_ecfp4
        )
        arr_ecfp6 = np.zeros(2048, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(
            AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=2048), arr_ecfp6
        )
        arr_maccs = np.zeros(167, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), arr_maccs)
        scalars = np.array([
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            rdMolDescriptors.CalcTPSA(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumRotatableBonds(mol),
        ], dtype=np.float32)
        return np.concatenate([arr_ecfp4, arr_ecfp6, arr_maccs, scalars])
    except Exception as e:
        print(f"Warning: get_extended_features_from_mol failed: {e}")
    return np.full(N_TOTAL, np.nan)


def passes_lipinski_mol(mol):
    try:
        return (
            Descriptors.MolWt(mol) <= 500
            and Descriptors.MolLogP(mol) <= 5
            and Descriptors.NumHDonors(mol) <= 5
            and Descriptors.NumHAcceptors(mol) <= 10
        )
    except Exception as e:
        print(f"Warning: passes_lipinski_mol failed: {e}")
        return False


C_HITS  = '#2166AC'
C_KNOWN = '#D6604D'
C_DECOY = '#D9D9D9'
C_LINE  = '#4D4D4D'
DRUG_COLORS = ['#4D4D4D', '#1A9850', '#762A83']

def apply_academic_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        'font.family':        'sans-serif',
        'font.sans-serif':    ['Arial', 'Helvetica Neue', 'DejaVu Sans'],
        'font.size':          9,
        'axes.titlesize':     10,
        'axes.labelsize':     9,
        'xtick.labelsize':    8,
        'ytick.labelsize':    8,
        'legend.fontsize':    8,
        'legend.frameon':     True,
        'legend.framealpha':  0.9,
        'legend.edgecolor':   '#CCCCCC',
        'axes.spines.top':    False,
        'axes.spines.right':  False,
        'axes.linewidth':     0.7,
        'xtick.major.width':  0.7,
        'ytick.major.width':  0.7,
        'xtick.major.size':   3,
        'ytick.major.size':   3,
        'axes.grid':          False,
        'figure.facecolor':   'white',
        'axes.facecolor':     'white',
        'savefig.dpi':        300,
        'savefig.bbox':       'tight',
        'savefig.facecolor':  'white',
    })

def passes_lipinski(smiles):
    try:
        mol = standardize_mol(smiles)
        if mol is None:
            return False
        return (
            Descriptors.MolWt(mol) <= 500
            and Descriptors.MolLogP(mol) <= 5
            and Descriptors.NumHDonors(mol) <= 5
            and Descriptors.NumHAcceptors(mol) <= 10
        )
    except Exception as e:
        print(f"Warning: passes_lipinski failed: {e}")
        return False
