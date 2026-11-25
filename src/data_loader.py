"""
Data Loader Module for Materials Property Prediction System.
Handles loading raw datasets (train.csv, unique_m.csv) and formula-based feature synthesis.
"""

import os
import re
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional, List

# Basic atomic properties dictionary for chemical formula feature synthesis
ELEMENT_DATA = {
    'H': {'mass': 1.008, 'atomic_num': 1, 'valence': 1, 'radius': 0.38, 'electronegativity': 2.20, 'thermal_cond': 0.1805},
    'He': {'mass': 4.0026, 'atomic_num': 2, 'valence': 0, 'radius': 0.32, 'electronegativity': 0.0, 'thermal_cond': 0.1513},
    'Li': {'mass': 6.94, 'atomic_num': 3, 'valence': 1, 'radius': 1.52, 'electronegativity': 0.98, 'thermal_cond': 85.0},
    'Be': {'mass': 9.0122, 'atomic_num': 4, 'valence': 2, 'radius': 1.12, 'electronegativity': 1.57, 'thermal_cond': 190.0},
    'B': {'mass': 10.81, 'atomic_num': 5, 'valence': 3, 'radius': 0.88, 'electronegativity': 2.04, 'thermal_cond': 27.0},
    'C': {'mass': 12.011, 'atomic_num': 6, 'valence': 4, 'radius': 0.77, 'electronegativity': 2.55, 'thermal_cond': 140.0},
    'N': {'mass': 14.007, 'atomic_num': 7, 'valence': 3, 'radius': 0.75, 'electronegativity': 3.04, 'thermal_cond': 0.026},
    'O': {'mass': 15.999, 'atomic_num': 8, 'valence': 2, 'radius': 0.73, 'electronegativity': 3.44, 'thermal_cond': 0.02658},
    'F': {'mass': 18.998, 'atomic_num': 9, 'valence': 1, 'radius': 0.71, 'electronegativity': 3.98, 'thermal_cond': 0.0277},
    'Na': {'mass': 22.990, 'atomic_num': 11, 'valence': 1, 'radius': 1.86, 'electronegativity': 0.93, 'thermal_cond': 142.0},
    'Mg': {'mass': 24.305, 'atomic_num': 12, 'valence': 2, 'radius': 1.60, 'electronegativity': 1.31, 'thermal_cond': 156.0},
    'Al': {'mass': 26.982, 'atomic_num': 13, 'valence': 3, 'radius': 1.43, 'electronegativity': 1.61, 'thermal_cond': 237.0},
    'Si': {'mass': 28.085, 'atomic_num': 14, 'valence': 4, 'radius': 1.18, 'electronegativity': 1.90, 'thermal_cond': 149.0},
    'P': {'mass': 30.974, 'atomic_num': 15, 'valence': 3, 'radius': 1.10, 'electronegativity': 2.19, 'thermal_cond': 0.236},
    'S': {'mass': 32.06, 'atomic_num': 16, 'valence': 2, 'radius': 1.02, 'electronegativity': 2.58, 'thermal_cond': 0.205},
    'Cl': {'mass': 35.45, 'atomic_num': 17, 'valence': 1, 'radius': 0.99, 'electronegativity': 3.16, 'thermal_cond': 0.0089},
    'K': {'mass': 39.098, 'atomic_num': 19, 'valence': 1, 'radius': 2.27, 'electronegativity': 0.82, 'thermal_cond': 102.5},
    'Ca': {'mass': 40.078, 'atomic_num': 20, 'valence': 2, 'radius': 1.97, 'electronegativity': 1.00, 'thermal_cond': 201.0},
    'Sc': {'mass': 44.956, 'atomic_num': 21, 'valence': 3, 'radius': 1.62, 'electronegativity': 1.36, 'thermal_cond': 15.8},
    'Ti': {'mass': 47.867, 'atomic_num': 22, 'valence': 4, 'radius': 1.47, 'electronegativity': 1.54, 'thermal_cond': 21.9},
    'V': {'mass': 50.942, 'atomic_num': 23, 'valence': 5, 'radius': 1.34, 'electronegativity': 1.63, 'thermal_cond': 30.7},
    'Cr': {'mass': 51.996, 'atomic_num': 24, 'valence': 3, 'radius': 1.28, 'electronegativity': 1.66, 'thermal_cond': 93.9},
    'Mn': {'mass': 54.938, 'atomic_num': 25, 'valence': 2, 'radius': 1.27, 'electronegativity': 1.55, 'thermal_cond': 7.81},
    'Fe': {'mass': 55.845, 'atomic_num': 26, 'valence': 2, 'radius': 1.26, 'electronegativity': 1.83, 'thermal_cond': 80.4},
    'Co': {'mass': 58.933, 'atomic_num': 27, 'valence': 2, 'radius': 1.25, 'electronegativity': 1.88, 'thermal_cond': 100.0},
    'Ni': {'mass': 58.693, 'atomic_num': 28, 'valence': 2, 'radius': 1.24, 'electronegativity': 1.91, 'thermal_cond': 90.9},
    'Cu': {'mass': 63.546, 'atomic_num': 29, 'valence': 2, 'radius': 1.28, 'electronegativity': 1.90, 'thermal_cond': 401.0},
    'Zn': {'mass': 65.38, 'atomic_num': 30, 'valence': 2, 'radius': 1.34, 'electronegativity': 1.65, 'thermal_cond': 116.0},
    'Ga': {'mass': 69.723, 'atomic_num': 31, 'valence': 3, 'radius': 1.35, 'electronegativity': 1.81, 'thermal_cond': 40.6},
    'Ge': {'mass': 72.630, 'atomic_num': 32, 'valence': 4, 'radius': 1.22, 'electronegativity': 2.01, 'thermal_cond': 60.2},
    'As': {'mass': 74.922, 'atomic_num': 33, 'valence': 3, 'radius': 1.20, 'electronegativity': 2.18, 'thermal_cond': 50.0},
    'Se': {'mass': 78.971, 'atomic_num': 34, 'valence': 2, 'radius': 1.19, 'electronegativity': 2.55, 'thermal_cond': 0.52},
    'Br': {'mass': 79.904, 'atomic_num': 35, 'valence': 1, 'radius': 1.14, 'electronegativity': 2.96, 'thermal_cond': 0.122},
    'Rb': {'mass': 85.468, 'atomic_num': 37, 'valence': 1, 'radius': 2.48, 'electronegativity': 0.82, 'thermal_cond': 58.2},
    'Sr': {'mass': 87.62, 'atomic_num': 38, 'valence': 2, 'radius': 2.15, 'electronegativity': 0.95, 'thermal_cond': 35.4},
    'Y': {'mass': 88.906, 'atomic_num': 39, 'valence': 3, 'radius': 1.80, 'electronegativity': 1.22, 'thermal_cond': 17.2},
    'Zr': {'mass': 91.224, 'atomic_num': 40, 'valence': 4, 'radius': 1.60, 'electronegativity': 1.33, 'thermal_cond': 22.6},
    'Nb': {'mass': 92.906, 'atomic_num': 41, 'valence': 5, 'radius': 1.46, 'electronegativity': 1.60, 'thermal_cond': 53.7},
    'Mo': {'mass': 95.95, 'atomic_num': 42, 'valence': 6, 'radius': 1.39, 'electronegativity': 2.16, 'thermal_cond': 138.0},
    'Tc': {'mass': 98.0, 'atomic_num': 43, 'valence': 7, 'radius': 1.36, 'electronegativity': 1.90, 'thermal_cond': 50.6},
    'Ru': {'mass': 101.07, 'atomic_num': 44, 'valence': 4, 'radius': 1.34, 'electronegativity': 2.20, 'thermal_cond': 117.0},
    'Rh': {'mass': 102.91, 'atomic_num': 45, 'valence': 3, 'radius': 1.34, 'electronegativity': 2.28, 'thermal_cond': 150.0},
    'Pd': {'mass': 106.42, 'atomic_num': 46, 'valence': 2, 'radius': 1.37, 'electronegativity': 2.20, 'thermal_cond': 71.8},
    'Ag': {'mass': 107.87, 'atomic_num': 47, 'valence': 1, 'radius': 1.44, 'electronegativity': 1.93, 'thermal_cond': 429.0},
    'Cd': {'mass': 112.41, 'atomic_num': 48, 'valence': 2, 'radius': 1.51, 'electronegativity': 1.69, 'thermal_cond': 96.6},
    'In': {'mass': 114.82, 'atomic_num': 49, 'valence': 3, 'radius': 1.67, 'electronegativity': 1.78, 'thermal_cond': 81.8},
    'Sn': {'mass': 118.71, 'atomic_num': 50, 'valence': 4, 'radius': 1.40, 'electronegativity': 1.96, 'thermal_cond': 66.8},
    'Sb': {'mass': 121.76, 'atomic_num': 51, 'valence': 3, 'radius': 1.40, 'electronegativity': 2.05, 'thermal_cond': 24.4},
    'Te': {'mass': 127.60, 'atomic_num': 52, 'valence': 2, 'radius': 1.42, 'electronegativity': 2.10, 'thermal_cond': 3.0},
    'I': {'mass': 126.90, 'atomic_num': 53, 'valence': 1, 'radius': 1.33, 'electronegativity': 2.66, 'thermal_cond': 0.449},
    'Cs': {'mass': 132.91, 'atomic_num': 55, 'valence': 1, 'radius': 2.65, 'electronegativity': 0.79, 'thermal_cond': 35.9},
    'Ba': {'mass': 137.33, 'atomic_num': 56, 'valence': 2, 'radius': 2.22, 'electronegativity': 0.89, 'thermal_cond': 18.4},
    'La': {'mass': 138.91, 'atomic_num': 57, 'valence': 3, 'radius': 1.87, 'electronegativity': 1.10, 'thermal_cond': 13.4},
    'Ce': {'mass': 140.12, 'atomic_num': 58, 'valence': 3, 'radius': 1.82, 'electronegativity': 1.12, 'thermal_cond': 11.3},
    'Pr': {'mass': 140.91, 'atomic_num': 59, 'valence': 3, 'radius': 1.82, 'electronegativity': 1.13, 'thermal_cond': 12.5},
    'Nd': {'mass': 144.24, 'atomic_num': 60, 'valence': 3, 'radius': 1.81, 'electronegativity': 1.14, 'thermal_cond': 16.5},
    'Sm': {'mass': 150.36, 'atomic_num': 62, 'valence': 3, 'radius': 1.80, 'electronegativity': 1.17, 'thermal_cond': 13.3},
    'Eu': {'mass': 151.96, 'atomic_num': 63, 'valence': 3, 'radius': 1.99, 'electronegativity': 1.20, 'thermal_cond': 13.9},
    'Gd': {'mass': 157.25, 'atomic_num': 64, 'valence': 3, 'radius': 1.79, 'electronegativity': 1.20, 'thermal_cond': 10.5},
    'Tb': {'mass': 158.93, 'atomic_num': 65, 'valence': 3, 'radius': 1.76, 'electronegativity': 1.20, 'thermal_cond': 11.1},
    'Dy': {'mass': 162.50, 'atomic_num': 66, 'valence': 3, 'radius': 1.75, 'electronegativity': 1.22, 'thermal_cond': 10.7},
    'Ho': {'mass': 164.93, 'atomic_num': 67, 'valence': 3, 'radius': 1.74, 'electronegativity': 1.23, 'thermal_cond': 16.2},
    'Er': {'mass': 167.26, 'atomic_num': 68, 'valence': 3, 'radius': 1.73, 'electronegativity': 1.24, 'thermal_cond': 14.5},
    'Tm': {'mass': 168.93, 'atomic_num': 69, 'valence': 3, 'radius': 1.72, 'electronegativity': 1.25, 'thermal_cond': 16.9},
    'Yb': {'mass': 173.05, 'atomic_num': 70, 'valence': 3, 'radius': 1.94, 'electronegativity': 1.10, 'thermal_cond': 38.5},
    'Lu': {'mass': 174.97, 'atomic_num': 71, 'valence': 3, 'radius': 1.72, 'electronegativity': 1.27, 'thermal_cond': 16.4},
    'Hf': {'mass': 178.49, 'atomic_num': 72, 'valence': 4, 'radius': 1.59, 'electronegativity': 1.30, 'thermal_cond': 23.0},
    'Ta': {'mass': 180.95, 'atomic_num': 73, 'valence': 5, 'radius': 1.46, 'electronegativity': 1.50, 'thermal_cond': 57.5},
    'W': {'mass': 183.84, 'atomic_num': 74, 'valence': 6, 'radius': 1.39, 'electronegativity': 2.36, 'thermal_cond': 173.0},
    'Re': {'mass': 186.21, 'atomic_num': 75, 'valence': 7, 'radius': 1.37, 'electronegativity': 1.90, 'thermal_cond': 48.0},
    'Os': {'mass': 190.23, 'atomic_num': 76, 'valence': 4, 'radius': 1.35, 'electronegativity': 2.20, 'thermal_cond': 87.0},
    'Ir': {'mass': 192.22, 'atomic_num': 77, 'valence': 4, 'radius': 1.36, 'electronegativity': 2.20, 'thermal_cond': 147.0},
    'Pt': {'mass': 195.08, 'atomic_num': 78, 'valence': 4, 'radius': 1.39, 'electronegativity': 2.28, 'thermal_cond': 71.6},
    'Au': {'mass': 196.97, 'atomic_num': 79, 'valence': 1, 'radius': 1.44, 'electronegativity': 2.54, 'thermal_cond': 318.0},
    'Hg': {'mass': 200.59, 'atomic_num': 80, 'valence': 2, 'radius': 1.51, 'electronegativity': 2.00, 'thermal_cond': 8.3},
    'Tl': {'mass': 204.38, 'atomic_num': 81, 'valence': 1, 'radius': 1.70, 'electronegativity': 1.62, 'thermal_cond': 46.1},
    'Pb': {'mass': 207.2, 'atomic_num': 82, 'valence': 2, 'radius': 1.75, 'electronegativity': 2.33, 'thermal_cond': 35.3},
    'Bi': {'mass': 208.98, 'atomic_num': 83, 'valence': 3, 'radius': 1.70, 'electronegativity': 2.02, 'thermal_cond': 7.97},
    'Th': {'mass': 232.04, 'atomic_num': 90, 'valence': 4, 'radius': 1.79, 'electronegativity': 1.30, 'thermal_cond': 54.0},
    'U': {'mass': 238.03, 'atomic_num': 92, 'valence': 6, 'radius': 1.56, 'electronegativity': 1.38, 'thermal_cond': 27.5},
}


def parse_formula(formula: str) -> Dict[str, float]:
    """
    Parse a chemical formula string (e.g., 'YBa2Cu3O7' or 'Ba0.2La1.8Cu1O4')
    into a dictionary of element symbols and their stoichiometric coefficients.
    """
    pattern = r'([A-Z][a-z]?)([-+]?[0-9]*\.?[0-9]+)?'
    matches = re.findall(pattern, formula)
    if not matches:
        raise ValueError(f"Could not parse formula: {formula}")
    
    parsed = {}
    for element, count in matches:
        if element not in ELEMENT_DATA:
            raise ValueError(f"Unknown element: {element} in formula {formula}")
        count_val = float(count) if count else 1.0
        parsed[element] = parsed.get(element, 0.0) + count_val
    return parsed


def load_raw_dataset(data_dir: str = "data") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load train.csv and unique_m.csv from the data directory.
    Returns (train_df, unique_df)
    """
    train_path = os.path.join(data_dir, "train.csv")
    unique_path = os.path.join(data_dir, "unique_m.csv")
    
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"train.csv not found at {train_path}. Please run dataset download.")
    
    train_df = pd.read_csv(train_path)
    unique_df = pd.read_csv(unique_path) if os.path.exists(unique_path) else pd.DataFrame()
    
    return train_df, unique_df


def get_feature_and_target(train_df: pd.DataFrame, target_col: str = "critical_temp") -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separate feature matrix X and target vector y from train_df.
    """
    if target_col not in train_df.columns:
        raise KeyError(f"Target column '{target_col}' not in DataFrame columns.")
    
    X = train_df.drop(columns=[target_col])
    y = train_df[target_col]
    return X, y


def synthesize_features_from_formula(formula: str, feature_names: List[str], train_df: pd.DataFrame) -> pd.DataFrame:
    """
    Synthesize the 81 composition-derived features for a given chemical formula string.
    If the formula exists in unique_m.csv / train_df, returns the exact row.
    Otherwise, approximates the statistics (mean, wtd_mean, gmean, entropy, range, std)
    across the constituent elements for all 8 atomic properties.
    """
    parsed = parse_formula(formula)
    total_atoms = sum(parsed.values())
    fractions = {elem: count / total_atoms for elem, count in parsed.items()}
    
    # 8 Base properties modeled in the Superconductivity dataset
    prop_keys = ['mass', 'atomic_num', 'valence', 'radius', 'electronegativity', 'thermal_cond']
    
    # Check if this formula matches an exact entry in unique_m.csv
    data_dir = "data"
    unique_path = os.path.join(data_dir, "unique_m.csv")
    train_path = os.path.join(data_dir, "train.csv")
    if os.path.exists(unique_path) and os.path.exists(train_path):
        unique_df = pd.read_csv(unique_path)
        # Check by material column if present
        if 'material' in unique_df.columns:
            matches = unique_df[unique_df['material'] == formula]
            if not matches.empty:
                train_full = pd.read_csv(train_path)
                match_idx = matches.index[0]
                row = train_full.iloc[[match_idx]][feature_names]
                return row

    # Generate synthetic statistical features matching column schema
    feat_dict = {}
    num_elements = len(parsed)
    feat_dict['number_of_elements'] = float(num_elements)
    
    # Compute statistics for each property type
    for col in feature_names:
        if col == 'number_of_elements':
            continue
        
        # Determine property family from column name
        prop_name = None
        for p in ['atomic_mass', 'atomic_radius', 'electronegativity', 'thermal_conductivity', 'Valence', 'electron_affinity', 'FusionHeat', 'Ionization']:
            if p.lower() in col.lower():
                prop_name = p
                break
        
        # Map to our ELEMENT_DATA keys
        prop_map = {
            'atomic_mass': 'mass',
            'atomic_radius': 'radius',
            'electronegativity': 'electronegativity',
            'thermal_conductivity': 'thermal_cond',
            'Valence': 'valence',
            'electron_affinity': 'electronegativity',
            'FusionHeat': 'thermal_cond',
            'Ionization': 'atomic_num'
        }
        mapped_key = prop_map.get(prop_name, 'mass')
        
        vals = np.array([ELEMENT_DATA[elem][mapped_key] for elem in parsed.keys()])
        weights = np.array([fractions[elem] for elem in parsed.keys()])
        
        # Statistical moments
        if 'wtd_mean' in col:
            feat_dict[col] = float(np.sum(vals * weights))
        elif 'mean' in col and 'gmean' not in col:
            feat_dict[col] = float(np.mean(vals))
        elif 'wtd_gmean' in col:
            feat_dict[col] = float(np.exp(np.sum(weights * np.log(np.maximum(vals, 1e-6)))))
        elif 'gmean' in col:
            feat_dict[col] = float(np.exp(np.mean(np.log(np.maximum(vals, 1e-6)))))
        elif 'wtd_entropy' in col:
            p_i = weights
            feat_dict[col] = float(-np.sum(p_i * np.log(np.maximum(p_i, 1e-6))))
        elif 'entropy' in col:
            p_i = np.ones(num_elements) / num_elements
            feat_dict[col] = float(-np.sum(p_i * np.log(np.maximum(p_i, 1e-6))))
        elif 'wtd_range' in col:
            feat_dict[col] = float(np.ptp(vals) * np.max(weights))
        elif 'range' in col:
            feat_dict[col] = float(np.ptp(vals))
        elif 'wtd_std' in col:
            w_mean = np.sum(vals * weights)
            feat_dict[col] = float(np.sqrt(np.sum(weights * (vals - w_mean) ** 2)))
        elif 'std' in col:
            feat_dict[col] = float(np.std(vals))
        else:
            # Fallback to train_df median if not directly computed
            feat_dict[col] = float(train_df[col].median()) if col in train_df.columns else 0.0

    return pd.DataFrame([feat_dict])[feature_names]
