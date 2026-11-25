"""
Preprocessor Module for Materials Property Prediction System.
Implements:
1. KNN Imputation safety net (mirroring Paper Section 2.2).
2. Min-Max Normalization to [0, 1] range (mirroring Paper Equation 1).
3. 80/20 Train-Test split and 5-Fold Cross Validation partitions.
"""

import os
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, List, Generator
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, KFold


class MaterialsPreprocessor:
    """
    Handles end-to-end data preprocessing adhering strictly to the research paper methodology.
    """
    def __init__(self, n_neighbors: int = 5, test_size: float = 0.2, random_state: int = 42, n_splits: int = 5):
        self.n_neighbors = n_neighbors
        self.test_size = test_size
        self.random_state = random_state
        self.n_splits = n_splits
        
        self.imputer = KNNImputer(n_neighbors=self.n_neighbors, weights="uniform")
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.feature_names: List[str] = []
        self.is_fitted: bool = False

    def fit(self, X: pd.DataFrame) -> "MaterialsPreprocessor":
        """
        Fit KNN Imputer and Min-Max Scaler on training feature matrix.
        """
        self.feature_names = list(X.columns)
        X_imp = self.imputer.fit_transform(X)
        self.scaler.fit(X_imp)
        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transform feature matrix using fitted KNN Imputer and Min-Max Scaler.
        Returns numpy array scaled to [0, 1].
        """
        if not self.is_fitted:
            raise RuntimeError("MaterialsPreprocessor must be fitted before calling transform.")
        
        # Ensure column order matches
        if isinstance(X, pd.DataFrame):
            X_ordered = X[self.feature_names]
        else:
            X_ordered = pd.DataFrame(X, columns=self.feature_names)
            
        X_imp = self.imputer.transform(X_ordered)
        X_scaled = self.scaler.transform(X_imp)
        return X_scaled

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Fit and transform feature matrix.
        """
        return self.fit(X).transform(X)

    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        """
        Inverse min-max scaling back to original physical units.
        """
        if not self.is_fitted:
            raise RuntimeError("MaterialsPreprocessor must be fitted before calling inverse_transform.")
        return self.scaler.inverse_transform(X_scaled)

    def split_train_test(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
        """
        Split raw X and y into 80% train and 20% test sets, then apply preprocessing.
        Returns (X_train_scaled, X_test_scaled, y_train, y_test, X_train_raw, X_test_raw)
        """
        self.feature_names = list(X.columns)
        
        X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, shuffle=True
        )
        
        # Fit scaler ONLY on train set to prevent data leakage
        self.fit(X_train_raw)
        X_train_scaled = self.transform(X_train_raw)
        X_test_scaled = self.transform(X_test_raw)
        
        y_train = np.array(y_train_raw, dtype=np.float32)
        y_test = np.array(y_test_raw, dtype=np.float32)
        
        return X_train_scaled, X_test_scaled, y_train, y_test, X_train_raw, X_test_raw

    def get_cv_folds(
        self, X_scaled: np.ndarray, y: np.ndarray
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate 5-fold cross-validation train/validation index splits (matching Paper Section 2.6).
        """
        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        for train_idx, val_idx in kf.split(X_scaled, y):
            yield train_idx, val_idx

    def save(self, filepath: str = "saved_models/preprocessor.joblib") -> None:
        """
        Save fitted preprocessor state.
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath: str = "saved_models/preprocessor.joblib") -> "MaterialsPreprocessor":
        """
        Load fitted preprocessor state from file.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Preprocessor file not found at {filepath}")
        return joblib.load(filepath)
