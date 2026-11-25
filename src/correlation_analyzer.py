"""
Correlation Analyzer Module for Materials Property Prediction System.
Implements:
1. Pearson correlation calculation between all 81 material features and critical_temp (mirroring Paper Section 3.2).
2. Top positive & negative feature ranking.
3. Publication-quality heatmap generation (mirroring Paper Figure 11).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, List, Optional


class CorrelationAnalyzer:
    """
    Analyzes linear dependencies between material descriptors and target property.
    """
    def __init__(self, target_col: str = "critical_temp"):
        self.target_col = target_col
        self.corr_series: Optional[pd.Series] = None
        self.full_corr_matrix: Optional[pd.DataFrame] = None

    def fit(self, df: pd.DataFrame) -> "CorrelationAnalyzer":
        """
        Compute Pearson correlation matrix and feature-to-target correlations.
        """
        if self.target_col not in df.columns:
            raise KeyError(f"Target column '{self.target_col}' not found in dataframe.")
        
        # Calculate full Pearson correlation
        self.full_corr_matrix = df.corr(method="pearson")
        self.corr_series = self.full_corr_matrix[self.target_col].drop(index=[self.target_col])
        return self

    def get_top_correlated_features(self, top_k: int = 15) -> Tuple[pd.Series, pd.Series]:
        """
        Return top K positively and negatively correlated features with the target property.
        """
        if self.corr_series is None:
            raise RuntimeError("CorrelationAnalyzer must be fitted before retrieving correlations.")
        
        sorted_corr = self.corr_series.sort_values(ascending=False)
        top_pos = sorted_corr.head(top_k)
        top_neg = sorted_corr.tail(top_k)
        return top_pos, top_neg

    def get_ranked_correlation_df(self) -> pd.DataFrame:
        """
        Return all features ranked by absolute correlation magnitude.
        """
        if self.corr_series is None:
            raise RuntimeError("CorrelationAnalyzer must be fitted before retrieving correlations.")
        
        df_ranked = pd.DataFrame({
            "feature": self.corr_series.index,
            "pearson_correlation": self.corr_series.values,
            "abs_correlation": np.abs(self.corr_series.values)
        }).sort_values(by="abs_correlation", ascending=False).reset_index(drop=True)
        df_ranked["correlation_rank"] = df_ranked.index + 1
        return df_ranked

    def plot_heatmap(
        self,
        df: pd.DataFrame,
        top_k: int = 14,
        output_path: str = "outputs/01_correlation_heatmap.png",
        figsize: Tuple[int, int] = (12, 10)
    ) -> str:
        """
        Generate and save publication-quality Pearson correlation heatmap matching Paper Figure 11.
        """
        if self.corr_series is None:
            self.fit(df)
            
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Select top k features by absolute correlation with target plus the target itself
        top_feats = self.corr_series.abs().sort_values(ascending=False).head(top_k).index.tolist()
        cols_to_plot = [self.target_col] + top_feats
        
        sub_corr = df[cols_to_plot].corr(method="pearson")
        
        # Custom clean formatting for feature labels
        def format_label(col: str) -> str:
            lbl = col.replace('_', ' ')
            if len(lbl) > 28:
                lbl = lbl[:26] + '..'
            return lbl
        
        labels = [format_label(c) for c in cols_to_plot]
        
        # Set up figure
        plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
        fig, ax = plt.subplots(figsize=figsize, dpi=300)
        
        # Diverging colormap matching paper's visual scheme (coolwarm / RdBu)
        cmap = sns.diverging_palette(240, 10, as_cmap=True)
        
        mask = np.triu(np.ones_like(sub_corr, dtype=bool), k=1) # show lower triangle and diagonal
        
        sns.heatmap(
            sub_corr,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap="vlag",
            vmin=-1.0,
            vmax=1.0,
            square=True,
            linewidths=0.75,
            cbar_kws={"shrink": 0.8, "label": "Pearson Correlation Coefficient (r)"},
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
            annot_kws={"size": 8, "weight": "bold"}
        )
        
        ax.set_title(
            f"Pearson Correlation Matrix of Top Material Features with {self.target_col.replace('_', ' ').title()}\n"
            f"(Mirrors Base Paper Figure 11 Analysis)",
            fontsize=13,
            fontweight="bold",
            pad=15
        )
        
        plt.xticks(rotation=45, ha="right", fontsize=9)
        plt.yticks(rotation=0, fontsize=9)
        plt.tight_layout()
        
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def export_full_matrix(self, output_dir: str) -> str:
        """Export every fitted column in original order as PNG, vector PDF, CSV."""
        if self.full_corr_matrix is None:
            raise RuntimeError("Fit CorrelationAnalyzer before exporting the matrix.")
        os.makedirs(output_dir, exist_ok=True)
        matrix = self.full_corr_matrix
        stem = os.path.join(output_dir, "01b_full_correlation_matrix")
        matrix.to_csv(stem + ".csv", index_label="feature")
        fig, ax = plt.subplots(figsize=(30, 28))
        sns.heatmap(matrix, ax=ax, cmap="vlag", vmin=-1, vmax=1, center=0,
                    square=True, annot=False, linewidths=0,
                    xticklabels=list(matrix.columns), yticklabels=list(matrix.index),
                    cbar_kws={"shrink": .65, "label": "Pearson correlation (r)"},
                    rasterized=True)
        ax.tick_params(axis="both", labelsize=7, length=0)
        plt.setp(ax.get_xticklabels(), rotation=90)
        plt.setp(ax.get_yticklabels(), rotation=0)
        ax.set_title(f"Full Pearson correlation matrix: {len(matrix)-1} features + {self.target_col}\n"
                     "Training partition only; exact values available in the accompanying CSV",
                     fontsize=17, pad=20)
        fig.tight_layout()
        fig.savefig(stem + ".png", dpi=200, bbox_inches="tight")
        fig.savefig(stem + ".pdf", bbox_inches="tight")
        plt.close(fig)
        return stem + ".png"
