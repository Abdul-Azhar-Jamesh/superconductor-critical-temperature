"""Full-feature SHAP figures, alongside the focused summaries."""
from pathlib import Path
import matplotlib.pyplot as plt
import shap


def export_full_shap(values, output):
    """Display every feature; contributions use the existing explanation sample."""
    output = Path(output)
    count = len(values.feature_names)
    for plot, stem in [(shap.plots.bar, '03b_shap_mean_bar_all_features'),
                       (shap.plots.beeswarm, '04b_shap_beeswarm_all_features')]:
        plot(values, max_display=count, show=False)
        fig = plt.gcf()
        fig.set_size_inches(16, max(12, count * .35 + 2))
        plt.title(f'SHAP: all {count} features', fontsize=15)
        plt.xlabel('Mean absolute SHAP value (Kelvin)' if plot == shap.plots.bar else 'SHAP value (Kelvin)')
        for extension in ('png', 'pdf'):
            fig.savefig(output / f'{stem}.{extension}', bbox_inches='tight', dpi=150)
        plt.close(fig)
    shap.plots.waterfall(values[0], max_display=count, show=False)
    fig = plt.gcf()
    fig.set_size_inches(18, max(12, count * .35 + 2))
    for extension in ('png', 'pdf'):
        fig.savefig(output / f'05b_shap_waterfall_all_features.{extension}', bbox_inches='tight', dpi=150)
    plt.close(fig)
