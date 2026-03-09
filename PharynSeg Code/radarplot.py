import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Circle
from matplotlib.projections.polar import PolarAxes
from matplotlib.projections import register_projection


# -------------------------- 1. Radar Chart Projection Definition --------------------------
def radar_factory(num_vars, frame='circle'):
    theta = np.linspace(0, 2 * np.pi, num_vars, endpoint=False)

    class RadarAxes(PolarAxes):
        name = 'radar'

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.set_theta_zero_location('N')
            self.set_theta_direction(-1)

        def fill(self, *args, closed=True, **kwargs):
            return super().fill(closed=closed, *args, **kwargs)

        def plot(self, *args, **kwargs):
            lines = super().plot(*args, **kwargs)
            for line in lines:
                self._close_line(line)
            return lines

        def _close_line(self, line):
            x, y = line.get_data()
            if len(x) == num_vars:
                line.set_data(np.append(x, x[0]), np.append(y, y[0]))

        def set_varlabels(self, labels):
            # Only set labels, style is not supported → Set style manually later
            self.set_thetagrids(np.degrees(theta), labels)

        def _gen_axes_patch(self):
            return Circle((0.5, 0.5), 0.5)

        def _gen_axes_spines(self):
            return {}

    register_projection(RadarAxes)
    return theta


# -------------------------- 2. Main plotting function --------------------------
def plot_model_radar(excel_path):
    df = pd.read_excel(excel_path, sheet_name='Sheet3')
    required_cols = ['Model Name', 'Epiglottis', 'Piriform fossa', 'Throat', 'Vocal cords (open)', 'Vocal cords (close)']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column in Excel: {col}")

    chinese_organ_cols = [ 'Epiglottis', 'Piriform fossa', 'Throat', 'Vocal cords (open)', 'Vocal cords (close)']
    english_organ_labels = [
        'Epiglottis',
        'Piriform Sinus',
        'Larynx',
        'Vocal Cord (Open)',
        'Vocal Cord\n(Closed)'
    ]

    num_organs = len(chinese_organ_cols)
    models = df['Model Name'].tolist()
    dice_data = df[chinese_organ_cols].values

    # ---------- Style Configuration ----------
    plt.rcParams.update({
        "font.family": ["Arial", "SimHei"],
        "figure.dpi": 300,
        "axes.edgecolor": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False
    })

    # ---------- Color scheme ----------
    green_colors = [
        '#D9F0A3', '#A6D96A', '#66BD63', '#1A9850', '#006837',
        '#B8E186', '#7FBC41', '#4DAF4A', '#225EA8', '#0C2C84'
    ]
    model_colors = [green_colors[i % len(green_colors)] for i in range(len(models))]
    model_color_map = dict(zip(models, model_colors))

    # ---------- Register projection ----------
    theta = radar_factory(num_organs, frame='circle')

    # ---------- Create canvas ----------
    fig, ax = plt.subplots(figsize=(11, 10), subplot_kw=dict(projection='radar'))

    # ---------- Plotting ----------
    for i, model in enumerate(models):
        ax.plot(theta, dice_data[i], color=model_color_map[model], linewidth=2.0, label=model)
        ax.fill(theta, dice_data[i], facecolor=model_color_map[model], alpha=0.12)

    # ---------- Axes: Set labels first, then manually set styles ----------
    ax.set_varlabels(english_organ_labels)  # Only pass labels

    # Key: Manually set the styles of organ labels (font, color, size)
    for label in ax.get_xticklabels():
        label.set_fontfamily('Arial')
        label.set_fontsize(12)  # Increase font size by 2 points
        label.set_weight('bold')  # Bold font
        label.set_color('#333333')   # Darken font color
        label.set_weight('normal')  # Reset font weight to normal

    # Special handling: Move 'Vocal Cord (Closed)' label outward
    for label in ax.get_xticklabels():
        if 'Closed' in label.get_text():
            x, y = label.get_position()
            label.set_position((x, y * 1.18))
            label.set_ha('center')
            label.set_va('center')
            break

    # ---------- Y-axis ticks ----------
    ax.set_ylim(0.2, 1.0)
    ax.set_yticks(np.arange(0.3, 1.01, 0.1))
    ax.set_yticklabels([f'{x:.1f}' for x in np.arange(0.3, 1.01, 0.1)],
                       fontsize=9, fontfamily='Arial', color='#333333')

    # ---------- Grid lines (darkened) ----------
    ax.set_rgrids(np.arange(0.3, 1.01, 0.1))
    for grid_line in ax.yaxis.get_gridlines():
        grid_line.set_linestyle('-')
        grid_line.set_color('#A0A0A0')
        grid_line.set_linewidth(0.7)

    # ---------- Legend ----------
    ax.legend(
        loc='lower left',
        bbox_to_anchor=(1.02, 0.0),
        fontsize=9,
        title='Model',
        title_fontsize=10,
        frameon=True,
        edgecolor='#CCCCCC',
        framealpha=0.9,
        labelspacing=0.5
    )

    # ---------- Adjust plot margins ----------
    plt.subplots_adjust(left=0.15, right=0.68, top=0.85, bottom=0.12)

    # ---------- Save figures ----------
    plt.savefig('green_scientific_radar_MU.pdf', dpi=300, bbox_inches='tight', pad_inches=0.3)
    plt.savefig('green_scientific_radar_MU.png', dpi=300, bbox_inches='tight', pad_inches=0.3)
    plt.show()


# -------------------------- 3. Execution --------------------------
if __name__ == '__main__':
    excel_path = r"D:\python\SegView\demo.xlsx"
    plot_model_radar(excel_path)