import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# -------------------------- 1. Data Loading and Preprocessing --------------------------
excel_path = r"D:\python\SegView\demo.xlsx"

# Read Sheet3 (original Sheet2 annotation was inconsistent with code)
df = pd.read_excel(excel_path, sheet_name='Sheet3')
df = df.iloc[1:].reset_index(drop=True)
df.columns = ['Model Name', 'DSC', 'IOU', 'HD', 'Epiglottis', 'Piriform Sinus', 'Larynx', 'Vocal Cord (Open)', 'Vocal Cord (Closed)']

# Model series mapping
series_mapping = {
    'U-Net': 'U-Net Series', 'UNet++': 'U-Net Series', 'SegNet': 'U-Net Series',
    'UNext': 'U-Net Series', 'DCSAUnet': 'U-Net Series', 'nnUnetv2': 'U-Net Series',
    'FPN': 'Multi-scale Series', 'DeeplabV3plus': 'Multi-scale Series', 'BiseNetV2': 'Multi-scale Series',
    'TransUNet': 'Transformer Series', 'MobileUViT': 'Transformer Series', 'Swin-Unet': 'Transformer Series'
}

# Use specified colors
color_mapping = {
    'U-Net Series': "#FFF8CA",
    'Multi-scale Series': "#D9CDE5",
    'Transformer Series': "#5C99C5"
}

df['Model Series'] = df['Model Name'].map(series_mapping)
df['Color'] = df['Model Series'].map(color_mapping)

# Convert to long format for scatter plot
melted_scatter = df.melt(
    id_vars=['Model Name', 'Model Series', 'Color'],
    value_vars=['Epiglottis', 'Piriform Sinus', 'Larynx', 'Vocal Cord (Open)', 'Vocal Cord (Closed)'],
    var_name='Organ',
    value_name='DSC_Value'
)

# Organ name English translation (removed redundant mapping as columns are already English)
organ_english = {
    'Epiglottis': 'Epiglottis',
    'Piriform Sinus': 'Piriform Sinus',
    'Larynx': 'Larynx',
    'Vocal Cord (Open)': 'Vocal Cord (Open)',
    'Vocal Cord (Closed)': 'Vocal Cord (Closed)'
}
melted_scatter['Organ'] = melted_scatter['Organ'].map(organ_english)

# Fixed order
organ_order = ['Epiglottis', 'Piriform Sinus', 'Larynx', 'Vocal Cord (Open)', 'Vocal Cord (Closed)']
series_order = ['U-Net Series', 'Multi-scale Series', 'Transformer Series']
melted_scatter['Organ'] = pd.Categorical(melted_scatter['Organ'], categories=organ_order, ordered=True)
melted_scatter['Model Series'] = pd.Categorical(melted_scatter['Model Series'], categories=series_order, ordered=True)

# Box plot data
melted_box = melted_scatter[['Model Series', 'Organ', 'DSC_Value']].copy()

# -------------------------- 2. Plot Style Configuration --------------------------
plt.rcParams["figure.dpi"] = 300
plt.rcParams["font.sans-serif"] = ["Arial"]
plt.rcParams["axes.edgecolor"] = "black"
plt.rcParams["grid.color"] = "lightgray"
plt.rcParams["grid.linestyle"] = "-"
plt.rcParams["axes.grid.axis"] = "y"

palette = ["#FFF8CA", "#D9CDE5", "#5C99C5"]  # Box plot color palette

# -------------------------- 3. Plot Box Plot + Scatter Plot --------------------------
plt.figure(figsize=(22, 10))
ax = plt.gca()

sns.boxplot(
    x='Organ',
    y='DSC_Value',
    hue='Model Series',
    data=melted_box,
    palette=palette,
    showfliers=False,
    boxprops=dict(linewidth=1.2, edgecolor='black'),
    whiskerprops=dict(linewidth=1.2, color='black'),
    medianprops=dict(linewidth=1.5, color='black'),
    capprops=dict(linewidth=1.2, color='black'),
    ax=ax
)

# Scatter plot
offset_mapping = {'U-Net Series': -0.25, 'Multi-scale Series': 0, 'Transformer Series': 0.25}
for series in series_order:
    series_data = melted_scatter[melted_scatter['Model Series'] == series]
    x_pos = [organ_order.index(org) + offset_mapping[series] for org in series_data['Organ']]
    ax.scatter(
        x=x_pos,
        y=series_data['DSC_Value'],
        color=color_mapping[series],
        edgecolors='black',
        linewidth=0.5,
        s=20,
        marker='o',
        alpha=0.8,
        zorder=3
    )

# -------------------------- 4. X-axis Ticks and Organ Labels --------------------------
org_pos = np.arange(len(organ_order))

# Set xticks to organ center positions
ax.set_xticks(org_pos)
ax.set_xticklabels(organ_order, fontsize=20, fontweight='bold')
ax.tick_params(axis='x', which='major', length=8, width=1.2, color='black', direction='out')

# Top outer tick lines
sub_ticks = []
for pos in org_pos:
    sub_ticks.extend([pos - 0.25, pos, pos + 0.25])
ax.spines['top'].set_visible(True)
ax.spines['top'].set_color('black')
ax.spines['top'].set_linewidth(1.2)
for tick in sub_ticks:
    ax.vlines(x=tick, ymin=1.0, ymax=1.02, color='black', linewidth=1.2, clip_on=False)

# Vertical separator lines between organs
for i in range(1, len(organ_order)):
    ax.axvline(x=org_pos[i] - 0.5, color='black', linewidth=1.5, linestyle='-', ymin=0, ymax=1.02)

# -------------------------- 5. Y-axis Configuration --------------------------
ax.grid(axis='y', linestyle='-', color='lightgray', linewidth=0.8)
ax.set_ylim(0.2, 1.0)  # Y-axis starts from 0.2 (original comment had typo: 0.3)
y_ticks = np.arange(0.3, 1.1, 0.1)
ax.set_yticks(y_ticks)
ax.set_yticklabels([f'{x:.1f}' for x in y_ticks], fontsize=11)

# -------------------------- 6. Other Configurations --------------------------
ax.set_xlabel('')
ax.set_ylabel('DSC', fontsize=18, fontweight='bold', labelpad=10)

handles, labels = ax.get_legend_handles_labels()
by_label = dict(zip(labels, handles))
ax.legend(
    by_label.values(),
    by_label.keys(),
    title='Model Series',
    title_fontsize=18,
    fontsize=20,
    loc='lower right',
    frameon=True,
    edgecolor='black'
)

plt.subplots_adjust(bottom=0.18, top=0.90)
plt.savefig('dsc_boxplot_with_small_scatter.png', dpi=300, bbox_inches='tight')
plt.show()