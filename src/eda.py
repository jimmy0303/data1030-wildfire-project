import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv('../data/processed/wildfire_dataset.csv', low_memory=False)

order = ['A', 'B', 'C', 'D+']
colors = ['#fd8d3c', '#e6550d', '#b5360a', '#7f2704']   
weather = ['temp_max_mean_7d', 'previous_day_temp_max', 'rh_min_mean_7d', 'previous_day_rh_min',
           'vpd_max_7d', 'et0_sum_7d', 'precipitation_sum_7d', 'dry_days_7d',
           'wind_speed_max_7d', 'wind_gust_max_7d', 'cell_elevation_m']


# 1. target variable: class imbalance 
counts = df['size_class'].value_counts().reindex(order)
fractions = df['size_class'].value_counts(normalize=True).reindex(order)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].pie(counts, labels=[f'{c}  {f:.1%}' for c, f in fractions.items()], colors=colors,
            startangle=20, counterclock=False)
axes[0].set_title('share of fires per size class')
counts.plot.bar(ax=axes[1], color=colors, rot=0)
axes[1].set_xlabel('size class')
axes[1].set_ylabel('number of fires')
axes[1].set_title('number of fires per size class')
plt.savefig('../figures/1_size_class.png', dpi=300, bbox_inches='tight')
plt.close()


# 2. continuous features vs size_class
names = {'temp_max_mean_7d': ('mean max temp., 7 days', '°C'),
         'previous_day_temp_max': ('max temp., day before', '°C'),
         'rh_min_mean_7d': ('mean min humidity, 7 days', '%'),
         'previous_day_rh_min': ('min humidity, day before', '%'),
         'vpd_max_7d': ('max vapour pressure deficit, 7 days', 'kPa'),
         'et0_sum_7d': ('evapotranspiration, 7 days', 'mm'),
         'precipitation_sum_7d': ('total rain, 7 days', 'mm'),
         'dry_days_7d': ('dry days, 7 days', 'days'),
         'wind_speed_max_7d': ('max wind speed, 7 days', 'm/s'),
         'wind_gust_max_7d': ('max wind gust, 7 days', 'm/s'),
         'cell_elevation_m': ('elevation', 'm')}

def size_boxplots(cols, nrows, ncols, figsize, headline, filename):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = axes.ravel()
    for ax, col in zip(axes, cols):
        bp = df.boxplot(column=col, by='size_class', ax=ax, showfliers=False, patch_artist=True,
                        return_type='dict', color={'medians': 'white'})[col]
        for box, color in zip(bp['boxes'], colors):
            box.set_facecolor(color)
        ax.set_title(names[col][0])
        ax.set_ylabel(names[col][1])
        ax.set_xlabel('size class')
    for ax in axes[len(cols):]:
        ax.axis('off')
    fig.suptitle(headline, fontweight='bold')
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

with plt.rc_context({'font.size': 16}):
    size_boxplots(['previous_day_temp_max', 'rh_min_mean_7d', 'precipitation_sum_7d', 'wind_speed_max_7d'],
                  1, 4, (20, 5.5), 'Larger fires follow hotter, drier weeks',
                  '../figures/2_boxplots.png')
    size_boxplots(weather, 3, 4, (20, 14), 'All continuous features by size class (outliers hidden)',
                  '../figures/2_boxplots_all.png')


# 3. categorical features vs size_class
df['fuel_group'] = df['fuel_group'].fillna('Missing')
df['landowner_category'] = df['landowner_category'].fillna('Missing')

def class_share(col):
    count_matrix = df.groupby([col, 'size_class']).size().unstack(fill_value=0)[order]
    count_matrix = count_matrix[count_matrix.sum(axis=1) >= 300]   # drop tiny categories
    return count_matrix.div(count_matrix.sum(axis=1), axis=0).sort_values('D+')

with plt.rc_context({'font.size': 16}):
    share = class_share('state')
    share.index = share.index.str.replace('US-', '')
    fig, ax = plt.subplots(figsize=(11, 7))
    share.plot(kind='barh', stacked=True, ax=ax, color=colors, width=0.8)
    ax.set_xlabel('fraction of fires')
    ax.set_ylabel('state (sorted by share of D+ fires)')
    ax.set_title('Idaho and Wyoming have the most 100+ acre fires', fontweight='bold')
    ax.legend(title='size class', bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('../figures/3_categorical.png', dpi=300, bbox_inches='tight')
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    for ax, col, title in zip(axes, ['fire_cause', 'landowner_category', 'fuel_group'],
                              ['fire cause', 'landowner', 'fuel group']):
        class_share(col).plot(kind='barh', stacked=True, ax=ax, color=colors, legend=False, width=0.8)
        ax.set_title(title)
        ax.set_xlabel('fraction of fires')
        ax.set_ylabel('')
    axes[2].legend(title='size class', bbox_to_anchor=(1.02, 1), loc='upper left')
    fig.suptitle('Fields not used as features (not known at discovery)', fontweight='bold')
    plt.tight_layout()
    plt.savefig('../figures/3_categorical_not_used.png', dpi=300, bbox_inches='tight')
    plt.close()


# 4. temporal patterns 
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
df['month'].value_counts().sort_index().plot.bar(ax=axes[0], color=colors[1], rot=0)
axes[0].set_xlabel('month')
axes[0].set_ylabel('number of fires')
axes[0].set_title('fires per month')
for ax, col in zip(axes[1:], ['month', 'year']):
    count_matrix = df.groupby([col, 'size_class']).size().unstack()[order]
    count_matrix_norm = count_matrix.div(count_matrix.sum(axis=1), axis=0)
    count_matrix_norm.plot(kind='bar', stacked=True, ax=ax, color=colors, rot=0, legend=False)
    ax.set_ylabel('fraction of fires')
    ax.set_title(f'size class balance per {col}')
axes[2].legend(title='size class', bbox_to_anchor=(1.02, 1), loc='upper left')
plt.tight_layout()
plt.savefig('../figures/4_temporal.png', dpi=300, bbox_inches='tight')
plt.close()
