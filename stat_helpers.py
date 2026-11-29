from scipy import stats
from statannotations.Annotator import Annotator
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

def plot_pct_graph(
    d, pr_vals, ax, cp_kw, sp_kw,
    vars=['area', 'pct'], dodge=True
): 
    x, y = vars
    groups=['Male', 'Female']
    hue_order = groups
    order=['Red', 'Orange', 'Green', 'Yellow']
    
    g = sns.barplot(
        data=d,
        ax=ax,
        x=x,
        y=y,
        hue='group',
        hue_order=hue_order,
        **cp_kw
    )
    
    h = sns.stripplot(
        data=d,
        ax=ax,
        x=x,
        y=y,
        hue='group',
        hue_order=hue_order,
        dodge=dodge,
        **sp_kw
    )



    annot_params=dict(
        data=d,
        x=x,
        y=y,
        hue='group',
        hue_order=hue_order,
        order=order,
        dodge=dodge
    )

    pairs = [ [(color, groups[0]), (color, groups[1])] for color in order ]
    
    p, r = pr_vals
    if type(p) != list:
        p = [p]; r = [r]
        pairs = [(groups[0], groups[1])]
        annot_params['order'] = hue_order
    
    p = [ f"p={val:.2f}" for val in p ]
    r = [ f"r={abs(val):.2f}" for val in r ]

    text = [ '\n'.join(vals) for vals in zip(p, r) ] 
    
    annot = Annotator(ax, pairs, plot='barplot', **annot_params)
    annot.set_custom_annotations(text)
    annot.annotate()

def plot_cbars(d, ax, hp_kw):
    gp = d.groupby(['group', 'area'], as_index=False).mean()
    
    g = sns.histplot(
        data=gp,
        ax=ax,
        x='group',
        hue='area',
        weights='pct',
        multiple='stack',
        **hp_kw
    )
    #ax.bar_label(ax.containers[-1], fmt='Mean:\n%.2f', label_type='center')
    for i, c in enumerate(ax.containers):
        mean = np.mean(c.datavalues)

        args = dict(
                label_type='center',
                padding=0,
                fontsize=8
                )

        if mean < 5:
            args['label_type'] = 'edge'
            args['padding'] = 3

        ax.bar_label(
            c,
            fmt='%.2f%%',
            **args
        )

def get_col_stats(male, female):
    U_stat, p_value = stats.mannwhitneyu(
            male, female,
            alternative='greater',
            method='exact'
    )

    nm, nf = len(male), len(female)
    r_effect = 1 - (2 * U_stat) / (nm * nf)

    return U_stat, p_value, r_effect

def get_stats(df, cols, groups):
    print(cols)
    print(groups)

    rows = []
    for col in cols:
        male, female = [ df.loc[df.group == group, col] for group in groups ]

        U, p, r = get_col_stats(male, female)

        series = pd.Series(name=col)

        series['U'] = U
        series['p'] = p
        series['r'] = r

        rows.append(series)

    df_stat = pd.DataFrame(rows)

    return df_stat
