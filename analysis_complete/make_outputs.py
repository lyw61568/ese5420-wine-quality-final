"""Create paper figures and tables from saved experiment outputs."""
from pathlib import Path
import os
import json
import shutil
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(HERE.parent / 'tmp/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = HERE / 'results'
FIG = HERE / 'figures'
FIG.mkdir(exist_ok=True)
COLORS = {'LR': '#245e86', 'RF': '#bd641f', 'Majority': '#929fa6'}
NAMES = {'LR': 'Logistic regression', 'RF': 'Random forest', 'Majority': 'Majority class'}
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.bbox': 'tight', 'figure.dpi': 140})

def main():
    curves = pd.read_csv(OUT / 'learning_curves.csv')
    grouped = curves.groupby(['model', 'fraction']).agg(n=('n','mean'), error=('validation_error','mean'),
                                                       sd=('validation_error','std'), train_error=('train_error','mean')).reset_index()
    grouped.to_csv(OUT / 'learning_curve_summary.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))
    for name in ['LR', 'RF']:
        g = grouped[grouped.model==name]
        axes[0].errorbar(g.n, g.error*100, yerr=g.sd*100, marker='o', capsize=3,
                         color=COLORS[name], label=NAMES[name])
        axes[1].plot(g.n, g.train_error*100, marker='o', color=COLORS[name], label=NAMES[name])
    axes[0].set(title='(a) Outer validation', xlabel='Training wines per outer fold', ylabel='Classification error (%)')
    axes[1].set(title='(b) Error on the fitting subset', xlabel='Training wines per outer fold', ylabel='Classification error (%)')
    for ax in axes:
        ax.grid(alpha=0.18)
        ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(FIG / f'learning_curves.{ext}', dpi=200)
    plt.close(fig)
    metrics = pd.concat([pd.read_csv(OUT / f'{s}_metrics.csv') for s in ['validation','test']])
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.35), sharey=True)
    for ax, stage, title in zip(axes,['validation','test'],['Nested validation (n = 1,087)','Final test (n = 272)']):
        frame = metrics[metrics.stage==stage].set_index('model').loc[['Majority','LR','RF']]
        y = frame.error.to_numpy()*100
        low, high = frame.ci_low.to_numpy()*100, frame.ci_high.to_numpy()*100
        ax.bar(range(3), y, color=[COLORS[m] for m in frame.index], width=0.55)
        ax.errorbar(range(3),y,yerr=np.vstack([y-low,high-y]),fmt='none',color='#26343e',capsize=4)
        for i, val in enumerate(y):
            ax.text(i, high[i]+1, f'{val:.2f}%', ha='center', fontsize=9)
        ax.set(title=title, xticks=range(3),xticklabels=['Majority','Logistic','Forest'],ylim=(0,61))
        ax.grid(axis='y',alpha=.18)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Classification error (%)')
    fig.tight_layout()
    for ext in ['png','pdf']:
        fig.savefig(FIG / f'model_comparison.{ext}',dpi=200)
    plt.close(fig)
    confusion = json.loads((OUT / 'test_confusion.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.8))
    for ax, name in zip(axes, ['LR', 'RF']):
        matrix = np.array(confusion[name])
        ax.imshow(matrix, cmap='Blues',vmin=0,vmax=max(np.max(confusion[n]) for n in ['LR','RF']))
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(matrix[i,j]), ha='center', va='center',
                        color='white' if matrix[i,j]>70 else '#172c3d',fontsize=12)
        ax.set(title=NAMES[name],xlabel='Predicted class',ylabel='True class',xticks=[0,1],yticks=[0,1])
    fig.tight_layout()
    for ext in ['png','pdf']:
        fig.savefig(FIG / f'confusion_matrices.{ext}', dpi=200)
    plt.close(fig)
    print(grouped.to_string(index=False))
    print(metrics.to_string(index=False))
    import importlib.util
    spec = importlib.util.spec_from_file_location('extra_paper_figures', HERE / 'make_extra_figures.py')
    extra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extra)
    extra.main()
    for name in ['learning_curves.pdf', 'confusion_matrices.pdf', 'model_comparison.pdf']:
        shutil.copy2(FIG / name, HERE / 'overleaf' / name)

if __name__=='__main__':
    main()
