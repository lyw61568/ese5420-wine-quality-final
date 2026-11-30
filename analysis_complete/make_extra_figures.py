from pathlib import Path
import os,json
os.environ['MPLCONFIGDIR']=str(Path.cwd()/'tmp/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
root=Path(__file__).resolve().parent

def main():
    fig,ax=plt.subplots(figsize=(7.2,1.85))
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    positions=[(.015,.30,.22,.57),(.275,.30,.22,.57),(.535,.30,.22,.57),(.795,.30,.19,.57)]
    labels=['UCI red wine\n1,599 raw rows\n1,359 unique rows','Training: 1,087\nNested five-fold CV\nLearning curves','Freeze settings\nLR: C = 0.01\nRF: sqrt, leaf = 1','Test: 272\nPaired interval\nPermutation test']
    for i,((x,y,w,h),label) in enumerate(zip(positions,labels)):
     ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008',facecolor='#edf3f6' if i!=3 else '#f7eee5',edgecolor='#6b7b86',linewidth=1))
     ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=9.2,linespacing=1.6)
     if i<3:
      nextx=positions[i+1][0]
      ax.add_patch(FancyArrowPatch((x+w+.005,y+h/2),(nextx-.008,y+h/2),arrowstyle='-|>',mutation_scale=11,color='#536876',linewidth=1.2))
    ax.annotate('',xy=(.89,.285),xytext=(.125,.285),arrowprops={'arrowstyle':'->','connectionstyle':'angle,angleA=-90,angleB=180,rad=8','color':'#9a6a3a','linewidth':1.1})
    ax.text(.50,.09,'Stratified 20% test partition reserved until settings are fixed',ha='center',fontsize=8.8,color='#754c2a',bbox={'facecolor':'white','edgecolor':'none','pad':2})
    fig.subplots_adjust(left=.015,right=.985,bottom=.05,top=.99)
    fig.savefig(root/'overleaf/experiment_flow.pdf',bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.1,2.0))
    for y,stage,color in [(1,'validation','#245e86'),(0,'test','#bd641f')]:
     r=json.loads((root/f'results/{stage}_paired.json').read_text())
     g,lo,hi=[100*r[k] for k in ['gap_LR_minus_RF','ci_low','ci_high']]
     ax.errorbar(g,y,xerr=[[g-lo],[hi-g]],fmt='o',color=color,capsize=5,markersize=6)
     ax.text(8.65,y,f'{g:.2f} pp\n[{lo:.2f}, {hi:.2f}]',va='center',fontsize=9)
    ax.axvline(0,color='#697882',linewidth=1,linestyle='--')
    ax.set(yticks=[0,1],yticklabels=['Test (272)','Validation (1,087)'],ylim=(-.65,1.65),xlim=(-2.7,12.2),xlabel='LR error minus RF error (percentage points)')
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15)
    ax.set_xticks([-2,0,2,4,6,8]);fig.tight_layout()
    fig.savefig(root/'overleaf/paired_difference.pdf',bbox_inches='tight')
    plt.close(fig)

if __name__ == '__main__':
    main()
