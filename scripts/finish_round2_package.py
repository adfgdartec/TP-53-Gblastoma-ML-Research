#!/usr/bin/env python3
"""Emit controlled Round-2 tables, figure, and poster package from audited JSON."""
from __future__ import annotations
import json, shutil, subprocess, fitz
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; A=ROOT/'reports/cpu-run/audit'; P=ROOT/'reports/poster'
C={'dg':'#4b6d60','mg':'#88a5a2','lg':'#cfe0e3','ds':'#495362','ms':'#8997a2','ls':'#d1dfe6'}
plt.rcParams.update({'font.family':'serif','text.color':C['ds'],'axes.labelcolor':C['ds'],'axes.edgecolor':C['ds'],'xtick.color':C['ds'],'ytick.color':C['ds'],'pdf.fonttype':42})
def j(n): return json.loads((A/n).read_text())
def tex(path, cols, rows, source):
    f=lambda x:'--' if x is None else (f'{x:.3g}' if isinstance(x,float) else str(x)).replace('_','\\_')
    path.write_text('% source: '+source+'\n\\begin{tabular}{l'+'r'*(len(cols)-1)+'}\n\\toprule\n'+' & '.join(v for _,v in cols)+' \\\\n\\midrule\n'+'\n'.join(' & '.join(f(r.get(k)) for k,_ in cols)+' \\\\' for r in rows)+'\n\\bottomrule\n\\end{tabular}\n')
def main():
    controlled=j('cross_disease_controlled.json'); backbone=j('backbone_comparison.json'); paper=j('paper_ready_numbers.json')
    rows=controlled['tab_cross_disease_controlled']
    tex(A/'tab_cross_disease.tex',[('disease','Disease'),('scored_genes','Genome-wide genes'),('genome_wide_fold_spread','Genome-wide spread'),('size_matched_n','Subset n'),('size_matched_median','Matched median'),('size_matched_ci_2_5','95% low'),('size_matched_ci_97_5','95% high'),('r2_vs_r3_jaccard','R2/R3 Jaccard')],rows,'reports/cpu-run/audit/cross_disease_controlled.json')
    states=['AC','MES','NPC','OPC']; tb=backbone['tab_backbone']; sc,tg=tb[0],tb[1]
    fig,ax=plt.subplots(figsize=(7,4.5)); x=np.arange(4); w=.36
    ax.bar(x-w/2,[sc[s] for s in states],w,label='scGPT',color=C['mg'],edgecolor=C['ds']); ax.bar(x+w/2,[tg[s] for s in states],w,label='Geneformer',color=C['dg'],edgecolor=C['ds'])
    ax.set(xticks=x,xticklabels=states,ylabel='Per-state F1',ylim=(0,1),title='Matched 91-gene validator-off comparison'); ax.legend(frameon=False); fig.savefig(A/'fig_backbone_perstate.pdf',dpi=300,bbox_inches='tight'); plt.close(fig)
    # Replacement controlled ECDF and Jaccard panels use the common genome-wide definition.
    disease=list(controlled['genome_wide_diseases']); colors=[C['lg'],C['mg'],C['dg']]
    fig,ax=plt.subplots(figsize=(6.4,4.2))
    for d,col in zip(disease,colors):
        values=np.asarray(controlled['genome_wide_diseases'][d]['range_ecdf_values']); ax.step(values,np.arange(1,len(values)+1)/len(values),where='post',label=d,color=col); ax.axvline(np.median(values),color=col,lw=1)
    ax.set(xlabel='Within-gene AlphaMissense score range',ylabel='ECDF',title='Genome-wide scored-gene universes'); ax.legend(frameon=False); fig.savefig(A/'fig_cross_disease_ecdf.pdf',dpi=300,bbox_inches='tight'); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(9,3),sharex=True,sharey=True)
    from matplotlib.colors import LinearSegmentedColormap
    cmap=LinearSegmentedColormap.from_list('team',[C['lg'],C['dg']])
    for ax,d in zip(axes,disease):
        m=controlled['genome_wide_diseases'][d]['pairwise_jaccard']; z=np.array([[m[f'R{i}_most_recurrent' if i==1 else f'R{i}_highest_pathogenicity' if i==2 else f'R{i}_lowest_pathogenicity' if i==3 else f'R{i}_lowest_integer_position' if i==4 else f'R{i}_any_variant_passes' if i==5 else f'R{i}_all_variants_pass'][f'R{q}_most_recurrent' if q==1 else f'R{q}_highest_pathogenicity' if q==2 else f'R{q}_lowest_pathogenicity' if q==3 else f'R{q}_lowest_integer_position' if q==4 else f'R{q}_any_variant_passes' if q==5 else f'R{q}_all_variants_pass'] for q in range(1,7)] for i in range(1,7)]); im=ax.imshow(z,vmin=0,vmax=1,cmap=cmap); ax.set(title=d,xticks=range(6),xticklabels=[f'R{i}' for i in range(1,7)],yticks=range(6),yticklabels=[f'R{i}' for i in range(1,7)])
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Jaccard'); fig.savefig(A/'fig_cross_disease_jaccard.pdf',dpi=300,bbox_inches='tight'); plt.close(fig)
    paper['CLAIM_7']={'value':{'controlled_order':controlled['controlled_order_low_to_high'],'table':rows,'regression':controlled['pooled_gene_level_regression']['coefficients']},'status':'COMPUTED','source':'reports/cpu-run/audit/cross_disease_controlled.json','key':'tab_cross_disease_controlled/pooled_gene_level_regression'}
    (A/'paper_ready_numbers.json').write_text(json.dumps(paper,indent=2)+'\n')
    P.mkdir(parents=True,exist_ok=True)
    exports=[('fig_sweep_heatmap.pdf','poster_sweep_heatmap.png'),('fig_cross_disease_spread.pdf','poster_cross_disease.png'),('fig_vrs_roc.pdf','poster_vrs_roc.png'),('fig_size_controlled.pdf','poster_size_controlled.png'),('fig_backbone_perstate.pdf','poster_backbone_perstate.png')]
    for src,dst in exports:
        # Rasterise the paper PDF at 600 dpi; no values are redrawn.
        page=fitz.open(A/src)[0]
        page.get_pixmap(matrix=fitz.Matrix(600/72,600/72),alpha=False).save(P/dst)
    (P/'poster_text.md').write_text('''# Methods\n- **Six prespecified rules** select one representative missense variant per gene.\n- **Threshold sweep** evaluates 15 AlphaMissense operating points across all rules.\n- **Patient-held-out classification** uses fixed panels and patient bootstrap intervals.\n\n# Limitations\n- **AlphaMissense** is a pathogenicity estimate, not measured **ΔΔG**.\n- **CellFM** inference is pending a compatible Linux compute environment.\n- **External single-cell replication** remains pending.\n- **Validator-on classification** did not exceed matched random panels.\n\n# Future Directions\n- **External GBM atlas** replication with patient-held-out states.\n- **Computed or experimental stability** evidence for observed variants.\n- **CellFM** matched backbone evaluation on Linux GPU.\n- **Prospective preregistration** of variant-representative rules.\n\n# References\n- Cheng J et al. AlphaMissense. Science. 2023.\n- Neftel C et al. An integrative model of cellular states in glioblastoma. Cell. 2019.\n- cBioPortal and TCGA PanCancer Atlas study resources.\n''')
    fig,ax=plt.subplots(figsize=(10,10)); ax.axis('off'); ax.text(.5,.53,'PLACEHOLDER\nREPLACE WITH PUBLIC URL\nReferences',ha='center',va='center',fontsize=34,color=C['ds'],bbox=dict(boxstyle='round',facecolor=C['lg'],edgecolor=C['ds'])); fig.savefig(P/'references_qr.png',dpi=100,bbox_inches='tight',facecolor='white'); plt.close(fig)
    lines=['# Poster manifest','','| File | Section | Placement |','|---|---|---|']
    for _,dst in exports: lines.append(f'| {dst} | Results | center column |')
    lines += ['| poster_text.md | Methods / Limitations / Future Directions / References | text columns |','| references_qr.png | References | bottom-right; placeholder only |']
    (P/'MANIFEST.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__': main()
