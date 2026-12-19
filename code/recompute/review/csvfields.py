"""CSV 命中位置的列名和单元格内序号。先按指标选列，再按该列原有尺度读取。"""
from records import *
def selected(fname,rows,row,l,j,slot):
    table=rows[0];m=dict(zip(table,rows[row-1],strict=True))
    col=None; sub=None; multiplier=1
    if table==['row','col','value']:
        values=re.findall(r'(?<![A-Za-z0-9.])[-+−]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?',m['value'].replace('92d+','92d '))
        if fname=='T00.csv':
            assert values[0]==values[1]
            idx=0
        elif l==138:
            idx={11:2,12:3,13:5}[j]
        elif fname=='T27.csv':idx=slot+1
        else:idx=slot
        return values[idx],m['col']+' #'+str(idx+1)
    if 'nsim' in m:
        if l==167:col={2:'nsim',4:'effective_n'}[j]
        elif l in (207,224) or l in (171,172,173) and j==1:col='instance_sd'
        elif l in (171,172,173):col='effective_n' if j%2==0 else 'power'
        else:col='n' if j%2 else 'power'
        if col=='power':multiplier=100
    elif fname=='mediation_input.csv':col='dist'
    elif fname=='equivalence.csv':
        col='upper_bound_pp';assert float(m[col])==-float(m['lower_bound_pp'])
    elif fname=='e4_confirmatory_sensitivity.csv':
        col='p_tost_1_5pp' if l<515 or j==7 else 'p_tost_2_0pp'
    elif fname=='e4_msq_chain_clustering.csv':
        col=['n_clusters','t_ci95_pp','t_ci95_pp','p_tost_2_0pp','equal_cluster_weighted_estimate_pp'][j-1]
        if j in (2,3):sub=j-2
    elif fname=='e4_matrix_anova_variance.csv':
        col=['writer_pct','reader_pct','self_plus_family_pct','other_interaction_pct'][j-3]
    elif fname=='kfr_hall_iw_sensitivity.csv':
        if l==796:col=['naive_se_kfr','se_kfr'][j-1]
        elif 10<=j<=12:col='or_ci';sub=j-10
        else:col={1:'n_instances',2:'n_summaries',3:'n_rows',13:'p_one_sided'}[j]
    elif fname=='e9_e10_paraphrase_gate.csv':
        col=['paired_instances','n_kfr_pairs','kfr_orig_pct','kfr_para_pct','kfr_delta_pp','n_hall_pairs','hall_delta_pp'][j-1]
    elif fname=='e15_version_drift_did.csv':
        if l<910:cols=['n_instances','ON','NN'];est=['naive_ON_minus_NN']
        else:cols=['n_instances'];est=['writer_new_minus_old','reader_new_minus_old','compat_delta_self_pp']
        for key in est+['upgrade_penalty_did_pp']:cols.extend([key,key+'_ci95_low',key+'_ci95_high'])
        col=cols[j-1]
    if not col:raise KeyError((fname,l,j))
    text=m[col]
    if sub is not None:
        text=re.findall(r'[+−-]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?',text)[sub]
        col+='#'+str(sub+1)
    return str(Decimal(text)*multiplier),col+(' ×100' if multiplier==100 else '')
