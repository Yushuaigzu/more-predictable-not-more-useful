"""严格区分旧数值编号与现稿位置。未运行旧版 report 或写入原审计快照。"""
from index_check import *
MAP=WORK/'数字索引'
def maprows():
    f,b,exp,j=original()
    old,now,add=current();m,u=crosswalk(old,now,add)
    nine={q['原编号']:q for q in readtsv(WORK/'nine_item_recheck/九项结果.tsv')}
    verified={int(q['对账表行']):q for q in readtsv(AUD/'定稿增补核验.tsv')}
    assert len(nine)==9 and len(verified)==124
    old_uid=lambda x:'R%02d.L%d.%d'%(x['rid'],x['line'],x['nth'])
    oldmap={old_uid(x):x for x in old}
    by_uid={n['编号']:(n,ref,d,rs)for n,ref,d,rs in j}
    assert set(oldmap)=={k for k in by_uid if k.startswith('R')}
    levels,titles=grouped()
    # 逐条复核不再保持 原R/显示/来源/键 四项同时相同的原编号。
    replacements={(5,4):'R00.L5.1'}
    for uid in u:
        if uid in ('R00.L5.1','R30.L1266.1'):continue
        replacements[tuple(map(int,uid.split('.L')[1].split('.')))]=uid
    assert set(replacements)<=set(add) and len(replacements)==12 and set(replacements.values())==set(u)-{'R30.L1266.1'}
    loc={v:k for k,v in (m|replacements).items()}
    rows=[];cs=[];pstats=defaultdict(Counter)
    def post(n):
        uid=n['编号']
        if uid in nine:return '复算一致' if nine[uid]['独立复算值']!='' else '仍缺逐对响应'
        return ''
    for n,ref,d,rs in j:
        uid=n['编号']
        assert (n['判定']=='未复算' and n['计数范围']!='旁证')==(uid in nine)
        if uid in loc:
            pt=loc[uid];status='同值同来源同键' if pt in m else add[pt][1];link='L%d·%d'%pt
        elif uid.startswith('B'):status='沿原故事位置另列';link=''
        else:assert uid=='R30.L1266.1';status='原句已移除';link=''
        for r in rs:
            pstats[r]['旁证' if n['计数范围']=='旁证' else '计入']+=1
            if n['计数范围']!='旁证':
                pstats[r][n['判定']]+=1
                if uid in nine and nine[uid]['独立复算值']!='':pstats[r]['补算']+=1
        rows.append([uid,ls_r(rs),n['计数范围'],n['含义'],n['稿面显示'],n['判定'],n['类型'],post(n),nine.get(uid,{}).get('独立复算值',''),link,status,
                     d['group'],d.get('raw_file','、'.join(d['paths']['result'])),d.get('raw_key',d['source'].partition('::')[2]),*list(ref.values())[1:],n['复算命令'],n['复算结果相对路径::键']])
    nseen=set()
    for x in now:
        pt=x['line'],x['nth'];assert pt not in nseen;nseen.add(pt)
        link='L%d·%d'%pt;uid=(m.get(pt) or replacements.get(pt) or '')
        n,ref,d,rs=by_uid[uid] if uid else (None,None,None,None)
        fl='';check='';meaning='';newsrc=''
        if pt in add:
            fl,kind,rs,col=add[pt]
            y=verified[fl];assert y['现稿位置']==link and ls_r(rs)==y['R编号']
            check=y['判定'];meaning=y['含义'];newsrc=y['来源及键']
            status=kind if uid else '新增'
        else:
            assert uid and n
            z=oldmap[uid]
            assert all(z[s]==x[s]for s in ('rid','val','src','key'))
            status='同位同值同来源' if (z['line'],z['nth'])==pt else '迁位同值同来源'
            meaning=n['含义']
        assert set(rs)<=set(ALL) and rs
        for r in rs:
            pstats[r]['现稿']+=1
            if pt in add:pstats[r]['增补']+=1
        cs.append([link,ls_r(rs),','.join(sorted(set(levels[r]for r in rs))),meaning,x['val'],x['src'],x['key'],b.get(x['src'],''),status,uid,
                   (n['判定'] if n else ''),(post(n) if n else ''),fl,check,newsrc,'合表' if pt[0]>=1877 else '记录'])
    MAP.mkdir(exist_ok=True)
    save(MAP/'原数字关联.tsv',['原编号','R编号','原范围','原含义','原显示','旧判定','差异类型','本次九项复核','本次独立复算值','现稿位置','对应方式','分组','原结果文件','原结果键','原结果及凭据F','原脚本F','原直接上游F','原recompute_outputF','历史命令_仅追溯','历史复算结果及键'],rows)
    save(MAP/'现稿数字定位.tsv',['现稿位置','R编号','现单元分层','含义','现稿显示','来源路径','来源键','原F编号','与原表关系','关联原编号','旧判定_仅历史','本次九项复核','增补对账表行','增补核验','增补来源及键','区域'],cs)
    save(MAP/'原差异与未复算.tsv',['原编号','R编号','原范围','原含义','原显示','旧判定','差异类型','本次九项复核','本次独立复算值','现稿位置','对应方式','原直舍','原复算显示','原备注','来源路径','来源键'],[a[:11]+[n[s]for s in ['原值直舍','复算显示','备注']]+a[12:14] for a,(n,_,_,_)in zip(rows,j)if n['计数范围']!='旁证'and n['判定']!='一致'])
    print('旧行',Counter((q[2],q[5])for q in rows),'现稿关系',Counter(q[8]for q in cs))
    print('旧差异→现稿',Counter(q[10]for q in rows if q[5]=='不一致'and q[2]!='旁证'))
    return pstats
if __name__=='__main__':maprows()
