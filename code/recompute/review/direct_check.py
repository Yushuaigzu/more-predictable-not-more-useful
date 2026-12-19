"""定向普查首引 JSON 标量和 CSV 数字，作为转抄及算术检查。没有把机器匹配当作独立复算。"""
from records import *
from sample import number,ref
from ledger import dnum,q
from collections import defaultdict
from csvfields import selected
def positions(doc):
    for line,s in enumerate((audit_docs/(doc+'.md')).read_text().splitlines(),1):
        for j,x in enumerate(number.finditer(s),1):
            addrs=[];last=x.end()
            while m:=ref.match(s,last):
                addrs.append(m[1]);last=m.end()
            yield line,j,x[0],addrs
# 由文字定义先换算。每格面板 6×6，跨族 26、异读 30，图每格 4 个起点。
multipliers={
 26:'30.2 433.1 433.2 433.3 1343.1',
 3:'35.1 1228.2',5:'52.1 52.2',104:'55.2',2:'56.2',
 6:'62.3 755.1 759.1 760.1 1044.1 1052.6 1599.2 1600.2 1760.1',
 36:'132.6 133.6 134.5 303.2 304.2 305.2 306.2 492.3 493.3 494.3 618.2 619.2 804.2 805.2 806.2 807.2 808.2 809.2 936.3 937.3 938.3 1601.2 1602.2 1603.2 1604.2 1652.1',
 12:'459.1 459.2 459.3 459.5',
 144:'618.3 619.3 1200.2 1201.2',
 16:'894.3 894.4 894.5',30:'1026.2 1027.2 1028.2'}
scale={v:p for p,codes in multipliers.items() for v in codes.split()}
for i in range(1484,1494):
    for j in (2,4) if i<=1488 else (3,5):
        scale[f'{i}.{j}']=36 if i<1488 else 144
def compute(doc,l,j,src,z):
    if doc=='实验结果记录':
        if (l,j) in {(1019,5),(1642,10)}:
            from phase4 import MIDPOINTS,midpoint
            name,_,multiplier=MIDPOINTS[f'L{l}·{j}']
            return midpoint(js(parent/'boundaries.json'),name,z)*multiplier,'逐题精确分数半入'
        if l==459:
            if j<=9:return None
            j-=9
        if l==1185:
            if j==2:
                assert len(src)==2 and src[0].endswith('::design.n') and src[1].endswith('::models')
                models=reference(src[1])
                assert len(models)==6 and z==240
                return dnum(z)*len(models),'按图与作者去重'
            if j==3:return None
            if j==4:return 100*dnum(z)/(dnum(reference(src[1]))*len(reference(src[2]))),'并列稿比例'
            if j>=5:j-=2
        if (l,j)==(5,4):return -dnum(z),'“低”表示负向'
    id=f'{l}.{j}';z=dnum(z)
    def get(i=1):return dnum(reference(src[i]))
    if doc=='方法记录':
        if id=='72.6':return z-get(),'单块减拒答'
        if id=='232.2':return z*6,'每读者乘 6'
        if id=='232.4':return z/js(v/'test-d/score.json')['n'],'终点总数除图数'
        return None
    if id in scale:return z*scale[id],f'设计乘 {scale[id]}'
    if id in ('70.1','273.3','274.3','275.3'):return z/6,'按六模型分摊'
    if id in ('27.1','64.1','64.2','940.3','1732.4','1743.9','1743.10'):
        return sum(dnum(reference(k)) for k in src),'归并各项'
    if id in ('114.10','114.11'):return 100*z/get(),'以总数为分母'
    if id=='220.3':
        sizes=[]
        for spec in ('lme10_pilot','lme_oracle_pilot'):
            rows=list(jl(r/f'E2/calibration/{spec}/E2/runs.jsonl'))
            extra=sum(x['instance_id'].endswith('_abs') for x in rows)
            assert z==extra
            sizes.append(len(rows)-extra)
        assert sizes[0]==sizes[1]
        return sizes[0],'两版分别去拒答格'
    if id=='220.5':return z*dnum(reference(src[0].replace('.mean_success','.n'))),'均值乘样本量'
    if id=='269.4':return z-get(),'主样本减排除数'
    if id in ('1185.3','1185.5'):return int(src[0].split('.')[-1]),'直方图键'
    if id=='1331.6':
        change=js(here/'正式图核查.json')['changes']['own_label/other_label']
        assert change['changed']==z
        return z-dnum(change['win'])-dnum(change['loss']),'换答减正反向变化'
    if id in ('1331.7','1331.8'):return z*get(),'正确率乘终点数'
    if id=='1434.2':
        keys=set(reference(src[1]))&set('explicit b50 b30 b20 b10 b5'.split())
        assert len(keys)==6
        return z+len(keys)*get(2),'历史与六组逐图矩阵'
    if 1599<=l<=1604 and j==1:return z*get()*(6 if l<1601 else 36),'均值乘答题次数'
    if id=='1694.1':return sum(get(x) for x in range(3))*len(reference(src[3])),'稿件乘读者数'
    if id=='1694.2':
        n=len(reference(src[3]))
        return sum(get(x) for x in range(3))*n*(n-1),'主样本乘异读格'
    if l==1760 and j in (2,3,4):return (1-z)*6*js(v/'pilot_b/score.json')['n'],'未解析率乘总数'
    if 1839<=l<=1844 and j in (3,6):return 100*(z-get()),'两臂均值差'
    return None
@lru_cache(None)
def tab(path):
    if '!' in path:
        outer,inside=path.split('!')
        with zipfile.ZipFile(base/outer) as z:lines=z.read(inside).decode('utf-8-sig').splitlines()
    else:lines=project_file(path).read_text(encoding='utf-8-sig').splitlines()
    return list(csv.reader(lines))
def scanrow(path,k,b):
    first,*more=map(int,re.findall('[0-9]+',k));rows=tab(path)
    if more:
        if path.endswith('/T00.csv'):
            text=[r[-1] for r in rows[first-1:more[0]]]
            assert text[1]==text[3]=='Y'
            vals=[re.match(r'(\d+)/\1 ',text[j])[1] for j in (0,2)]
            assert all(q(x,b)==b for x in vals)
            return 'CSV 范围核对'
        assert path.endswith('/mediation_input.csv')
        r7=js(here/'历史核查.json')['R07']
        assert r7['n']==more[0]-first+1 and q(r7['diff'],b)==b
        return 'CSV 范围核对'
    raise ValueError('expected multi-line CSV reference')
def base_ok(z,b):
    return [p for p in (1,100) if q(z*p,b)==b]
def main():
    info={};fails=[];cols=Counter();where=[]
    for doc in ('方法记录','实验结果记录'):
        counts=Counter(); deriv=Counter(); unmatched=[]
        for l,j,s,src in positions(doc):
            if doc=="实验结果记录" and (l,j)==(5,15):s=s.lstrip("–−-")
            f,k=src[0].split('::');b=dnum(s)
            if f.endswith('.csv'):
                if '-' in k:cat=scanrow(f,k,b)
                else:
                    slot=cols[l,f,k];cols[l,f,k]+=1
                    if doc=='实验结果记录' and l==128 and j in (7,9,10,11):
                        pos=int(j in (10,11))
                        value=tab(f)[int(k[1:])-1][-1].split(' ± ')[pos]
                        col=('原均值','原总体离差')[pos]
                    else:value,col=selected(f.split('/')[-1],tab(f),int(k[1:]),l,j,slot)
                    where.append([l,j,s,f,k,col,value])
                    cat='CSV 按列'
                    if q(value,b)!=b:fails.append([doc,l,j,s,src[0],col,value])
            elif f.endswith('.json') and not re.fullmatch(r'L\d+(-L?\d+)?',k):
                a=reference(src[0])
                if type(a) not in (int,float):continue
                spec=compute(doc,l,j,src,a)
                if spec:
                    z,label=spec
                    cat='JSON 依定义折算';deriv[label]+=1
                    if q(z,b)!=b:fails.append([doc,l,j,s,src[0],str(z)])
                    unmatched.append(dict(line=l,position=j,display=s,raw=a,value=str(z),op=label))
                else:
                    scales=base_ok(dnum(a),b)
                    if not scales:fails.append([doc,l,j,s,src[0],a])
                    cat='JSON 直接或百分制'
            else:continue
            counts[cat]+=1
        info[doc]=dict(count=counts,formula=deriv,derived_checks=unmatched)
        print(doc,counts,deriv,flush=True)
    with (here/'CSV列定位.tsv').open('x',encoding='utf-8',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow('记录行 序 稿值 文件 来源行 列或项 折算值'.split())
        w.writerows(where)
    info['unmatched']=fails
    if fails:print(fails[:20])
    save('引用与算术筛查.json',info)
if __name__=='__main__':main()
