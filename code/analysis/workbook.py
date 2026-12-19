"""Chinese-language tables for the post-delivery analysis. All numbers come from CSVs."""
import csv
from pathlib import Path
from openpyxl import Workbook,load_workbook
from openpyxl.utils import get_column_letter
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.worksheet.dimensions import ColumnDimension
from openpyxl.worksheet.page import PageMargins
from openpyxl.worksheet.properties import PageSetupProperties

out=Path(__file__).resolve().parent
def data(name):
    with (out/(name+'.csv')).open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def val(row,field): return float(row[field]) if row.get(field) else None
def triple(row,field):
    return [val(row,field+k) for k in ('','_lo','_hi')]
def ci(row,field,n=3):
    x,l,h=triple(row,field)
    return f'{x:+.{n}f}  [{l:+.{n}f}, {h:+.{n}f}]'
book=Workbook()
book.remove(book.active)
book.properties.title='A1–A3 analyses and confidence intervals'
book.properties.creator='Analysis'
navy,teal,light,ink='153149','006C69','E6F4F2','163448'
def sheet(name,title,note,heads,widths,rows,formats=None,accent=teal,freeze='C5',mark=()):
    sh=book.create_sheet(name)
    sh.sheet_view.showGridLines=False
    sh.sheet_view.zoomScale=90
    sh.sheet_properties.pageSetUpPr=PageSetupProperties(fitToPage=True)
    sh.sheet_properties.tabColor=accent
    sh.page_setup.orientation='landscape'
    sh.page_setup.paperSize=sh.PAPERSIZE_A3
    sh.page_setup.fitToWidth=1
    sh.page_setup.fitToHeight=0
    sh.page_margins=PageMargins(left=.26,right=.26,top=.45,bottom=.45,header=.2,footer=.2)
    sh.print_title_rows='1:4'
    sh.oddFooter.center.text='A1–A3   •   &P / &N'
    assert len(widths)==len(heads)
    for j,w in enumerate(widths,1): sh.column_dimensions[get_column_letter(j)].width=w
    for i,s,bg,fg,sz in [(1,title,navy,'FFFFFF',16),(2,note,'EBF1F6',ink,10)]:
        sh.merge_cells(start_row=i,start_column=1,end_row=i,end_column=len(heads))
        cell=sh.cell(i,1,s)
        cell.font=Font(name='Microsoft YaHei',bold=i==1,size=sz,color=fg)
        cell.fill=PatternFill('solid',fgColor=bg)
        cell.alignment=Alignment(vertical='center',wrap_text=True,indent=1)
        sh.row_dimensions[i].height=(34 if i==1 else 39)
    sh.row_dimensions[3].height=5
    sh.row_dimensions[4].height=38
    for j,s in enumerate(heads,1):
        c=sh.cell(4,j,s)
        c.fill=PatternFill('solid',fgColor=accent)
        c.font=Font(name='Microsoft YaHei',bold=True,color='FFFFFF',size=10)
        c.alignment=Alignment(vertical='center',horizontal='center',wrap_text=True)
    for i,row in enumerate(rows,5):
        assert len(row)==len(heads), name
        sh.row_dimensions[i].height=34 if name=='主结果' else 26
        for j,v in enumerate(row,1):
            c=sh.cell(i,j,v)
            emphasized=(i-5 in mark)
            c.fill=PatternFill('solid',fgColor=light if emphasized else ('F1F5F8' if i%2==0 else 'FFFFFF'))
            c.font=Font(name='Microsoft YaHei',size=10,bold=emphasized or j==1,color=accent if emphasized else ink)
            c.alignment=Alignment(vertical='center',horizontal='left' if isinstance(v,str) else 'right',
                                  wrap_text=True,indent=1)
            if isinstance(v,float):c.number_format=(formats or {}).get(j,'0.0000')
    sh.freeze_panes=freeze
    sh.auto_filter.ref=f'A4:{get_column_letter(len(heads))}{sh.max_row}'
    sh.print_area=f'A1:{get_column_letter(len(heads))}{sh.max_row}'
    return sh

g=data('A1_graphs')
h=data('A2_contexts')
j=data('A3_judges')
agr=data('A3_agreement')
writers=data('A3_writers')
contexts={'N':'中性提示','R':'实际阅读','H1':'已知历史','H2':'原写作提示'}
rules={'J1':'原裁判','J2':'第二裁判','both':'双方判对'}
scope={'pooled':'三任务合并','longmemeval':'LongMemEval-O'}
tasks=dict(scope,alfworld='ALFWorld',musique='MuSiQue')
samples={'full':'全样本','full_clean':'全样本去重试截短','matched':'共同样本','matched_clean':'共同样本去重试截短'}
matched=[r for r in h if r['task']=='pooled' and r['cohort']=='matched']
mem=[r for r in j if r['scope']=='longmemeval']
summary=[['A1','受控 N 主检验','预测性 · SD',ci(g[0],'primary_sd',4),f"双侧 p = {val(g[0],'primary_p'):.3f}，区间跨零"],
         ['A1','受控 R 次要分析','预测性 · SD',ci(g[1],'pred_sd',4),'正向，量级很小'],
         ['A1','受控图原准确率','百分点',ci(g[0],'accuracy_self_pp',2),'同一批图的准确率自效应']]
for r in matched:
    c=r['context']
    summary.append(['A2',c+' '+contexts[c],'预测性 · SD',ci(r,'pred_sd'),
                    '写作机制对照' if c=='H2' else '平均最易预测作者为 '+{'M5':'Llama','M3':'Ministral'}[r['best_writer']]])
for r in matched[1:3]:
    summary.append(['A2',r['context']+' 逐项选笔记','百分点',ci(r,'pick_minus_own_pp',2),'相对于使用自己笔记的任务成功率'])
for r in mem:
    summary.append(['A3',rules[r['rule']],'成功率 · 百分点',ci(r,'self_pp',2),
                    f"Gemma 第一，等效检验 p = {val(r,'tost_p'):.4f}"])
sheet('主结果','A1 – A3     /     主要估计与 95% 置信区间',
      '预测性采用 −NLL，正值表示模型相对更容易预测自己的笔记。A1 主检验用 240 张图，A2 以下四种上下文用同一批 974 项，A3 用 282 道记忆题。',
      ['实验','分析条件','指标','估计值与 95% 区间','解读'],[12,27,23,40,49],summary,mark=(0,4,5,10))
rows=[]
for r in g:
    main=r['primary']=='True'
    rows.append(['受控' if r['arm']=='explicit' else '自由 '+r['arm'][1:]+' 词',r['context'],'主检验 t' if main else '探索性',
                 *triple(r,'primary_sd' if main else 'pred_sd'),*triple(r,'raw_t_nat_token' if main else 'pred_nat_token'),
                 *triple(r,'accuracy_self_pp'),*triple(r,'pick_minus_own_pp')])
sheet('A1 图任务','A1    /    受控与自由笔记',
      '每行 240 张图。下限与上限均为 95% 区间。N 为中性提示，R 为阅读提示。选笔记差值为选择最易预测笔记的准确率减去使用自己笔记的准确率。',
      ['笔记','提示','分析','预测性 SD','下限 SD','上限 SD','nats/token','原始下限','原始上限','准确率差\n百分点','准确率下限','准确率上限','选笔记差\n百分点','选笔记下限','选笔记上限'],
      [17,10,13]+[15]*12,rows,mark=(0,))
rows=[]
for r in sorted(h,key=lambda r:(['matched','full','matched_clean','full_clean'].index(r['cohort']),list(tasks).index(r['task']))):
    rows.append([samples[r['cohort']],tasks[r['task']],r['context'],int(r['items']),int(r['clusters']),*triple(r,'pred_sd'),
                 *triple(r,'pred_nat_token'),*triple(r,'pick_minus_own_pp'),r['best_writer'],r['best_success_writer']])
sheet('A2 上下文','A2    /    交接笔记的预测优势与使用效果',
      '共同样本去除 8 道双分块题。敏感性分析另去除任一笔记重试或截短的项目。区间为整组重抽样的 95% 区间。H2 是机制对照。',
      ['样本','任务','提示','项目','聚类','预测性 SD','下限 SD','上限 SD','nats/token','原始下限','原始上限','选笔记差\n百分点','差值下限','差值上限','最易预测\n作者','成功率最高\n作者'],
      [24,23,10,10,10]+[15]*11,rows,mark=(0,1,2,3),freeze='D5',accent='235783')
rows=[]
for r in matched:
    rows.append([r['context'],contexts[r['context']],*r['best_for_each_reader'].split('|'),r['best_writer'],int(r['both_self']),int(r['all_self_first'])])
rows.append(['使用','任务成功率',*matched[0]['best_success_by_reader'].split('|'),matched[0]['best_success_writer'],None,None])
sheet('A2 各读者','A2    /    每位读者的最佳作者',
      'M1 Qwen3-8B　 M2 Qwen3-14B　 M3 Ministral-8B　 M4 Mistral-Nemo-12B　 M5 Llama-3.1-8B　 M6 Gemma-3-12B。前四行比较可预测性，最后一行比较成功率。',
      ['条件','指标','读者 M1','读者 M2','读者 M3','读者 M4','读者 M5','读者 M6','总体第一','双方偏好自己\n共 13 对','全自配排名\n共 720 种'],
      [12,21]+[14]*7+[19,18],rows,mark=(4,),accent='235783')
rows=[]
for r in mem+[r for r in j if r['scope']=='pooled']:
    rows.append([scope[r['scope']],rules[r['rule']],int(r['items']),val(r,'none_pct'),val(r,'success_pct'),val(r,'full_pct'),
                 *triple(r,'self_pp'),val(r,'tost90_lo'),val(r,'tost90_hi'),val(r,'tost_p'),*triple(r,'gemma_minus_llama_pp')])
sheet('A3 判分','A3    /    判分规则、等效检验和作者差距',
      '原裁判为 gpt-oss-20b，第二裁判为 GLM-4-32B-0414。自效应与作者差距均为百分点。等效边界为 ±2 个百分点，只检验 LongMemEval-O。',
      ['任务','判分','项目','无笔记 %','有笔记 %','全历史 %','自效应','95% 下限','95% 上限','90% 下限','90% 上限','TOST p','Gemma 减\nLlama','差距下限','差距上限'],
      [23,17,10]+[15]*12,rows,formats={12:'0.00000'},mark=(1,),accent='765031')
rows=[[scope[r['scope']],rules[r['rule']],r['writer'],*triple(r,'success_pct'),*[val(r,'reader_M'+str(i)+'_pct') for i in range(1,7)]] for r in writers]
sheet('A3 作者','A3    /    各作者的任务成功率',
      '数值均为百分数。均值对每位读者赋相同权重。三任务合并时仅替换记忆任务的标签。',
      ['任务','判分','作者','平均 %','95% 下限','95% 上限']+['读者 M'+str(i) for i in range(1,7)],
      [23,17,12]+[15]*9,rows,mark=tuple(i for i,r in enumerate(writers) if r['writer']=='M6'),accent='765031')
rows=[[r['group'],*[int(r[k]) for k in ('n_questions','n_answers','both_yes','only_J1','only_J2','both_no')],
       *triple(r,'agreement_pct'),*triple(r,'kappa')] for r in agr]
sheet('A3 一致性','A3    /    两位裁判的一致性',
      'E4 是主条件，E3 包含无笔记与完整历史对照。一致率和 Cohen’s κ 的区间按题重抽样。裁判间一致性不能代替人工核验。',
      ['条件或子组','问题数','回答数','均判对','仅原判对','仅第二判对','均判错','一致率 %','95% 下限','95% 上限','κ','κ 下限','κ 上限'],
      [44,11,11,12,14,15,12]+[15]*6,rows,mark=(0,3),accent='765031')
dest=out/'A1-A3.xlsx'
book.save(dest)
again=load_workbook(dest,data_only=True)
assert len(again.sheetnames)==7 and again['A2 上下文'].max_row==52
for tab in book:
    copied=again[tab.title]
    for row in tab:
        for cell in row:
            x=cell.value
            y=copied[cell.coordinate].value
            assert (abs(x-y)<1e-10 if isinstance(x,float) else x==y)
print('Verified seven sheets and all workbook values.')
