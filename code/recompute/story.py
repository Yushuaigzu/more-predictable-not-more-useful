"""英中摘要、引言及边界说明的逐项清单。补充检查与稿内明示/隐含值分栏。"""
from routes import *
def story():
    items=[]
    n=Counter()
    def put(b,display,label,source,local,route,*,scale=1,note='',aux=False,ref='auto',key=None,mode=None):
        n[b]+=1
        num=f'B{b:02}.{n[b]:02}'
        u,_,k=source.partition('::')
        x=Source(-1,b,n[b],str(display),u,k,'','',label)
        file,_,path=local.partition('::')
        value=get(file,path)
        if ref=='auto':
            if u.startswith(('V/','P/','D/')) and '*' not in u:
                path0={'V':V,'P':P,'D':RES/'diagnostics'}[u[0]]/u[2:]
                try:ref=asnum(peek(js(str(path0)),k))
                except (KeyError,TypeError,IndexError,ValueError):ref=None
            else:ref=None
        if mode is None:mode='derived' if ref is None else 'strict'
        q=assess(x,*route,value,key=file+'.json::'+path,ref=ref,why=source,note=note,scale=scale,label=label,mode=mode)
        q.update(loc=num,aux=aux)
        items.append(q)
    def same(b,display,label,s,k,r,**kw):
        name,folder=s
        put(b,display,label,name+'::'+k,folder+'::'+k,r,**kw)
    def interval(b,label,s,k,vs,r,scale=100,**kw):
        for j,(suffix,v) in enumerate(zip(['estimate','ci95[0]','ci95[1]'],vs)):
            same(b,v,label+['',' · 95% 下限',' · 95% 上限'][j],s,k+'.'+suffix,r,scale=scale,**kw)
    e2=('V/E2.json','E2');e3=('V/E3.json','E3');t=('V/transfer.json','transfer')
    g=('V/test-d/score.json','graphs/test-d/score');o=('V/order/score.json','graphs/order/score')
    a=('P/analysis.json','analysis')
    prot='S!R/E4/protocol_alfworld.json::'
    put(1,6,'摘要、¶4 · 模型数与每个轴的长度',prot+'experiment.{writers,readers}','panel::models',PANEL,note='同一组模型互写互读，6 × 6')
    put(1,4,'摘要、¶4 · 模型家族数',prot+'models.*.family','panel::families',PANEL,note='Qwen、Mistral 各两位，Llama、Gemma 各一位')
    put(1,36,'¶4 · 每例完整交叉格数',prot+'experiment.{writers,readers}','panel::grid',PANEL,aux=True)
    put(2,3,'摘要、¶4、¶6、¶9 · 历史交接任务数',prot+'experiment.tasks','panel::tasks',PANEL,note='图实验另列')
    same(2,982,'¶4 · 主实例数',e3,'pooled.primary.n',E3,note='300 + 400 + 282。LME 排除 18 个拒答实例')
    same(3,'35,352','¶4 · 作者与读者评估数',('V/audit.json','audit'),'primary',AUDIT,note='两套结果同键配对，只计一次')
    put(4,3,'¶4 · 被分离的三类效应','v/stats.py::weights','cross::roles',('cross','m/analyze.py::coefficient + o/cross.py::paperproof',prot+'models'),
        note='作者、读者、自读。另含同家族项，含截距的设计矩阵秩为 13')
    put(4,2,'¶4、¶9 · 评价层面','V/E2.json::pooled.{xsur,success}','cross::outcomes',('cross','v/legacy.py::familiarity',XS+' + '+HIST),note='条件负对数似然与任务成功')
    put(5,12,'¶5 · 中部小写英文字母段数','v/legacy.py::attribution','cross::width',('cross','v/legacy.py::attribution + o/cross.py::variants',NOTES),
        note='[a-z]+。排掉 12 个不齐的实例后有 970 × 6 篇')
    put(6,'16.67%','¶5 · 六选一机会水平','V/E1.json::models','panel::chance',PANEL,scale=100,note='补充参照，三项中部区间下界均高于 1/6',aux=True)
    for variant,vals,name in [('middle12',['31.59%','27.62%','20.49%'],'中间'),('first12',['36.20%','27.66%','30.47%'],'开头'),('format',['49.78%','36.29%','32.56%'],'仅格式'),('full',['60.77%','39.72%','27.66%'],'全文')]:
        for h,(task,v) in enumerate(zip(TASKS,vals)):
            k=f'variants.{variant}.{task}'
            row=get('E1',k)
            same(6 if variant=='middle12' else 7,v,'¶5 · '+name+'留任务识别率 '+['ALF','MSQ','LME'][h],
                ('V/E1.json','E1'),k+'.estimate',E1,scale=100,aux=True,mode='fit',
                note=f"冻结矩阵 {row['frozen_recount']['hits']}/{row['n']}，本机 {row['hits']}/{row['n']}。区间和宏 F1 见 R05")
    same(8,'−0.159','¶5 · NLL 自读差 SD',e2,'pooled.self_nll_z.estimate',E2,note='英语用 lower，按有符号系数记录。读者内标准化，控制作者、读者、同家族')
    same(9,1,'摘要、¶5 · 全自读的合并似然名次',e2,'pooled.xsur_rank.first',E2,note='唯一最优。未标准化时第 7，MSQ 单任务第 50')
    same(9,720,'摘要、¶5、¶6 · 一一指派总数',e2,'pooled.xsur_rank.total',E2,note='完整枚举 6!。同一分母用于成功率排名')
    put(10,6,'摘要 · “每位读者”的字面断言（6/6）','V/E2.json::pooled.own_rank,pooled.xsur','panel::own_first',E2,
        note='仅 M5 第一。自写列内名次依次为 2、4、3、6、1、2。各列最低均为 M5。六个双中心化对角均负')
    same(11,483,'摘要、¶6 · 成功率并列首位次',e2,'pooled.success_rank.first',E2,note='前方 482 个方案')
    same(11,487,'摘要、¶6 · 成功率并列末位次',e2,'pooled.success_rank.last',E2,note='共 5 个方案并列')
    same(12,0,'摘要、¶6 · 通过单侧 Holm 检验的任务数',('V/refit.json','混合/refit'),'holm_passes',GLMM,note='三个校正 p 均高于 .05。内部锁定，以服务器结果为准')
    put(12,3,'摘要、¶6 · 检验分母','docs/prereg_v1.md::L36','cross::tasks',PROTO,note='支持原假设至少须通过两项。另做的 ±2 pp 等效检验仅 LME 通过')
    interval(13,'¶6 · 合并自读差 pp',e3,'pooled.primary',['−0.49','−1.41','+0.36'],E3,note='实例等权，661 个簇重抽')
    put(14,26,'¶6、¶9 · 非自读且跨家族的有向格数','V/transfer.json::cells','panel::foreign',PANEL,aux=True,note='36−6−4')
    interval(14,'¶6 · 熟悉度跨任务斜率 SD',t,'transfer.equal_task.familiarity_to_familiarity_z',
             ['+0.07144','+0.06648','+0.07638'],XFER,scale=1,aux=True)
    interval(15,'¶6 · 熟悉度预测成功 pp',t,'transfer.equal_task.familiarity_to_success_pp',
             ['−0.25','−0.66','+0.16'],XFER,scale=1,note='字段已经是 pp。三折等权，训练和评价共同重抽')
    same(16,240,'¶6 · 独立新图',('V/ledger-test-d.json','graphs/ledger-test-d'),'cohorts.test-d.new_graphs',
        gpath('ledger-test-d.json'),note='每域 120 图，每图 4 起点×36 格，受控主终点 34,560')
    desc=('graphs','v/design.py::render,verify_note + o/graphs.py::writer_check',TEST)
    put(17,12,'摘要、¶6 · 每份显式笔记的边数','V/test-d/cases.json::[*].stages[0]','graphs/test-d/details::edges',desc,aux=True)
    put(17,60,'摘要、¶6 · 固定长度的实际单位','V/test-d/write_M*.json::rows[*].style.code','graphs/test-d/details::words',desc,aux=True,
        note='1,440 份均为 60 个空白词，未要求不同作者呈现的字符或模型词元等长。分隔也可变')
    interval(18,'摘要、¶6 · 受控措辞自读差 pp',g,'arms.explicit.effect',['+0.67','−0.09','+1.43'],GPR,note='按图配对。拆步预测后组合，双侧 p 约 0.08345')
    put(19,'±2','摘要、¶6 · 等效界限 pp','docs/dialects_v2/PLAN_D.md::L23 + v/stats.py::describe','cross::tost_pp',PROTO,note='设定边界，TOST 为两项单侧 p 的较大值')
    same(19,'<0.001','¶6 · TOST p 上界',g,'arms.explicit.effect.tost',GPR,note='直接以未舍入 p 检查严格不等式')
    same(20,'11.9%','¶6 · 他称改自称的终点改答率',('V/test-d/diagnostics.json','graphs/test-d/diagnostics'),'labels.own_label__other_label.changed_given_valid',
        gpath('test-d/diagnostics.json'),scale=100,note='4,104/34,560，有效配对完整。与不标身份比较为另一对照')
    put(21,0,'¶6 · “准确率不变”的字面断言，净差 pp','P/analysis.json::graph.secondary.E8.accuracy.estimate','cross::framing.effect',
         ('cross','m/analyze.py::d_results + o/cross.py::paperproof','P/Supplement.zip!outcomes.npz::graph_{own,other}_label_test'),scale=100,
         note='自称 18,103，他称 18,117，净少 14。错转对 1,368，对转错 1,382，改答仍错 1,354。−0.04 pp [−0.42, +0.34]')
    # “不变”是严格相等，不允许把小于半个百分点的差当零。
    items[-1].update(status='不一致' if get('cross','framing.net')!=0 else '一致',cause='字面断言',expected=fmt(Source(-1,0,1,'0.00','','','','',''),get('cross','framing.effect'),100),recomputed=fmt(Source(-1,0,1,'0.00','','','','',''),get('cross','framing.effect'),100))
    put(22,50,'¶7 · 自由写作词数上限','V/test-d/write_M*.json::rows[*].notes.b50.budget','graphs/test-d/details::budgets.b50',desc,note='实均 19.49 词，非固定 50 词')
    same(22,'+2.71','摘要、¶7 · 最长档自读差 pp',g,'arms.b50.effect.estimate',GPR,scale=100,note='17,938/34,560 正确。此档点估计独立于预设的 5 减 50 交互')
    same(23,12,'摘要、¶7、边界 4 · 共同胜出作者对数',a,'posthoc.swaps.b50.same_winner',ppath('posthoc.swaps.b50'),note='按两方向的相反符号计数。余下 M3–M6 双方点估计均偏向自己')
    put(23,13,'摘要、¶7、边界 4 · 跨家族无序对分母','P/analysis.json::posthoc.swaps.b50.pairs','cross::pairs.b50.n',CROSS,note='15 对剔除 2 对同家族。共享模型和图，非独立试验')
    put(23,'+2.7060','¶7 · 互换分解还原值 pp','P/analysis.json::posthoc.swaps.b50.estimate','cross::pairs.b50.estimate',CROSS,
        scale=100,aux=True,note='12 对贡献 +2.21967，M3–M6 贡献 +0.48637。加总取未舍入值')
    for j,v in enumerate(['+54.69','−26.56']):
        same(24,v,'¶7 · M2–M5 方向示例 pp',a,'posthoc.swaps.b50.pairs.M2-M5.'+('first' if not j else 'second')+'.estimate',
             ppath('posthoc.swaps.b50'),scale=100,aux=True,note='仅展示方向，无法凭此识别能力与质量的因果交互')
    for b,arm,v,h in [(25,'shuffled','36.2%','随机分层'),(26,'adjacent','69.2%','逐边相邻')]:
        s=get('cross','order.'+arm)
        put(b,v,'¶8 · '+h+'正确率','V/order/score.json::arms.'+arm+'.worlds.estimate','cross::order.'+arm+'.mean',
            ('cross','v/order.py::summarize + o/cross.py::paperproof','P/Supplement.zip!outcomes.npz::order_'+arm+' ← '+ORDER),scale=100,
            note=f"{s['hits']}/{s['n']}，同批 160 张图"+('。直接保留一位得 36.1%，禁止从 36.15% 再舍入' if b==25 else ''))
    same(27,33,'摘要、¶8、¶9 · 相邻减随机 pp',o,'comparisons.adjacent_minus_shuffled.worlds.estimate',GORD,
        scale=100,note='1,904/5,760。按整点显示为 33，按裁定 D6 统一到一位为 +33.1 pp')
    same(27,'5,760','摘要、¶8 · 词元等长组数',('V/order/independent.json','order_length'),'token_matched',ORDERL,
        aux=True,note='5,760 组全通过，最大差 0。只含三种逐边版，紧凑版不在内')
    put(28,6,'¶8 · 按读者均值改善的读者数','V/order/score.json::comparisons.adjacent_minus_shuffled.by_reader[*].estimate','graphs/order/details::reader_increases',
        GORD,note='每人每版 960 终点。按 M1–M6 分别 +40.00、+36.77、+24.38、+41.25、+7.71、+48.23 pp')
    return items
if __name__=='__main__':
    a=story()
    print('新稿',Counter((q['aux'],q['status']) for q in a))
    print([(q['loc'],q['ref'],q['calc'],q['shown'],q['expected']) for q in a if q['status']!='一致'])

