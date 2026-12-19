# 按冻结样本的逐行标签复核 ALF、MSQ 及 LME 的补充拟合。使用归档脚本的 fit 和 prep。
source("analysis/detail.R",local=FALSE)
EXP <- "side"
D <- prep(fread(file.path(RES,"E4","glmm_input.csv")))
flags <- fread("flags.csv")
stopifnot(nrow(D)==nrow(flags))
D[,abort:=flags$abort]
D[,is_train:=flags$is_train]
A <- D[task=="alfworld"]
for(k in c("excl_parse_aborts","excl_reader_M4")) {
   d <- if(k=="excl_parse_aborts") A[abort==0] else droplevels(A[reader!="M4"])
   m <- fit(base_formula,d)
   ex_fit(m,k,"self")
}
d <- D[task=="musique"]
m <- fit(success ~ self * is_train + same_family + writer + reader + (1|instance_id),d)
for(k in c("self","is_train","self:is_train")) ex_fit(m,"source",k)
d <- D[task=="longmemeval"]
d[,iw:=factor(paste(instance_id,writer,sep=":"))]
d[,ir:=factor(paste(instance_id,reader,sep=":"))]
m <- fit(base_formula,d)
ex_fit(m,"lme300_base","self")
m <- fit(success ~ self + same_family + writer + reader + (1|instance_id) + (1|iw) + (1|ir),d)
ex_fit(m,"lme300_crossed","self")
