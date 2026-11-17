library(data.table)
library(ggplot2)
library(grid)
library(gridExtra)
args<-commandArgs(trailingOnly=TRUE);root<-args[1];report<-args[2];out<-file.path(root,'p0');font<-'Droid Sans Fallback'
main<-fread(file.path(report,'main_model_summary.csv'));pairs<-fread(file.path(out,'paired_intervals.csv'));models<-rbindlist(lapply(seq_len(nrow(main)),function(i)data.table(run=strsplit(main$run_names[i],';',fixed=TRUE)[[1]],model=main$model[i],dataset=main$dataset[i])))
base<-theme_minimal(base_family=font,base_size=10)+theme(panel.grid.minor=element_blank(),legend.position='bottom',plot.title=element_text(face='bold',size=15))
plots<-list()
a<-pairs[seed=='pooled'&family%in%c('fusion_vs_text','fusion_vs_graph')]
a[,label:=paste(dataset,contrast,sep=' · ')]
p1<-ggplot(a,aes(x=delta_auc,y=reorder(label,delta_auc),colour=family))+geom_vline(xintercept=0,colour='grey65')+geom_errorbar(aes(xmin=delta_auc_lo,xmax=delta_auc_hi),orientation='y',width=.2)+geom_point(size=2)+labs(title='融合增益：组级配对 95% 区间',x='ΔAUROC',y=NULL,colour=NULL)+base
plots[['fusion_intervals']]<-p1
b<-pairs[seed=='pooled'&grepl('information_',family)]
p2<-ggplot(b,aes(x=delta_auc,y=contrast,colour=sub('information_','',family)))+geom_vline(xintercept=0,colour='grey65')+geom_errorbar(aes(xmin=delta_auc_lo,xmax=delta_auc_hi),orientation='y',width=.15,position=position_dodge(width=.5))+geom_point(position=position_dodge(width=.5),size=2)+facet_wrap(~dataset,ncol=1)+labs(title='C0/C1/C2：组级配对 95% 区间',x='ΔAUROC',y=NULL,colour=NULL)+base
plots[['information_intervals']]<-p2
bins<-merge(fread(file.path(out,'reliability_bins.csv')),models,by='run');bins<-bins[n>0];bins[,n:=as.numeric(n)]
rb<-bins[,.(confidence=weighted.mean(as.numeric(confidence),n),accuracy=weighted.mean(as.numeric(accuracy),n)),by=.(dataset,model,phase,bin)]
p3<-ggplot(rb,aes(x=confidence,y=accuracy,colour=model))+geom_abline(slope=1,intercept=0,colour='grey65',linetype=2)+geom_line()+geom_point(size=1)+facet_grid(phase~dataset)+coord_equal(xlim=c(.45,1),ylim=c(0,1))+labs(title='预测置信度与实际正确率',x='置信度',y='正确率',colour=NULL)+base+theme(legend.text=element_text(size=7))
plots[['reliability']]<-p3
risk<-merge(fread(file.path(out,'risk_coverage.csv')),models,by='run');risk<-risk[phase=='calibrated'];gridvals<-seq(.05,1,.01)
agg<-risk[,{
  v<-lapply(gridvals,function(cov){i<-which(coverage>=cov)[1];list(requested=cov,coverage=coverage[i],risk=risk[i])});rbindlist(v)
},by=.(run,dataset,model)]
rc<-agg[,.(coverage=mean(coverage),risk=mean(risk)),by=.(dataset,model,requested)]
p4<-ggplot(rc,aes(x=coverage,y=risk,colour=model))+geom_line()+facet_wrap(~dataset,ncol=2)+labs(title='保留高置信度预测后的错误率',x='实际保留比例（种子均值）',y='错误率（种子均值）',colour=NULL)+base+theme(legend.text=element_text(size=7))
plots[['risk_coverage']]<-p4
history<-fread(file.path(out,'training_curves.csv'));ir<-fread(file.path(report,'information_paired_seeds.csv'))[contrast=='C2 - C1'];selected<-rbind(ir[,.(run=run_high,view='C2',dataset,family)],ir[,.(run=run_low,view='C1',dataset,family)]);selected<-unique(selected)
h<-merge(history,selected,by='run',suffixes=c('','_pair'))
p5<-ggplot(h,aes(x=epoch,y=val_loss,colour=view,group=run,linetype=view))+geom_line(alpha=.7)+geom_point(size=.8)+facet_grid(family_pair~dataset,scales='free_y')+labs(title='C1/C2 验证损失：完整已保存训练轨迹',x='epoch',y='验证 NLL',colour=NULL,linetype=NULL)+base
plots[['convergence']]<-p5
opp<-merge(fread(file.path(out,'opposite_label_pair_summary.csv')),models,by='run')
pp<-opp[,.(rank=mean(mean_pair_ranking),sd=sd(mean_pair_ranking),pairs=first(n_pairs)),by=.(dataset,model)]
p6<-ggplot(pp,aes(x=rank,y=model,colour=dataset))+geom_errorbar(aes(xmin=rank-sd,xmax=rank+sd),orientation='y',width=.2,position=position_dodge(width=.5))+geom_point(size=2,position=position_dodge(width=.5))+labs(title='同组成、相反标签结构对：排序正确比例',x='排序正确比例 ± 种子标准差',y=NULL,colour=NULL)+base
plots[['same_composition_pairs']]<-p6
cairo_pdf(file.path(out,'p0_report.pdf'),width=11.7,height=8.3,family=font)
for(p in plots)print(p)
grid.newpage();grid.text('统计与解释边界',x=.05,y=.94,just='left',gp=gpar(fontfamily=font,fontsize=18,fontface='bold'))
grid.text(paste(c('54 组对照；每组 3 个种子及合并结果，共 216 行；每组 2000 次结构/组成组 bootstrap。','95% 区间只反映给定训练种子和当前划分下的测试组抽样波动；不是多划分或新种子的不确定性。','当前 54 组对照均为探索性。McNemar 是未调整组内相关性的补充描述，不用作主要推断。','机制对照继续保留基线漂移和独立诊断标记；合并结果也标明协议混合情况。','可靠性曲线按分箱样本数汇总三个种子；risk–coverage 相同置信度整体纳入，曲线为种子均值。','同组成相反标签结构对会重叠，排序比例为描述性结果，不能把每一对当作独立样本。','训练轨迹能展示早停及损失变化；不能单凭曲线证明已达到最优收敛。'),collapse='\n\n'),x=.05,y=.83,just=c('left','top'),gp=gpar(fontfamily=font,fontsize=11,lineheight=1.3))
dev.off()
fwrite(a,file.path(out,'fusion_interval_summary.csv'));fwrite(b,file.path(out,'information_interval_summary.csv'));fwrite(rb,file.path(out,'reliability_plot_source.csv'));fwrite(rc,file.path(out,'risk_plot_source.csv'));fwrite(pp,file.path(out,'pair_ranking_plot_source.csv'))
# Editable figure exports and R previews.
figdir<-file.path(out,'figures');dir.create(figdir,showWarnings=FALSE)
for(name in names(plots)){
 svglite::svglite(file.path(figdir,paste0(name,'.svg')),width=11.7,height=8.3);print(plots[[name]]);dev.off()
 png(file.path(figdir,paste0(name,'.png')),width=1800,height=1250,res=150,type='cairo');print(plots[[name]]);dev.off()
}
