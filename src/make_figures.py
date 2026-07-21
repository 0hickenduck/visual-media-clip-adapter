from __future__ import annotations
import argparse,json
import matplotlib.pyplot as plt
import numpy as np,pandas as pd,torch
from torchvision.datasets import CIFAR100
from common import artifact,load_config

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',default='configs/default.yaml');a=p.parse_args();cfg=load_config(a.config);plt.style.use('seaborn-v0_8-whitegrid');res=artifact(cfg,'results');figdir=artifact(cfg,'figures');gal=artifact(cfg,'galleries');r=pd.read_csv(res/'all_results.csv');s=pd.read_csv(res/'summary_results.csv');
 # Figure 1
 fig,ax=plt.subplots(figsize=(7,4.5));z=r[r.method=='zero_shot'].iloc[0];ax.scatter([0],[z.test_top1_accuracy],label='zero-shot CLIP',s=55)
 for method,label in [('linear_probe','linear probe'),('adapter','residual adapter')]:
  q=s[s.method==method].sort_values('shots');ax.errorbar(q.shots,q.top1_mean,yerr=q.top1_std,marker='o',capsize=4,label=label)
 ax.set(xlabel='labeled examples per class',ylabel='test top-1 accuracy',xticks=[0,1,4,16]);ax.legend();fig.tight_layout();fig.savefig(figdir/'accuracy_vs_shots.png',dpi=180);plt.close(fig)
 # Figure 2
 fig,ax=plt.subplots(figsize=(7,4.5));q=s[s.shots.isin([16]) | (s.method=='zero_shot')];
 for _,v in q.iterrows():ax.scatter(v.parameters,v.top1_mean,s=65);ax.annotate(f"{v.method} ({int(v.shots)} shot)",(v.parameters,v.top1_mean),xytext=(5,5),textcoords='offset points')
 ax.set_xscale('symlog',linthresh=1);ax.set(xlabel='trainable parameters',ylabel='test top-1 accuracy');fig.tight_layout();fig.savefig(figdir/'accuracy_vs_parameters.png',dpi=180);plt.close(fig)
 # Figure 3
 fig,ax=plt.subplots(1,2,figsize=(9,4));
 for method in ['linear_probe','adapter']:
  h=json.load(open(artifact(cfg,'logs',f'{method}_16shot_seed0_history.json')));d=pd.DataFrame(h);ax[0].plot(d.epoch,d.train_loss,label=method);ax[1].plot(d.epoch,d.validation_accuracy,label=method)
 ax[0].set(xlabel='epoch',ylabel='training loss');ax[1].set(xlabel='epoch',ylabel='validation accuracy');ax[1].legend();fig.tight_layout();fig.savefig(figdir/'training_validation_curves_16shot.png',dpi=180);plt.close(fig)
 # Figure 4: first 12 deterministic transitions for adapter 16 shot seed 0
 meta=json.load(open(artifact(cfg,'features','metadata.json')));names=meta['class_names'];zero=torch.load(res/'zero_shot_predictions.pt',weights_only=True);ad=torch.load(res/'adapter_16shot_seed0_predictions.pt',weights_only=True);dataset=CIFAR100(cfg['paths']['data_root'],train=False,download=False)
 zp,ap,y=zero['predictions'],ad['predictions'],ad['labels'];good=np.flatnonzero(((zp!=y)&(ap==y)).numpy())[:6];bad=np.flatnonzero(((zp==y)&(ap!=y)).numpy())[:6];sel=list(good)+list(bad)
 fig,axs=plt.subplots(3,4,figsize=(12,9));
 for ax,i in zip(axs.ravel(),sel):
  image,_=dataset[int(i)];ax.imshow(image);ax.axis('off');kind='fixed' if i in good else 'regressed';zc=float(torch.softmax(zero['logits'][i].float(),0)[zp[i]]);ac=float(torch.softmax(ad['logits'][i].float(),0)[ap[i]]);ax.set_title(f'{kind} #{i}\ntrue: {names[y[i]]}\nzero: {names[zp[i]]} ({zc:.2f})\nadapter: {names[ap[i]]} ({ac:.2f})',fontsize=7)
 for ax in axs.ravel()[len(sel):]:ax.axis('off')
 fig.suptitle('First test examples by index: zero-shot prediction changes (16-shot, seed 0)');fig.tight_layout();fig.savefig(gal/'prediction_changes_16shot_seed0.png',dpi=180);plt.close(fig)
 # Figure 5: mean seed accuracies per class vs zero shot
 zclass=np.array(zero['class_accuracy']);preds=[torch.load(res/f'adapter_16shot_seed{k}_predictions.pt',weights_only=True)['predictions'] for k in cfg['experiment']['seeds']];aclass=np.mean([np.array([(p[y==i]==i).float().mean().item() for i in range(100)]) for p in preds],0);delta=aclass-zclass;idx=np.r_[np.argsort(delta)[-10:][::-1],np.argsort(delta)[:10]];colors=['tab:green']*10+['tab:red']*10
 fig,ax=plt.subplots(figsize=(9,7));ax.barh(range(20),delta[idx],color=colors);ax.set_yticks(range(20),[names[i] for i in idx]);ax.axvline(0,color='black',lw=.8);ax.invert_yaxis();ax.set(xlabel='mean adapter accuracy − zero-shot accuracy',title='Largest class-level changes (16-shot; adapter averaged across seeds)');fig.tight_layout();fig.savefig(figdir/'class_level_changes_16shot.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
