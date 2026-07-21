"""Train either a frozen-feature linear probe or residual adapter."""
from __future__ import annotations
import argparse,csv,json,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from common import artifact, json_dump, load_config, parameter_count, seed_everything
from evaluate import evaluate_logits
from models import ResidualAdapter

def append_row(path,row):
 exists=path.exists()
 with open(path,'a',newline='') as f:
  w=csv.DictWriter(f,fieldnames=row.keys());
  if not exists:w.writeheader()
  w.writerow(row)

def main():
 p=argparse.ArgumentParser();p.add_argument('--method',choices=['linear_probe','adapter'],required=True);p.add_argument('--shots',type=int,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--config',default='configs/default.yaml');p.add_argument('--learning-rate',type=float,default=None);p.add_argument('--overwrite',action='store_true');a=p.parse_args();cfg=load_config(a.config);seed_everything(a.seed)
 ckpt=artifact(cfg,'checkpoints',f'{a.method}_{a.shots}shot_seed{a.seed}.pt')
 if ckpt.exists() and not a.overwrite: print('checkpoint exists; skipping',ckpt);return
 f=artifact(cfg,'features');x=torch.load(f/'train_image_features.pt',weights_only=True).float();y=torch.load(f/'train_labels.pt',weights_only=True);tx=torch.load(f/'test_image_features.pt',weights_only=True).float();ty=torch.load(f/'test_labels.pt',weights_only=True);t=torch.load(f/'text_features.pt',weights_only=True).float();meta=json.load(open(f/'metadata.json'))
 split=json.load(open(artifact(cfg,'splits',f'{a.shots}shot_seed{a.seed}.json')));tr=torch.tensor(split['train_indices']);va=torch.tensor(split['validation_indices']);device='cuda' if torch.cuda.is_available() else 'cpu'; dim=x.shape[1]
 if a.method=='linear_probe': model=nn.Linear(dim,cfg['experiment']['classes']); text=None
 else: model=ResidualAdapter(dim,cfg['adapter']['bottleneck_dim'],cfg['adapter']['alpha']); text=t
 model.to(device); lr=a.learning_rate or cfg['experiment']['learning_rate'];opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=cfg['experiment']['weight_decay']);loader=DataLoader(TensorDataset(x[tr],y[tr]),batch_size=min(cfg['experiment']['batch_size'],len(tr)),shuffle=True);history=[];best_acc=-1;best_state=None;best_epoch=0;stale=0;start=time.perf_counter()
 for epoch in range(1,cfg['experiment']['epochs']+1):
  model.train();losses=[]
  for bx,by in loader:
   bx,by=bx.to(device),by.to(device);opt.zero_grad()
   logits=model(bx) if a.method=='linear_probe' else meta['logit_scale']*model(bx)@text.to(device).T
   loss=F.cross_entropy(logits,by);loss.backward();opt.step();losses.append(loss.item())
  with torch.no_grad():
   if a.method=='linear_probe':
    vl=model(x[va].to(device));v_loss=F.cross_entropy(vl,y[va].to(device)).item();v_acc=(vl.argmax(1).cpu()==y[va]).float().mean().item()
   else:
    ev=evaluate_logits(model,x[va],y[va],text,meta['logit_scale'],cfg['experiment']['batch_size'],device);v_loss,v_acc=ev['loss'],ev['top1']
  history.append({'epoch':epoch,'train_loss':sum(losses)/len(losses),'validation_loss':v_loss,'validation_accuracy':v_acc})
  if v_acc>best_acc:
   best_acc=v_acc;best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
  else: stale+=1
  if stale>=cfg['experiment']['patience']:break
 elapsed=time.perf_counter()-start;model.load_state_dict(best_state);inf_start=time.perf_counter()
 if a.method=='linear_probe':
  with torch.no_grad(): logits=model(tx.to(device)).cpu(); test_loss=F.cross_entropy(logits,ty).item();test_top1=(logits.argmax(1)==ty).float().mean().item();test_top5=(logits.topk(5,1).indices==ty[:,None]).any(1).float().mean().item()
 else:
  e=evaluate_logits(model,tx,ty,text,meta['logit_scale'],cfg['experiment']['batch_size'],device);logits,test_loss,test_top1,test_top5=e['logits'],e['loss'],e['top1'],e['top5']
 inf=time.perf_counter()-inf_start;torch.save({'state_dict':model.state_dict(),'method':a.method,'shots':a.shots,'seed':a.seed,'best_epoch':best_epoch,'best_validation_accuracy':best_acc,'config':cfg},ckpt);size=ckpt.stat().st_size
 json_dump(history,artifact(cfg,'logs',f'{a.method}_{a.shots}shot_seed{a.seed}_history.json'));torch.save({'logits':logits.half(),'predictions':logits.argmax(1),'labels':ty},artifact(cfg,'results',f'{a.method}_{a.shots}shot_seed{a.seed}_predictions.pt'))
 row={'method':a.method,'shots':a.shots,'seed':a.seed,'learning_rate':lr,'best_epoch':best_epoch,'trainable_parameters':parameter_count(model),'best_validation_accuracy':best_acc,'test_top1_accuracy':test_top1,'test_top5_accuracy':test_top5,'training_time_seconds':elapsed,'inference_time_seconds':inf,'checkpoint_size_bytes':size,'feature_extraction_time_seconds':meta['test_feature_seconds'],'training_loss':history[best_epoch-1]['train_loss'],'validation_loss':history[best_epoch-1]['validation_loss']};append_row(artifact(cfg,'results','all_results.csv'),row);print(row)
if __name__=='__main__':main()
