from __future__ import annotations
import argparse, csv, json, time
import torch
from common import accuracy, artifact, load_config

def main():
 p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/default.yaml'); a=p.parse_args(); cfg=load_config(a.config); f=artifact(cfg,'features')
 x=torch.load(f/'test_image_features.pt',weights_only=True).float(); y=torch.load(f/'test_labels.pt',weights_only=True); t=torch.load(f/'text_features.pt',weights_only=True).float()
 meta=json.load(open(f/'metadata.json')); start=time.perf_counter(); logits=meta['logit_scale']*x@t.T; infer=time.perf_counter()-start; m=accuracy(logits,y)
 pred=logits.argmax(1); class_acc=[(pred[y==i]==i).float().mean().item() for i in range(100)]
 torch.save({'logits':logits.half(),'predictions':pred,'labels':y,'class_accuracy':class_acc},artifact(cfg,'results','zero_shot_predictions.pt'))
 row={'method':'zero_shot','shots':0,'seed':'na','learning_rate':'na','best_epoch':'na','trainable_parameters':0,'best_validation_accuracy':'na','test_top1_accuracy':m[1],'test_top5_accuracy':m[5],'training_time_seconds':0,'inference_time_seconds':infer,'checkpoint_size_bytes':0,'feature_extraction_time_seconds':meta['test_feature_seconds'],'training_loss':'na','validation_loss':'na'}
 path=artifact(cfg,'results','all_results.csv');
 with open(path,'w',newline='') as out: w=csv.DictWriter(out,fieldnames=row.keys()); w.writeheader(); w.writerow(row)
 print(row)
if __name__=='__main__': main()
