from __future__ import annotations
import argparse, numpy as np
import torch
from common import artifact, json_dump, load_config
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',default='configs/default.yaml');a=p.parse_args();cfg=load_config(a.config)
 labels=torch.load(artifact(cfg,'features','train_labels.pt'),weights_only=True).numpy()
 for shots in cfg['experiment']['shots']:
  for seed in cfg['experiment']['seeds']:
   rng=np.random.default_rng(seed); train=[]; val=[]
   for c in range(cfg['experiment']['classes']):
    ids=np.flatnonzero(labels==c); chosen=rng.permutation(ids)[:shots+cfg['experiment']['validation_per_class']]
    train.extend(map(int,chosen[:shots]));val.extend(map(int,chosen[shots:]))
   json_dump({'shots':shots,'seed':seed,'train_indices':sorted(train),'validation_indices':sorted(val)},artifact(cfg,'splits',f'{shots}shot_seed{seed}.json'))
if __name__=='__main__':main()
