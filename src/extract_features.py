from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR100
from transformers import CLIPModel, CLIPProcessor
from tqdm import tqdm
from common import artifact, json_dump, load_config

def collate_pil(batch):
    images, labels = zip(*batch)
    return list(images), torch.tensor(labels, dtype=torch.long)

def encode_images(model, processor, dataset, batch_size, workers, device):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True, collate_fn=collate_pil)
    fs, ys, ids = [], [], []
    with torch.inference_mode():
        offset = 0
        for images, labels in tqdm(loader, desc="encoding images"):
            pixel_values = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
            
            out_i = model.get_image_features(pixel_values=pixel_values)
            
            out_i = getattr(out_i, 'pooler_output', getattr(out_i, 'image_embeds', out_i))

            fs.append(F.normalize(out_i, dim=-1).cpu().half())

            ys.append(labels.cpu()); ids.append(torch.arange(offset, offset + len(labels)))
            offset += len(labels)
    return torch.cat(fs), torch.cat(ys), torch.cat(ids)

def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", default="configs/default.yaml"); p.add_argument("--force", action="store_true"); a=p.parse_args()
    cfg=load_config(a.config); out=artifact(cfg, "features")
    required=[out / x for x in ("train_image_features.pt", "test_image_features.pt", "text_features.pt")]
    if all(x.exists() for x in required) and not a.force:
        print("Feature cache already complete."); return
    device="cuda" if torch.cuda.is_available() else "cpu"; print("device:", device)
    processor=CLIPProcessor.from_pretrained(cfg["model"]["name"])
    model=CLIPModel.from_pretrained(cfg["model"]["name"]).eval().to(device)
    train=CIFAR100(cfg["paths"]["data_root"], train=True, download=True)
    test=CIFAR100(cfg["paths"]["data_root"], train=False, download=True)
    names=[x.replace("_", " ") for x in train.classes]
    prompts=[cfg["model"]["prompt"].format(class_name=x) for x in names]
    start=time.perf_counter()
    with torch.inference_mode():
        toks=processor(text=prompts, padding=True, return_tensors="pt").to(device)
        
        out_t = model.get_text_features(**toks)
        
        out_t = getattr(out_t, 'pooler_output', getattr(out_t, 'text_embeds', out_t))

        texts=F.normalize(out_t, dim=-1).cpu().half()

    text_seconds=time.perf_counter()-start
    start=time.perf_counter(); trf,try_,tri=encode_images(model,processor,train,cfg["model"]["batch_size"],cfg["model"]["num_workers"],device); train_seconds=time.perf_counter()-start
    start=time.perf_counter(); tef,tey,tei=encode_images(model,processor,test,cfg["model"]["batch_size"],cfg["model"]["num_workers"],device); test_seconds=time.perf_counter()-start
    for n,x in [("train_image_features.pt",trf),("train_labels.pt",try_),("train_ids.pt",tri),("test_image_features.pt",tef),("test_labels.pt",tey),("test_ids.pt",tei),("text_features.pt",texts)]: torch.save(x,out/n)
    json_dump({"model":cfg["model"]["name"],"class_names":names,"prompt":cfg["model"]["prompt"],"logit_scale":float(model.logit_scale.exp().item()),"text_seconds":text_seconds,"train_feature_seconds":train_seconds,"test_feature_seconds":test_seconds,"device":device},out/"metadata.json")
if __name__ == "__main__": main()
