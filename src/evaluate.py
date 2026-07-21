from __future__ import annotations
import torch
from common import accuracy

@torch.no_grad()
def evaluate_logits(model, features, labels, text_features, scale, batch_size, device):
    model.eval(); all_logits = []
    for i in range(0, len(features), batch_size):
        x = features[i:i+batch_size].to(device)
        z = model(x) if model is not None else x
        all_logits.append((scale * z @ text_features.to(device).T).cpu())
    logits = torch.cat(all_logits)
    m = accuracy(logits, labels)
    loss = torch.nn.functional.cross_entropy(logits, labels).item()
    return {"loss": loss, "top1": m[1], "top5": m[5], "logits": logits}
