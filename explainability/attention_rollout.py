import torch

def attention_rollout(attentions):
    result = attentions[0]
    for attn in attentions[1:]:
        result = attn @ result
    return result.mean(1)
