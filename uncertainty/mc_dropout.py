import torch

def mc_dropout_predict(model, x, n=20):
    model.train()
    preds = []
    for _ in range(n):
        preds.append(torch.softmax(model(x), dim=1))
    preds = torch.stack(preds)
    return preds.mean(0), preds.var(0)
