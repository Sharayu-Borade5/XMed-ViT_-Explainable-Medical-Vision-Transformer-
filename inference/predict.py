import torch

def predict(model, image):
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(image.unsqueeze(0)), dim=1)
