import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

class MedicalDataset(Dataset):
    def __init__(self, root):
        self.samples = []
        for label in os.listdir(root):
            for img in os.listdir(os.path.join(root, label)):
                self.samples.append((os.path.join(root, label, img), int(label)))

        self.transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label
