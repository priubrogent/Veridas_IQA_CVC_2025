import argparse
import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import os
import pandas as pd
from tqdm import tqdm
import time

class FlatFolderDataset(Dataset):
    def __init__(self, folder, transform=None):
        self.folder = folder
        self.image_paths = [os.path.join(folder, f)
                            for f in os.listdir(folder)
                            if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, os.path.basename(img_path)

parser = argparse.ArgumentParser(description="Infer MobileNetV2 on a flat folder of images")
parser.add_argument('--weights', type=str, required=True, help='Path to model weights (.pth)')
parser.add_argument('--data', type=str, required=True, help='Path to flat folder of images')
parser.add_argument('--output', type=str, required=True, help='Name of output CSV file (e.g. results.csv)')
parser.add_argument('--num_classes', type=int, default=4, help='Number of output classes')
args = parser.parse_args()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INPUT_SIZE = 224
BATCH_SIZE = 32

CLASS_NAMES = ["high", "medium", "low", "no"]

test_transforms = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

dataset = FlatFolderDataset(args.data, transform=test_transforms)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

model = models.mobilenet_v2(pretrained=False)
model.classifier[1] = nn.Linear(model.last_channel, args.num_classes)
model.load_state_dict(torch.load(args.weights, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

results = []
start_time = time.time()

with torch.no_grad():
    for inputs, filenames in tqdm(loader, desc="Inferencing"):
        inputs = inputs.to(DEVICE)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        for fname, pred in zip(filenames, preds.cpu().numpy()):
            class_name = CLASS_NAMES[pred] if pred < len(CLASS_NAMES) else f"class_{pred}"
            results.append({'filename': fname, 'predicted_class': class_name})

end_time = time.time()
total_time = end_time - start_time
avg_time = total_time / len(dataset)

print(f"\nProcessed {len(dataset)} images in {total_time:.2f} seconds.")
print(f"Average time per image: {avg_time:.4f} seconds")

df = pd.DataFrame(results)
df.to_csv(args.output, index=False)
print(f"Predictions saved to {args.output}")
