from PIL import Image
from pathlib import Path
import numpy as np

train_img_dir = Path("/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/data/train/ISIC2018_Task1-2_Training_Input")
label_img_dir = Path("/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/data/train/ISIC2018_Task1_Training_GroundTruth")

sizes = []
for img_path in list(train_img_dir.glob("*.jpg"))[:100]:  # Sample first 100
    img = Image.open(img_path)
    sizes.append(img.size)

print("TRAINING IMAGES")
sizes = np.array(sizes)
print(f"Number of images: {len(sizes)}")
print(f"Width  - min: {sizes[:,0].min()}, max: {sizes[:,0].max()}, mean: {sizes[:,0].mean():.0f}")
print(f"Height - min: {sizes[:,1].min()}, max: {sizes[:,1].max()}, mean: {sizes[:,1].mean():.0f}")

sizes = []
for img_path in list(label_img_dir.glob("*.png"))[:100]:  # Sample first 100
    img = Image.open(img_path)
    sizes.append(img.size)

print("LABELS: ")
sizes = np.array(sizes)
print(f"Number of images: {len(sizes)}")
print(f"Width  - min: {sizes[:,0].min()}, max: {sizes[:,0].max()}, mean: {sizes[:,0].mean():.0f}")
print(f"Height - min: {sizes[:,1].min()}, max: {sizes[:,1].max()}, mean: {sizes[:,1].mean():.0f}")