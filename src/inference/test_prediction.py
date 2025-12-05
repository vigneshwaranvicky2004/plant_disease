import os
import sys
from pathlib import Path

from PIL import Image
import torch
import torchvision.transforms as transforms
from torchvision import datasets

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from models.vit_model import ViTClassifier

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT = Path("checkpoints/final_classifier.pth")
DATA_TRAIN = Path("dataset/final/train")
IMAGE_SIZE = 224

tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])


def main(img_path):
    train_ds = datasets.ImageFolder(str(DATA_TRAIN), transform=tf)
    classes = train_ds.classes

    model = ViTClassifier(num_classes=len(classes)).to(DEVICE)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
    model.eval()

    img = Image.open(img_path).convert("RGB")
    x = tf(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    pred_idx = int(probs.argmax())
    print("Prediction:", classes[pred_idx], "Conf:", probs[pred_idx])


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python test_prediction.py path/to/image.jpg")
    else:
        main(sys.argv[1])
