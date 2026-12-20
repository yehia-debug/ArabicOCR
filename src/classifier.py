"""Transfer-learned ResNet18 character classifier: training, evaluation, inference."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from matplotlib.figure import Figure
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet18_Weights, resnet18

from src.segmenter import crop_char

SIZE = 64
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet stats for the backbone


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ink_white(img):
    """Dataset images may be dark-on-light; force white ink on black like the segmenter."""
    img = img.convert("L")
    return ImageOps.invert(img) if np.asarray(img).mean() > 127 else img


def frame(img):
    """Tight-crop and pad like the segmenter, so training matches what inference sees."""
    ink = cv2.threshold(np.asarray(ink_white(img)), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    box = cv2.boundingRect(ink)
    return Image.fromarray(crop_char(ink, box, SIZE) if box[2] else ink)


# No horizontal flip: mirroring turns Arabic letters into different shapes.
_base = [T.Lambda(frame), T.Grayscale(3), T.Resize((SIZE, SIZE))]
_end = [T.ToTensor(), T.Normalize(MEAN, STD)]
TRAIN_TF = T.Compose(_base + [T.RandomAffine(degrees=10, translate=(0.1, 0.1))] + _end)
EVAL_TF = T.Compose(_base + _end)


def build_model(num_classes, pretrained=True):
    """ResNet18 with a fresh linear head; grayscale is fed as 3 identical channels."""
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def train_step(model, optimizer, x, y):
    model.train()
    optimizer.zero_grad()
    loss = nn.functional.cross_entropy(model(x), y)
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def _predict_loader(model, loader, device):
    model.eval()
    true, pred = [], []
    for x, y in loader:
        pred += model(x.to(device)).argmax(1).tolist()
        true += y.tolist()
    return true, pred


def _write_report(true, pred, classes, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = list(range(len(classes)))
    report = classification_report(true, pred, labels=labels, target_names=classes,
                                   output_dict=True, zero_division=0)
    (out_dir / "evaluation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    # Arabic glyphs need a font that has them; the fallback list covers Windows and Linux.
    fam = ["Tahoma", "Arial", "DejaVu Sans"]
    fig = Figure(figsize=(9, 8))
    ax = fig.subplots()
    im = ax.imshow(confusion_matrix(true, pred, labels=labels), cmap="Blues")
    fig.colorbar(im)
    ax.set_xticks(labels, classes, fontfamily=fam)
    ax.set_yticks(labels, classes, fontfamily=fam)
    ax.set(xlabel="predicted letter", ylabel="true letter",
           title=f"Character accuracy {report['accuracy']:.3f}")
    fig.savefig(out_dir / "confusion_matrix.png", dpi=120)
    return report["accuracy"]


def train(data_dir, model_path, out_dir, epochs=10, batch_size=64, lr=1e-3, pretrained=True):
    """Fine-tune on data_dir/train/<class>/ and data_dir/val/<class>/; keep the best val epoch."""
    device = get_device()
    train_ds = ImageFolder(Path(data_dir) / "train", TRAIN_TF)
    val_ds = ImageFolder(Path(data_dir) / "val", EVAL_TF)
    if train_ds.classes != val_ds.classes:
        raise ValueError("train/ and val/ must contain the same class folders")
    idx_to_class = dict(enumerate(train_ds.classes))
    train_dl = DataLoader(train_ds, batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size)

    model = build_model(len(idx_to_class), pretrained).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(1, epochs + 1):
        for x, y in train_dl:
            loss = train_step(model, optimizer, x.to(device), y.to(device))
        true, pred = _predict_loader(model, val_dl, device)
        acc = float(np.mean(np.array(true) == np.array(pred)))
        print(f"epoch {epoch}/{epochs}  loss {loss:.4f}  val_acc {acc:.4f}")
        if acc > best:
            best = acc
            torch.save({"state_dict": model.state_dict(), "idx_to_class": idx_to_class}, model_path)

    model, _ = load_model(model_path)  # report on the best checkpoint, not the last epoch
    true, pred = _predict_loader(model, val_dl, device)
    return _write_report(true, pred, train_ds.classes, out_dir)


def load_model(model_path):
    ckpt = torch.load(model_path, map_location=get_device())
    idx_to_class = {int(k): v for k, v in ckpt["idx_to_class"].items()}
    model = build_model(len(idx_to_class), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(get_device()).eval(), idx_to_class


@torch.no_grad()
def predict(model, idx_to_class, crops):
    """Classify 64x64 uint8 crops (white ink on black) -> list of class names."""
    if not crops:
        return []
    x = torch.from_numpy(np.stack(crops)).float().div(255).unsqueeze(1).repeat(1, 3, 1, 1)
    x = T.functional.normalize(x, MEAN, STD)
    model.eval()
    idx = model(x.to(next(model.parameters()).device)).argmax(1).tolist()
    return [idx_to_class[i] for i in idx]
