from pathlib import Path
from collections import Counter
import json
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score, f1_score, accuracy_score
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/processed/faces_v4"
OUT = ROOT / "ml/models/v5"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 3
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

class Faces(Dataset):
    def __init__(self, split):
        self.samples = []

        for category in sorted((DATA / split).iterdir()):
            if not category.is_dir():
                continue

            label = int(category.name != "original")

            for video in sorted(category.iterdir()):
                if not video.is_dir():
                    continue

                images = sorted(video.glob("*.jpg"))

                if len(images) > 12:
                    indices = np.linspace(0, len(images)-1, 12, dtype=int)
                    images = [images[i] for i in indices]

                self.samples.extend((p, label) for p in images)

        augmentation = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(5),
            transforms.ColorJitter(0.15, 0.15, 0.15)
        ] if split == "train" else []

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            *augmentation,
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label

def main():
    datasets = {s: Faces(s) for s in ("train", "val", "test")}

    for split, dataset in datasets.items():
        print(split, len(dataset), Counter(y for _, y in dataset.samples))
        assert len(set(y for _, y in dataset.samples)) == 2

    counts = Counter(y for _, y in datasets["train"].samples)
    sample_weights = [1.0 / counts[y] for _, y in datasets["train"].samples]
    sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    loaders = {
        s: DataLoader(
            d, batch_size=BATCH_SIZE,
            shuffle=False,
            sampler=sampler if s == "train" else None,
            num_workers=0,
            pin_memory=(DEVICE.type == "cuda")
        )
        for s, d in datasets.items()
    }

    model = models.efficientnet_b0(
        weights=None
    )

    for parameter in model.features.parameters():
        parameter.requires_grad = False

    # All feature extractor parameters remain frozen.

    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(model.classifier[1].in_features, 2)
    )

    previous = ROOT / "ml/models/v3/deepguard_efficientnet_b0.pth"
    model.load_state_dict(torch.load(
        previous, map_location="cpu", weights_only=True
    )["model_state_dict"])
    print("V3 checkpoint loaded successfully.")
    model.to(DEVICE)

    trainable = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    total = sum(p.numel() for p in model.parameters())

    print("Trainable parameters:", trainable)
    print("Total parameters:", total)

    assert all(
        not p.requires_grad
        for p in model.features.parameters()
    )

    counts = Counter(y for _, y in datasets["train"].samples)

    weights = torch.tensor([
        len(datasets["train"]) / (2 * counts[0]),
        len(datasets["train"]) / (2 * counts[1])
    ], dtype=torch.float32, device=DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.00005,
        weight_decay=0.001
    )

    scaler = torch.amp.GradScaler(
        "cuda", enabled=(DEVICE.type == "cuda")
    )

    def run(split):
        training = split == "train"
        model.train(training)

        if training:
            model.features.eval()

        actual, predicted = [], []
        total_loss = 0

        with torch.set_grad_enabled(training):
            for x, y in tqdm(loaders[split], desc=split):
                x, y = x.to(DEVICE), y.to(DEVICE)

                if training:
                    optimizer.zero_grad(set_to_none=True)

                with torch.autocast(
                    device_type=DEVICE.type,
                    enabled=(DEVICE.type == "cuda")
                ):
                    output = model(x)
                    loss = criterion(output, y)

                if training:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

                total_loss += loss.item() * len(y)
                actual.extend(y.cpu().tolist())
                predicted.extend(output.argmax(1).cpu().tolist())

        return {
            "loss": total_loss / len(datasets[split]),
            "accuracy": accuracy_score(actual, predicted),
            "balanced_accuracy": balanced_accuracy_score(actual, predicted),
            "macro_f1": f1_score(actual, predicted, average="macro", zero_division=0),
            "confusion_matrix": confusion_matrix(actual, predicted).tolist(),
            "report": classification_report(
                actual, predicted,
                target_names=["REAL", "FAKE"],
                output_dict=True, zero_division=0
            )
        }

    best = -1
    stale = 0
    history = []
    checkpoint = OUT / "deepguard_efficientnet_b0.pth"

    for epoch in range(EPOCHS):
        train = run("train")
        val = run("val")

        history.append({
            "epoch": epoch + 1,
            "train": train,
            "val": val
        })

        (OUT / "training_history.json").write_text(
            json.dumps(history, indent=2)
        )

        print(f"Epoch {epoch+1}/{EPOCHS}")
        print(f"Train accuracy: {train['accuracy']:.2%}")
        print(f"Val accuracy: {val['accuracy']:.2%}")
        print(f"Val balanced accuracy: {val['balanced_accuracy']:.2%}")
        print(f"Val macro F1: {val['macro_f1']:.4f}")

        if val["macro_f1"] > best:
            best = val["macro_f1"]
            stale = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "model_name": "efficientnet_b0",
                "num_classes": 2,
                "best_val_macro_f1": best
            }, checkpoint)

            print("Best model saved.")
        else:
            stale += 1

        if stale >= 2:
            print("Early stopping.")
            break

    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location=DEVICE,
            weights_only=True
        )["model_state_dict"]
    )

    result = run("test")

    (OUT / "metrics.json").write_text(
        json.dumps(result, indent=2)
    )

    print(json.dumps(result, indent=2))
    print("Training complete:", checkpoint)

if __name__ == "__main__":
    main()
