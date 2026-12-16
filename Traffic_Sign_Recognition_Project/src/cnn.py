import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report
import matplotlib.pyplot as plt

class TrafficDataset(Dataset):
    def __init__(self, images, labels, training=False):
        self.images = images
        self.labels = labels
        aug = [
            transforms.ToPILImage(),
            transforms.RandomRotation(12),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
            transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.9, 1.1)),
            transforms.ToTensor(),
        ] if training else [transforms.ToPILImage(), transforms.ToTensor()]
        self.transform = transforms.Compose(aug)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx]
        # Input images are RGB uint8 arrays.
        x = self.transform(image)
        return x, int(self.labels[idx])

class SmallCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.15),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(128, 128), nn.ReLU(),
                                        nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))

def train_cnn(X_train, y_train, X_val, y_val, epochs=12, batch_size=64, output_dir="models"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = sorted(np.unique(y_train).tolist())
    label_to_index = {label: i for i, label in enumerate(classes)}
    ytr = np.asarray([label_to_index[int(v)] for v in y_train])
    yva = np.asarray([label_to_index[int(v)] for v in y_val])
    train_loader = DataLoader(TrafficDataset(X_train, ytr, True), batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(TrafficDataset(X_val, yva, False), batch_size=batch_size, shuffle=False, num_workers=0)

    model = SmallCNN(len(classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    best_acc = -1
    history = {"train_loss": [], "val_accuracy": []}

    for epoch in range(epochs):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * xb.size(0)

        model.eval()
        pred_all, true_all = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                logits = model(xb.to(device))
                pred_all.extend(logits.argmax(1).cpu().numpy())
                true_all.extend(yb.numpy())
        acc = accuracy_score(true_all, pred_all)
        history["train_loss"].append(running / len(train_loader.dataset))
        history["val_accuracy"].append(acc)
        print(f"Epoch {epoch+1}/{epochs} - loss {history['train_loss'][-1]:.4f} - val_accuracy {acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "classes": classes,
                        "label_to_index": label_to_index}, Path(output_dir) / "cnn.pth")

    # Save training curves.
    Path("results").mkdir(exist_ok=True)
    fig, ax = plt.subplots()
    ax.plot(history["train_loss"], label="Training loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend()
    fig.tight_layout(); fig.savefig("results/cnn_training_loss.png"); plt.close(fig)
    fig, ax = plt.subplots()
    ax.plot(history["val_accuracy"], label="Validation accuracy")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy"); ax.legend()
    fig.tight_layout(); fig.savefig("results/cnn_validation_accuracy.png"); plt.close(fig)
    return model, classes

def evaluate_cnn(X_test, y_test, model_path="models/cnn.pth", output_dir="results"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device)
    classes = checkpoint["classes"]
    label_to_index = checkpoint["label_to_index"]
    model = SmallCNN(len(classes)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    ds = TrafficDataset(X_test, [label_to_index[int(v)] for v in y_test], False)
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)
    pred, true = [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for xb, yb in loader:
            pred.extend(model(xb.to(device)).argmax(1).cpu().numpy())
            true.extend(yb.numpy())
    elapsed = time.perf_counter() - t0
    pred_labels = [classes[i] for i in pred]
    true_labels = [classes[i] for i in true]
    acc = accuracy_score(true_labels, pred_labels)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay(confusion_matrix(true_labels, pred_labels), display_labels=classes).plot(
        ax=ax, cmap="Blues", colorbar=False, xticks_rotation="vertical"
    )
    ax.set_title("Confusion Matrix - CNN")
    fig.tight_layout(); fig.savefig(Path(output_dir) / "cnn_confusion_matrix.png", dpi=140); plt.close(fig)
    with open(Path(output_dir) / "cnn_report.txt", "w") as f:
        f.write(classification_report(true_labels, pred_labels, zero_division=0))
    print(f"CNN: accuracy={acc:.4f}, prediction={elapsed:.2f}s")
    return {"model": "cnn", "accuracy": acc, "prediction_seconds": elapsed,
            "milliseconds_per_image": 1000*elapsed/max(1, len(y_test))}
