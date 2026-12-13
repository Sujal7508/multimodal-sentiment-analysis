"""CNN for facial-emotion recognition on FER-2013 (48x48 grayscale, 7 classes).

python -m training.train_cnn --data data/fer2013 --epochs 30
"""

import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from training.plots import plot_confusion_matrix, plot_history


class EmotionCNN(nn.Module):
    def __init__(self, n_classes: int = 7):
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1),
                nn.BatchNorm2d(o),
                nn.ReLU(),
                nn.Conv2d(o, o, 3, padding=1),
                nn.BatchNorm2d(o),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout(0.25),
            )

        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 6 * 6, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, n_classes)
        )

    def forward(self, x):
        return self.head(self.features(x))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/fer2013")
    p.add_argument("--epochs", type=int, default=30)
    args = p.parse_args()

    tf_train = transforms.Compose(
        [
            transforms.Grayscale(),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
        ]
    )
    tf_test = transforms.Compose([transforms.Grayscale(), transforms.ToTensor()])
    train = DataLoader(datasets.ImageFolder(f"{args.data}/train", tf_train), batch_size=64, shuffle=True)
    test = DataLoader(datasets.ImageFolder(f"{args.data}/test", tf_test), batch_size=256)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = EmotionCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=3)
    loss_fn = nn.CrossEntropyLoss()
    history = {"train_loss": [], "test_acc": []}
    y_true, y_pred = [], []

    for epoch in range(args.epochs):
        model.train()
        for x, y in train:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
        model.eval()
        correct = total = 0
        y_true, y_pred = [], []
        with torch.no_grad():
            for x, y in test:
                pred = model(x.to(device)).argmax(1).cpu()
                correct += (pred == y).sum().item()
                total += len(y)
                y_true += y.tolist()
                y_pred += pred.tolist()
        sched.step(1 - correct / total)
        history["train_loss"].append(loss.item())
        history["test_acc"].append(correct / total)
        print(f"epoch {epoch + 1}: loss={loss.item():.4f} test_acc={correct / total:.4f}")
    torch.save(model.state_dict(), "artifacts/emotion_cnn.pt")
    plot_history(history)
    plot_confusion_matrix(y_true, y_pred, train.dataset.classes)


if __name__ == "__main__":
    main()
