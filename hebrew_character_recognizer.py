import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image


class HebrewLettersDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        image = Image.open(img_path).convert('L')  # grayscale
        if self.transform:
            image = self.transform(image)
        return image, label


def load_hhd_dataset(root_dir):
    image_paths = []
    labels = []
    letter_to_idx = {}
    idx = 0

    for letter in sorted(os.listdir(root_dir)):
        letter_path = os.path.join(root_dir, letter)
        if not os.path.isdir(letter_path):
            continue
        letter_to_idx[letter] = idx
        for fname in os.listdir(letter_path):
            if fname.lower().endswith(('png', 'jpg', 'jpeg')):
                image_paths.append(os.path.join(letter_path, fname))
                labels.append(idx)
        idx += 1

    return image_paths, labels, letter_to_idx


class HebrewCharacterRecognizer(nn.Module):

    def __init__(self, num_classes):
        super(HebrewCharacterRecognizer, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*7*7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x


def train(letter_to_idx, train_loader, val_loader, model):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    num_epochs = 15

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0
        correct = 0
        total = 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_loss = running_loss / total
        train_acc = correct / total

        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * imgs.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        val_loss /= total
        val_acc = correct / total

        print(f"Epoch {epoch+1}/{num_epochs}: "
              f"Train Loss {train_loss:.4f}, Train Acc {train_acc:.4f}, "
              f"Val Loss {val_loss:.4f}, Val Acc {val_acc:.4f}")

    torch.save({
        'model_state_dict': model.state_dict(),
        'letter_to_idx': letter_to_idx
    }, 'hebrew_character_recognizer.pth')

    print("Training completed and model saved!")


def resnet18(num_classes):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = models.resnet18(weights=None)  # train from scratch
    model.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3,
                            bias=False)  # already 3-channel
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device)


def get_loaders(transform):
    train_dir = 'hhd_dataset/TRAIN'
    train_paths, train_labels, letter_to_idx = load_hhd_dataset(train_dir)
    test_dir = 'hhd_dataset/TEST'
    val_paths, val_labels, _ = load_hhd_dataset(test_dir)
    train_dataset = HebrewLettersDataset(train_paths, train_labels, transform=transform)
    val_dataset = HebrewLettersDataset(val_paths, val_labels, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    return train_loader, val_loader, letter_to_idx


def run_heb_ocr():
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    train_loader, val_loader, letter_to_idx = get_loaders(transform)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_classes = len(letter_to_idx)
    cnn_model = HebrewCharacterRecognizer(num_classes).to(device)
    train(letter_to_idx, train_loader, val_loader, cnn_model)


def run_resnet():
    resnet_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.repeat(3, 1, 1)),
        transforms.Normalize([0.5] * 3, [0.5] * 3)
    ])
    train_loader, val_loader, letter_to_idx = get_loaders(resnet_transform)
    num_classes = len(letter_to_idx)
    train(letter_to_idx, train_loader, val_loader, resnet18(num_classes))


if __name__ == '__main__':
    run_resnet()
