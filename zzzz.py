import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import resnet34
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import numpy as np
from sklearn.metrics import classification_report

# =======================
# Settings
# =======================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

BATCH_SIZE = 16
LEARNING_RATE = 1e-4
NUM_EPOCHS = 30
IMG_SIZE = 224
PATIENCE = 8

# =======================
# Dataset
# =======================
class XrayDataset(Dataset):
    def __init__(self, df, root_dirs, img_size=224, mode='train'):
        self.df = df.reset_index(drop=True)
        self.root_dirs = root_dirs
        self.img_size = img_size
        self.mode = mode
        
        # Encode labels
        self.label_encoder = LabelEncoder()
        self.labels_encoded = self.label_encoder.fit_transform(self.df['Finding Labels'])
        self.num_classes = len(self.label_encoder.classes_)
        
        # Map image path for speed
        self.image_map = {}
        for root in root_dirs:
            if os.path.exists(root):
                for f in os.listdir(root):
                    self.image_map[f] = os.path.join(root, f)
        
        # Transforms
        if mode == 'train':
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])
            ])
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self.image_map.get(row['Image Index'])
        if img_path is None:
            raise FileNotFoundError(f"Image {row['Image Index']} not found")
        img = Image.open(img_path).convert("L")
        img = self.transform(img)
        label = torch.tensor(self.labels_encoded[idx], dtype=torch.long)
        return img, label

# =======================
# Model + Focal Loss
# =======================
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(weight=self.alpha, reduction='none')(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

def create_resnet34_grayscale(num_classes):
    model = resnet34(weights='IMAGENET1K_V1')
    # Conv1 -> grayscale
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    nn.init.kaiming_normal_(model.conv1.weight, mode='fan_out', nonlinearity='relu')
    # FC
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 1024),
        nn.BatchNorm1d(1024),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(1024, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        nn.Linear(512, num_classes)
    )
    return model

# =======================
# Metrics
# =======================
def calculate_metrics(all_preds, all_labels, class_names):
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))
    
    # Per-class accuracy
    class_correct = np.zeros(len(class_names))
    class_total = np.zeros(len(class_names))
    for i in range(len(all_labels)):
        class_total[all_labels[i]] += 1
        if all_labels[i] == all_preds[i]:
            class_correct[all_labels[i]] += 1
    print("\nPer-Class Accuracy:")
    for i, cls in enumerate(class_names):
        acc = 100 * class_correct[i] / class_total[i] if class_total[i] > 0 else 0
        print(f"  {cls:<20}: {acc:>6.2f}% ({int(class_correct[i])}/{int(class_total[i])})")

# =======================
# Training
# =======================
def train_xray_model():
    # Load data
    df = pd.read_csv("Data_Entry_2017.csv")
    IMAGE_ROOTS = ["images_1", "images_2", "images_3"]

    # Only single-label & images exist
    all_images = set()
    for folder in IMAGE_ROOTS:
        if os.path.exists(folder):
            all_images.update(os.listdir(folder))
    single_label_df = df[df['Finding Labels'].apply(lambda x: '|' not in str(x)) & df['Image Index'].isin(all_images)].copy()

    # Split
    train_df, val_df = train_test_split(single_label_df, test_size=0.2, random_state=42, stratify=single_label_df['Finding Labels'])

    # Dataset
    train_dataset = XrayDataset(train_df, IMAGE_ROOTS, IMG_SIZE, 'train')
    val_dataset = XrayDataset(val_df, IMAGE_ROOTS, IMG_SIZE, 'val')

    # Weighted sampler
    targets = train_dataset.labels_encoded
    class_sample_count = np.array([len(np.where(targets==t)[0]) for t in np.unique(targets)])
    class_weights = 1. / class_sample_count
    samples_weights = np.array([class_weights[t] for t in targets])
    samples_weights = torch.from_numpy(samples_weights).float()
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              sampler=WeightedRandomSampler(samples_weights, len(samples_weights)),
                              num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # Model
    model = create_resnet34_grayscale(train_dataset.num_classes).to(device)

    # Loss + optimizer
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)
    criterion = FocalLoss(alpha=class_weights_tensor)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(NUM_EPOCHS):
        model.train()
        train_correct = 0
        train_total = 0
        train_loss = 0.0
        train_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{NUM_EPOCHS}')

        for images, labels in train_bar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            train_bar.set_postfix({'loss': train_loss/(train_total/BATCH_SIZE), 'acc': 100.*train_correct/train_total})

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_acc = 100. * val_correct / val_total
        print(f"\nEpoch {epoch+1}: Train Acc: {100.*train_correct/train_total:.2f}%, Val Acc: {val_acc:.2f}%")

        scheduler.step()

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'class_names': train_dataset.label_encoder.classes_.tolist()
            }, 'best_xray_grayscale.pth')
            print("✅ Best model saved!")
            calculate_metrics(all_preds, all_labels, train_dataset.label_encoder.classes_)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print("⏹ Early stopping triggered")
                break

    return model

# =======================
# Inference
# =======================
class GrayscaleXrayClassifier:
    def __init__(self, model_path='best_xray_grayscale.pth'):
        checkpoint = torch.load(model_path, map_location=device)
        self.class_names = checkpoint['class_names']
        self.num_classes = len(self.class_names)
        self.device = device
        self.model = create_resnet34_grayscale(self.num_classes)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        print(f"Grayscale model loaded with {self.num_classes} classes")

    def predict(self, image_path):
        try:
            img = Image.open(image_path).convert("L")
            img_tensor = self.transform(img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                outputs = self.model(img_tensor)
                probs = torch.softmax(outputs, dim=1)
                conf, pred = torch.max(probs, 1)
            return self.class_names[pred.item()], conf.item()
        except Exception as e:
            return f"Error: {str(e)}", 0.0

# =======================
# Run Training
# =======================
if __name__ == "__main__":
    model = train_xray_model()
