import torch
import torch.nn as nn
import torch.optim as optim

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score, confusion_matrix, ConfusionMatrixDisplay

from torch.utils.data import TensorDataset, DataLoader

from torch.optim.lr_scheduler import StepLR

BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 12
RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)

data = np.load('pneumoniamnist.npz', allow_pickle=False)

train_images = data['train_images']
train_labels = data['train_labels']

val_images = data['val_images']
val_labels = data['val_labels']

test_images = data['test_images']
test_labels = data['test_labels']

print("Train shape:", train_images.shape)
print("Validation shape:", val_images.shape)
print("Test shape:", test_images.shape)

classes = ['Normal', 'Pneumonia']

plt.figure(figsize=(10, 4))

for i in range(6):

    plt.subplot(2, 3, i + 1)

    if i < 3:
        index = np.where(train_labels == 0)[0][i]
        plt.title("Normal")
    else:
        index = np.where(train_labels == 1)[0][i - 3]
        plt.title("Pneumonia")

    plt.imshow(train_images[index], cmap='gray')
    plt.axis('off')

plt.tight_layout()
plt.show()

normal_count = np.sum(train_labels == 0)
pneumonia_count = np.sum(train_labels == 1)

print("Normal samples:", normal_count)
print("Pneumonia samples:", pneumonia_count)

plt.bar(classes, [normal_count, pneumonia_count])
plt.title("Class Distribution")
plt.show()

# Normalize images to range [0, 1]
train_images = train_images.astype(np.float32) / 255.0
val_images = val_images.astype(np.float32) / 255.0
test_images = test_images.astype(np.float32) / 255.0

# Add channel dimension
train_images = np.expand_dims(train_images, axis=1)
val_images = np.expand_dims(val_images, axis=1)
test_images = np.expand_dims(test_images, axis=1)

# Convert to tensors
train_imgs_tensor = torch.tensor(train_images)
val_imgs_tensor = torch.tensor(val_images)
test_imgs_tensor = torch.tensor(test_images)

train_lbls_tensor = torch.tensor(train_labels).long().squeeze()
val_lbls_tensor = torch.tensor(val_labels).long().squeeze()
test_lbls_tensor = torch.tensor(test_labels).long().squeeze()

print(train_imgs_tensor.shape)

train_dataset = TensorDataset(train_imgs_tensor, train_lbls_tensor)
val_dataset = TensorDataset(val_imgs_tensor, val_lbls_tensor)
test_dataset = TensorDataset(test_imgs_tensor, test_lbls_tensor)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class CNN(nn.Module):

    def __init__(self):
        super(CNN, self).__init__()

        self.features = nn.Sequential(

            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 2)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        return x


model = CNN().to(device)

print(model)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

scheduler = StepLR(
    optimizer,
    step_size=4,
    gamma=0.5
)

train_losses = []
val_accuracies = []

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    scheduler.step()

    epoch_loss = running_loss / len(train_loader)
    train_losses.append(epoch_loss)

    # Validation
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    val_accuracies.append(accuracy)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] | "
        f"Loss: {epoch_loss:.4f} | "
        f"Validation Accuracy: {accuracy:.2f}%"
    )

plt.figure(figsize=(8, 4))

plt.plot(train_losses)

plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.show()

plt.figure(figsize=(8, 4))

plt.plot(val_accuracies)

plt.title("Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")

plt.show()

correct = 0
total = 0

all_labels = []
all_scores = []
all_predictions = []

misclassified = []

model.eval()

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        probabilities = torch.softmax(outputs, dim=1)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        all_labels.extend(labels.cpu().numpy())
        all_scores.extend(probabilities[:, 1].cpu().numpy())
        all_predictions.extend(predicted.cpu().numpy())

        for i in range(len(labels)):

            if predicted[i] != labels[i] and len(misclassified) < 6:

                misclassified.append(
                    (
                        images[i].cpu(),
                        predicted[i].cpu().item(),
                        labels[i].cpu().item()
                    )
                )

accuracy = 100 * correct / total

roc_auc = roc_auc_score(all_labels, all_scores)

print(f"Test Accuracy: {accuracy:.2f}%")
print(f"ROC-AUC: {roc_auc:.4f}")

cm = confusion_matrix(all_labels, all_predictions)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes
)

disp.plot()

plt.title("Confusion Matrix")
plt.show()

plt.figure(figsize=(12, 8))

for i, (image, pred, true_label) in enumerate(misclassified):

    plt.subplot(2, 3, i + 1)

    image = image.squeeze().numpy()

    plt.imshow(image, cmap='gray')

    plt.title(
        f"Pred: {classes[pred]}\nTrue: {classes[true_label]}"
    )

    plt.axis('off')

plt.tight_layout()
plt.show()

ROC_AUC_FINAL = roc_auc

ACCURACY_FINAL = accuracy

PARAMS_TOTAL = sum(p.numel() for p in model.parameters())

FINAL_SCORE = ROC_AUC_FINAL - (0.000001 * PARAMS_TOTAL)

print("Parameters:", PARAMS_TOTAL)
print("FINAL_SCORE:", FINAL_SCORE)
