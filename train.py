import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from model import AdvancedCifarCNN
import matplotlib.pyplot as plt
import time

# --- 1. AYARLAR (H100 Gücüyle) ---
BATCH_SIZE = 128  # H100 için artırdık
LEARNING_RATE = 0.001
EPOCHS = 20  # Daha uzun eğitim
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"🚀 Kullanılan Cihaz: {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU Modeli: {torch.cuda.get_device_name(0)}")

# --- 2. VERİ SETİ ---
# Train seti için Augmentation (Zenginleştirme)
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Test seti (Sadece normalize)
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=train_transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=test_transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)


# --- 3. YARDIMCI FONKSİYON: ACCURACY HESAPLA ---
def calculate_accuracy(loader, model):
    correct = 0
    total = 0
    model.eval()  # Değerlendirme modu
    with torch.no_grad():
        for data in loader:
            images, labels = data
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100 * correct / total


# --- 4. EĞİTİM DÖNGÜSÜ ---
model = AdvancedCifarCNN().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)  # LR'yi zamanla azalt

history = {'train_loss': [], 'train_acc': [], 'test_acc': []}
start_time = time.time()

print(f"\nEğitim Başlıyor... ({EPOCHS} Epoch)")

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0

    for inputs, labels in trainloader:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    scheduler.step()  # Learning rate güncelle

    # Metrikleri Hesapla
    epoch_loss = running_loss / len(trainloader)
    train_acc = calculate_accuracy(trainloader, model)
    test_acc = calculate_accuracy(testloader, model)

    history['train_loss'].append(epoch_loss)
    history['train_acc'].append(train_acc)
    history['test_acc'].append(test_acc)

    print(f"Epoch [{epoch + 1}/{EPOCHS}] | "
          f"Loss: {epoch_loss:.4f} | "
          f"Train Acc: %{train_acc:.2f} | "
          f"Test Acc: %{test_acc:.2f}")

print(f"\n✅ Eğitim Tamamlandı! Toplam Süre: {(time.time() - start_time) / 60:.2f} dakika")

# --- 5. KAYDETME ---
torch.save(model.state_dict(), 'cifar10_advanced_model.pth')

# --- 6. GRAFİKLERİ ÇİZME ---
plt.figure(figsize=(12, 4))

# Loss Grafiği
plt.subplot(1, 2, 1)
plt.plot(history['train_loss'], label='Train Loss')
plt.title('Loss Değişimi')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

# Accuracy Grafiği
plt.subplot(1, 2, 2)
plt.plot(history['train_acc'], label='Train Acc')
plt.plot(history['test_acc'], label='Test Acc', linestyle='--')
plt.title('Accuracy Değişimi')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()

plt.show()