import gradio as gr
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from model import AdvancedCifarCNN  # model.py dosyasından sınıfı çekiyoruz

# --- 1. AYARLAR ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = 'cifar10_advanced_model.pth'
CLASSES = ('Uçak ✈️', 'Otomobil 🚗', 'Kuş 🐦', 'Kedi 🐱', 'Geyik 🦌',
           'Köpek 🐶', 'Kurbağa 🐸', 'At 🐎', 'Gemi 🚢', 'Kamyon 🚚')

# --- 2. MODELİ YÜKLEME ---
model = AdvancedCifarCNN()
# Modeli CPU'ya map ederek yüklüyoruz (Inference için GPU şart değil ama varsa kullanır)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()  # Modeli değerlendirme moduna al (Dropout kapanır)
print("Model başarıyla yüklendi!")


# --- 3. GÖRÜNTÜ İŞLEME (PREPROCESSING) ---
# Dışarıdan gelen resmi modelin anlayacağı formata çevirmeliyiz
def transform_image(image):
    transform = transforms.Compose([
        transforms.Resize((32, 32)),  # Resmi 32x32'ye küçült
        transforms.ToTensor(),  # Tensöre çevir
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # Normalize et
    ])
    return transform(image).unsqueeze(0)  # Batch boyutu ekle (1, 3, 32, 32)


# --- 4. TAHMİN FONKSİYONU ---
def predict(image):
    if image is None:
        return None

    # Resmi işle
    image_tensor = transform_image(image).to(DEVICE)

    # Tahmin yap
    with torch.no_grad():
        outputs = model(image_tensor)
        # Softmax ile olasılıkları hesapla
        probabilities = F.softmax(outputs, dim=1)[0]

    # Gradio için {Etiket: Olasılık} sözlüğü oluştur
    confidences = {CLASSES[i]: float(probabilities[i]) for i in range(10)}

    return confidences


# --- 5. GRADIO ARAYÜZÜ ---
interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Bir Resim Yükleyin"),
    outputs=gr.Label(num_top_classes=3, label="Tahmin Sonuçları"),
    title="CIFAR-10 Görüntü Sınıflandırma Projesi",
    description="Eğittiğimiz CNN modeli, yüklediğiniz resmin şu 10 sınıftan hangisine ait olduğunu tahmin eder: Uçak, Otomobil, Kuş, Kedi, Geyik, Köpek, Kurbağa, At, Gemi, Kamyon.",
    theme="default"
)

# Arayüzü başlat (share=True diyerek herkese açık link oluşturuyoruz)
interface.launch(share=True, debug=True)