# CIFAR-10 Görüntü Sınıflandırma Projesi 🚀

Bu proje, Derin Öğrenme dersi kapsamında geliştirilmiş, **CIFAR-10** veri seti üzerinde eğitilen özel bir **Konvolüsyonel Sinir Ağı (CNN)** modelini içerir. Proje, veri ön işleme, model eğitimi ve **Gradio** tabanlı etkileşimli bir web arayüzü ile uçtan uca bir çözüm sunmaktadır.

## 📋 Proje Hakkında

Bu çalışmada, hazır (pre-trained) bir model kullanılmadan, **sıfırdan tasarlanmış** bir CNN mimarisi geliştirilmiştir. Model, **Google Colab H100 GPU** altyapısı kullanılarak eğitilmiş ve test veri setinde **%87.89** doğruluk oranına ulaşmıştır.

### Öne Çıkan Özellikler
* **Özel CNN Mimarisi:** 3 ana bloktan oluşan, Batch Normalization ve Dropout katmanları ile güçlendirilmiş derin bir yapı.
* **Veri Artırma (Data Augmentation):** `RandomHorizontalFlip` ve `RandomCrop` teknikleri ile modelin genelleme yeteneği artırıldı.
* **Yüksek Performans:** 20 Epoch sonunda %87.89 test başarısı.
* **Kullanıcı Dostu Arayüz:** Gradio ile geliştirilen arayüz sayesinde kullanıcılar kendi yükledikleri resimleri anlık olarak sınıflandırabilirler.

## 📂 Proje Yapısı

```bash
CIFAR10-Project/
├── model.py                  # PyTorch ile tasarlanmış CNN model mimarisi
├── train.py                  # Eğitim döngüsü, veri yükleme ve kayıp/başarı grafikleri
├── serve.py                  # Gradio arayüzü ve tahminleme (Inference) kodları
├── cifar10_advanced_model.pth # Eğitilmiş model ağırlıkları (State Dict)
├── requirements.txt          # Gerekli Python kütüphaneleri
└── README.md                 # Proje dokümantasyonu
```
## Konu: CIFAR-10 veri seti üzerinde nesne sınıflandırma.

#### Önemi: Görüntü sınıflandırma, otonom araçlar (yoldaki objeleri tanıma), güvenlik sistemleri ve medikal görüntüleme gibi alanların temel taşıdır. Bu projede, bu sistemlerin nasıl öğrendiğini simüle ediyoruz.

#### Literatür: Literatürde bu problem için LeNet-5, AlexNet ve VGG-16 gibi modeller kullanılmıştır. Biz, kaynak verimliliği ve eğitim hızı açısından özelleştirilmiş (Custom) bir CNN mimarisi tasarlamayı tercih ettik.

## B. Yöntem ve Algoritma Seçimi 
#### Neden CNN?: Geleneksel Yapay Sinir Ağları (MLP), görüntüdeki piksellerin uzamsal ilişkisini (komşuluklarını) kaybeder. CNN (Evrişimli Sinir Ağları), görüntüdeki kenar, doku ve şekil gibi özellikleri koruyarak öğrendiği için tercih edilmiştir.

#### Model Tercihi: Modelimizde Batch Normalization kullanarak eğitimi hızlandırdık ve Dropout katmanları ekleyerek modelin ezberlemesini (overfitting) engelledik. Bu, standart bir CNN'e göre daha kararlı (robust) sonuçlar verdi.