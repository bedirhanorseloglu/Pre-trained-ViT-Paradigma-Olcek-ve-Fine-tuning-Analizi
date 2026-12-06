# Pre-trained Vision Transformer Modellerinde Paradigma/Ölçek ve Fine-tuning Stratejisinin Doğruluk, Kalibrasyon ve Bozulma Dayanıklılığına Etkisi

**Impact of Pre-training Regime and Fine-tuning Strategy on Accuracy, Calibration, and Corruption Robustness in Vision Transformers**

**Yazar:** Bedirhan Örseloğlu  
**Kurum:** Karadeniz Teknik Üniversitesi, Fen Bilimleri Enstitüsü, Yapay Zeka ve Veri Mühendisliği Anabilim Dalı  

---

## Özet

Bu depo, aynı `ViT-Base` backbone yapısını paylaşan üç yaygın açık ağırlıklı model (**ImageNet-1k Supervised ViT-B/16**, **LVD-142M Self-Supervised DINOv2 ViT-B/14** ve **WIT-400M Multimodal CLIP ViT-B/16**) ile eş çıkarım gecikmesi bandındaki modern CNN referansını (**ConvNeXt-Tiny**) **Oxford-IIIT Pet (37 sınıf)** veri kümesi üzerinde tek bir veri sızıntısız protokolde karşılaştıran deney kodlarını, deney çıktılarını ve iki sütunlu IEEE LaTeX bildirisini içerir.

### Temel Bulgular
- **Az Veride (%10, 294 görüntü) Full Fine-Tuning Düşüşü:** Full Fine-Tuning tüm modellerde düşük doğruluk ve aşırı özgüvenli hata üretirken (`ConvNeXt Full` %62,41, ECE `0,5675`), `DINOv2 Linear` (%91,63, ECE `0,0974`) ve `DINOv2 LoRA` (%90,35) yüksek genelleme sağlamıştır.
- **Tam Veride (%100) Parametre Verimliliği:** LoRA, parametrelerin yalnızca `%0,29–%0,55`'ini güncelleyerek ve `%30–%35` daha az VRAM kullanarak `ViT-Sup` (+1,12 puan) ve `CLIP` (+0,62 puan) modellerinde Full Fine-Tuning üzerine çıkmış, `DINOv2` modelinde eşdeğer tepe doğruluk (%95,50 vs. %95,26) sağlamıştır.
- **Bozulma Dayanıklılığı ve Kalibrasyon:** Dört sentetik bozulma (`Gaussian Noise`, `Gaussian Blur`, `Low Contrast`, `Patch Occlusion`) altında Full Fine-Tuning, LoRA'ya kıyasla dört modelin tamamında ortalama doğruluğu (`mCA`) 1,0–4,0 puan düşürürken `CLIP LoRA` en düşük bozulma ECE değerini (`0,0844`) korumuştur.
- **İstatistiksel Doğrulama:** Nadeau–Bengio varyans düzeltmeli ve Holm–Bonferroni çoklu test düzeltmeli t-testleri, 5-fold Stratified Cross-Validation analizinde DINOv2 üstünlüğünün tüm referans modellere karşı anlamlı olduğunu ($p_{\text{NB-Holm}} \le 0{,}0408$) doğrulamıştır.

---

## Depo Yapısı

```text
.
├── deneyler.ipynb                     # Uçtan uca tüm deneyleri ve grafikleri üreten modüler notebook
├── paper/
│   ├── main.tex                       # IEEEtran iki sütunlu Türkçe LaTeX bildiri kaynağı
│   ├── references.bib                 # 21 doğrulanmış akademik kaynak (BibTeX)
│   ├── main.pdf                       # Derlenmiş 7 sayfalık bildiri PDF'i
│   └── figures/                       # 9 vektörel PDF şekil (fig1..fig9)
├── outputs/
│   ├── tables/                        # Tüm deney CSV/JSON tabloları (Grid Search, ana deneyler, bozulma, CV, testler)
│   └── figures/                       # Yüksek çözünürlüklü PNG ve vektörel PDF grafikler
├── bildiri_overleaf.zip               # Overleaf'e doğrudan yüklenebilir kaynak paketi
├── PROJE_OZETI_VE_YOL_HARITASI.md     # Deney tasarımı ve yol haritası özeti
└── requirements.txt                   # Python bağımlılıkları
```

---

## Yeniden Üretilebilirlik

1. Python 3.11+ sanal ortamı oluşturun ve bağımlılıkları kurun:
   ```bash
   python -m venv .venv
   pip install -r requirements.txt
   ```
2. `deneyler.ipynb` dosyasını açıp hücreleri sırayla çalıştırın. Oxford-IIIT Pet veri kümesi `torchvision` aracılığıyla otomatik olarak `data/` klasörüne indirilir.
3. Önceden hesaplanmış deney tabloları `outputs/tables/` altında saklandığından, notebook doğrudan mevcut sonuçları okuyup tüm tabloları ve `outputs/figures/` grafiklerini hızlıca yeniden üretebilir.
