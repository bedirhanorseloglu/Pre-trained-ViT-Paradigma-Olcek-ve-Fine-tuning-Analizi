<div align="center">

# Pre-trained Vision Transformer Modellerinde Paradigma/Ölçek ve Fine-tuning Stratejisinin Doğruluk, Kalibrasyon ve Bozulma Dayanıklılığına Etkisi

### *Impact of Pre-training Regime and Fine-tuning Strategy on Accuracy, Calibration, and Corruption Robustness in Vision Transformers*

[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20%7C%20bfloat16-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![timm](https://img.shields.io/badge/timm-1.0.31-blue)](https://huggingface.co/docs/timm)
[![Dataset](https://img.shields.io/badge/Dataset-Oxford--IIIT%20Pet%20(37%20Classes)-2ca02c)](https://www.robots.ox.ac.uk/~vgg/data/pets/)
[![Paper](https://img.shields.io/badge/Bildiri-IEEEtran%20PDF-b31b1b?logo=adobeacrobatreader&logoColor=white)](paper/main.pdf)
[![Notebook](https://img.shields.io/badge/Deneyler-Jupyter%20Notebook-F37626?logo=jupyter&logoColor=white)](deneyler.ipynb)
[![License](https://img.shields.io/badge/License-All%20Rights%20Reserved-red)](LICENSE)

**Bedirhan Örseloğlu**  
Karadeniz Teknik Üniversitesi · Fen Bilimleri Enstitüsü · Yapay Zeka ve Veri Mühendisliği Anabilim Dalı  
[`orseloglubedirhan@gmail.com`](mailto:orseloglubedirhan@gmail.com)

[📄 Bildiri (PDF)](paper/main.pdf) · [📓 Deney Defteri (`deneyler.ipynb`)](deneyler.ipynb) · [📦 Overleaf Paketi (`bildiri_overleaf.zip`)](bildiri_overleaf.zip) · [📊 Ham Sonuç Tabloları](outputs/tables/)

</div>

---

## Çalışmanın Amacı

Vision Transformer (ViT) mimarileri bilgisayarlı görüde standart hale gelmiştir ancak sahadaki başarımı yalnızca mimari değil, seçilen pre-trained modelin eğitim rejimi (**paradigma ve ön eğitim veri ölçeği**) ile hedef göreve uyarlama stratejisi (**Linear Probing**, **LoRA**, **Full Fine-Tuning**) belirler.

Bu çalışma, aynı `ViT-Base` backbone yapısını paylaşan üç yaygın açık ağırlıklı model ile eş çıkarım gecikmesi bandındaki modern bir CNN referansını **Oxford-IIIT Pet (37 sınıf)** veri kümesi üzerinde tek bir veri sızıntısız protokolde kıyaslar:

| Model | Pre-training Rejimi | Ön Eğitim Verisi | `timm` Model Kodu | Parametre | Medyan Gecikme (`bfloat16`) |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **ViT-B/16 (Supervised)** | Etiketli (Supervised) | ImageNet-1k (1,3M) | `vit_base_patch16_224.augreg_in1k` | ~86M | 7,39 ms |
| **DINOv2 ViT-B/14 (SSL)** | Self-Supervised (SSL) | LVD-142M (142M) | `vit_base_patch14_dinov2.lvd142m` | ~86M | 6,63 ms |
| **CLIP ViT-B/16 (Multimodal)** | Görüntü–Metin Contrastive | WIT-400M (400M) | `vit_base_patch16_clip_224.openai` | ~86M | **6,55 ms** |
| **ConvNeXt-Tiny (CNN)** | Etiketli Modern CNN | ImageNet-1k (1,3M) | `convnext_tiny.fb_in1k` | ~28,9M | 8,29 ms |

---

## Temel Bulgular

1. **Az Veride (%10, 294 görüntü) Full Fine-Tuning Düşüşü ve Aşırı Özgüven:**  
   Full Fine-Tuning tüm modellerde doğruluk kaybına ve yüksek kalibrasyon hatasına yol açmıştır (`ConvNeXt Full`: **%62,41** doğruluk, **0,5675 ECE**; `CLIP Full`: **%75,42**, **0,4940 ECE**). Buna karşın `DINOv2 Linear` (**%91,63**, **0,0974 ECE**) ve `DINOv2 LoRA` (**%90,35**) yüksek genelleme sağlamıştır.
2. **Tam Veride (%100) Parametre ve Bellek Verimliliği:**  
   LoRA, ağırlıkların yalnızca **%0,29–%0,55**'ini güncelleyerek ve **%30–%35 daha az VRAM** tüketerek `ViT-Sup` (**+1,12 puan**) ve `CLIP` (**+0,62 puan**) modellerinde Full Fine-Tuning üzerine çıkmış, `DINOv2` modelinde eşdeğer tepe doğruluk (**%95,50** vs. **%95,26**) üretmiştir.
3. **Bozulma Altında Özellik Bozulması (*Feature Distortion*) ve Kalibrasyon:**  
   Dört sentetik bozulma (`Gaussian Noise`, `Gaussian Blur`, `Low Contrast`, `Patch Occlusion`) altında Full Fine-Tuning, LoRA'ya kıyasla dört modelin tamamında ortalama doğruluğu (`mCA`) **1,0–4,0 puan** düşürmüştür. Bozulmuş görüntülerde en güvenilir olasılık tahminini **Multimodal CLIP + LoRA** (**0,0844 ECE**) korumuştur.
4. **İstatistiksel Doğrulama (Nadeau–Bengio & Holm–Bonferroni):**  
   Örtüşen eğitim kümeleri yanlılığını düzelten Nadeau–Bengio t-testi ve Holm–Bonferroni çoklu test düzeltmesi uygulandığında, 5-fold Stratified Cross-Validation analizinde `DINOv2` üstünlüğü üç referans modelin tamamına karşı istatistiksel olarak anlamlı kalmıştır ($p_{\text{NB-Holm}} \le 0{,}0408$).

---

## Öne Çıkan Görseller

### Veri Verimliliği (%10, %25, %100)
<p align="center">
  <img src="outputs/figures/fig3_data_efficiency.png" alt="Veri Verimliliği Eğrileri" width="90%">
</p>

### Stratejiye Göre Bozulma Doğruluğu (mCA) ve %10 Az Veride Kalibrasyon Hatası (ECE)
<p align="center">
  <img src="outputs/figures/fig9_strategy_mca_ece.png" alt="Stratejiye Göre mCA ve %10 ECE" width="85%">
</p>

### Dört Sentetik Bozulma Altında Dayanıklılık (LoRA)
<p align="center">
  <img src="outputs/figures/fig5_corruption_robustness.png" alt="Bozulma Dayanıklılığı" width="80%">
</p>

---

## Gizli Test Kümesi Sonuç Özeti

Tüm ana test sonuçları Oxford-IIIT Pet resmi test kümesi (**3.669 görüntü**) üzerinde ölçülmüştür.

| Model | Strateji | Eğitilebilir (%) | %10 Acc (%) | %10 ECE | %25 Acc (%) | %100 Acc (%) | %100 F1 (%) | %100 ECE | mCA (%) | Bozulma ECE | Tepe VRAM (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ViT-Sup** | Linear | 0,03 | 84,63 | **0,0959** | 88,53 | 91,99 | 91,94 | 0,0805 | 82,82 | 0,1141 | 697 |
| **ViT-Sup** | LoRA | 0,29 | 87,11 | 0,1834 | 91,93 | 93,49 | 93,43 | 0,0552 | 85,47 | 0,1054 | 2.272 |
| **ViT-Sup** | Full | 100 | 76,70 | 0,4514 | 87,71 | 92,37 | 92,24 | 0,0526 | 82,94 | 0,1328 | 3.291 |
| **DINOv2** | Linear | 0,03 | **91,63** | 0,0974 | **93,40** | 95,15 | 95,11 | 0,0760 | **88,12** | 0,1135 | 785 |
| **DINOv2** | LoRA | 0,55 | 90,35 | 0,1583 | 93,16 | **95,50** | **95,45** | 0,0810 | 87,29 | 0,1331 | 2.800 |
| **DINOv2** | Full | 100 | 80,78 | 0,2647 | 90,57 | 95,26 | 95,18 | 0,0932 | 83,25 | 0,1429 | 4.205 |
| **CLIP** | Linear | 0,03 | 80,54 | 0,1136 | 88,12 | 91,17 | 91,14 | 0,0898 | 65,96 | 0,1062 | 697 |
| **CLIP** | LoRA | 0,55 | 86,32 | 0,1667 | 89,48 | 93,89 | 93,83 | 0,0626 | 77,06 | **0,0844** | 2.276 |
| **CLIP** | Full | 100 | 75,42 | 0,4940 | 89,34 | 93,27 | 93,20 | **0,0516** | 76,07 | 0,1064 | 3.310 |
| **ConvNeXt** | Linear | 0,10 | 90,84 | 0,2001 | 92,89 | 93,27 | 93,20 | 0,0640 | 86,84 | 0,1972 | **696** |
| **ConvNeXt** | LoRA | 3,76 | 90,16 | 0,4391 | 92,40 | 93,21 | 93,16 | 0,0659 | 84,28 | 0,1515 | 2.246 |
| **ConvNeXt** | Full | 100 | 62,41 | 0,5675 | 86,67 | 93,32 | 93,24 | 0,0966 | 80,94 | 0,2613 | 2.316 |

### 5-Fold vs. 10-Fold Stratified Cross-Validation (LoRA)

| Model | 5-Fold Acc (%) | 5-Fold ECE | 10-Fold Acc (%) | Süre (5F / 10F dk) | DINOv2 Karşı $p_{\text{NB-Holm}}$ (5F) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DINOv2 (SSL)** | **96,90 ± 0,38** | 0,0829 | **97,20 ± 1,02** | 15,4 / 21,7 | — |
| **ConvNeXt-Tiny** | 96,17 ± 0,41 | 0,0782 | 96,33 ± 0,52 | 6,4 / 12,1 | `0,0408` |
| **ViT-B/16 (Sup.)** | 95,27 ± 0,63 | 0,0668 | 95,30 ± 1,09 | 7,5 / 16,2 | `0,0283` |
| **CLIP (Multim.)** | 94,62 ± 0,21 | **0,0650** | 95,03 ± 0,99 | 8,6 / 17,6 | `0,0047` |

---

## Depo Yapısı

```text
.
├── deneyler.ipynb                     # Tüm deneyleri, istatistiksel testleri ve grafikleri üreten modüler notebook
├── paper/
│   ├── main.tex                       # IEEEtran iki sütunlu LaTeX bildiri kaynağı
│   ├── references.bib                 # 21 doğrulanmış akademik kaynak (BibTeX)
│   ├── main.pdf                       # Derlenmiş 7 sayfalık bildiri PDF'i
│   └── figures/                       # 9 vektörel PDF şekil (fig1..fig9)
├── outputs/
│   ├── tables/                        # Tüm deney CSV ve JSON çıktıları (Grid Search, ana deneyler, bozulma, CV, t-testi)
│   └── figures/                       # Yüksek çözünürlüklü (300 DPI) PNG ve vektörel PDF grafikler
├── bildiri_overleaf.zip               # Overleaf'e doğrudan yüklenebilir kaynak paketi
├── PROJE_OZETI_VE_YOL_HARITASI.md     # Deney protokolü ve proje özeti
└── requirements.txt                   # Python bağımlılıkları
```

---

## Kurulum ve Yeniden Üretilebilirlik

### 1. Ortam Kurulumu
```bash
git clone https://github.com/bedirhanorseloglu/Pre-trained-ViT-Paradigma-Olcek-ve-Fine-tuning-Analizi.git
cd Pre-trained-ViT-Paradigma-Olcek-ve-Fine-tuning-Analizi

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Deneyleri ve Grafikleri Çalıştırma
`deneyler.ipynb` dosyasını Jupyter üzerinden açıp sırayla çalıştırabilirsiniz:
- **Hızlı doğrulama modu:** `outputs/tables/` içindeki önceden hesaplanmış CSV/JSON sonuçları mevcut olduğundan, defter ek GPU eğitimi yapmadan tüm istatistiksel testleri ve `outputs/figures/` grafiklerini saniyeler içinde yeniden üretir.
- **Sıfırdan GPU eğitimi:** Tüm deneyleri sıfırdan çalıştırmak için `outputs/tables/` içindeki ilgili CSV dosyalarını silmeniz yeterlidir; Oxford-IIIT Pet veri kümesi `torchvision` aracılığıyla otomatik olarak `data/` klasörüne indirilir. (Deneyler RTX 5060 8 GB VRAM üzerinde `bfloat16` ile yürütülmüştür.)

### 3. Bildiriyi Overleaf'te Derleme
`bildiri_overleaf.zip` dosyasını [Overleaf](https://www.overleaf.com/) üzerinde **New Project → Upload Project** seçeneğiyle doğrudan yükleyip `pdfLaTeX` ile hatasız derleyebilirsiniz.

---

## Atıf (BibTeX)

```bibtex
@misc{orseloglu2026vit,
  author       = {Bedirhan {\"O}rselo{\u{g}}lu},
  title        = {Pre-trained Vision Transformer Modellerinde Paradigma/{\"O}l{\c{c}}ek ve Fine-tuning Stratejisinin Do{\u{g}}ruluk, Kalibrasyon ve Bozulma Dayan{\i}kl{\i}l{\i}{\u{g}}{\i}na Etkisi},
  year         = {2026},
  howpublished = {Karadeniz Teknik {\"U}niversitesi, Fen Bilimleri Enstit{\"u}s{\"u}},
  url          = {https://github.com/bedirhanorseloglu/Pre-trained-ViT-Paradigma-Olcek-ve-Fine-tuning-Analizi}
}
```

---

## Lisans ve Telif Hakkı

**Copyright © 2026 Bedirhan Örseloğlu — Tüm Hakları Saklıdır (*All Rights Reserved*).**

Bu depoda yer alan kodlar, deney çıktıları, grafikler ve bildiri metni yazarın açık yazılı izni olmaksızın kopyalanamaz, değiştirilemez, dağıtılamaz veya kullanılamaz. Ayrıntılar için [LICENSE](LICENSE) dosyasına bakınız.
