<div align="center">

# Ön Eğitimli Görüntü Modellerini Hedef Göreve Uyarlamak

### Doğruluk, kalibrasyon, bozulma dayanıklılığı ve hesaplama maliyeti karşılaştırması

**Dört model. Üç Fine-tuning stratejisi. Üç veri rejimi.**  
Vision Transformer (ViT) modellerinin farklı pre-training paradigmaları ve veri ölçekleri altında nasıl davrandığını Oxford-IIIT Pet üzerinde inceliyoruz.

[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20%7C%20bfloat16-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![timm](https://img.shields.io/badge/timm-1.0.31-blue)](https://huggingface.co/docs/timm)
[![Dataset](https://img.shields.io/badge/Oxford--IIIT%20Pet-37%20classes-2ea44f)](https://www.robots.ox.ac.uk/~vgg/data/pets/)
[![Paper](https://img.shields.io/badge/Research%20paper-PDF-b31b1b?logo=adobeacrobatreader&logoColor=white)](paper/main.pdf)
[![Notebook](https://img.shields.io/badge/Experiments-Jupyter-F37626?logo=jupyter&logoColor=white)](deneyler.ipynb)

[📄 Bildiriyi oku](paper/main.pdf) · [📓 Deney defterini incele](deneyler.ipynb) · [📊 Sonuç tablolarına git](outputs/tables/) · [📦 Overleaf paketini indir](bildiri_overleaf.zip)

**Bedirhan Örseloğlu**  
Karadeniz Teknik Üniversitesi · Fen Bilimleri Enstitüsü · Yapay Zeka ve Veri Mühendisliği Anabilim Dalı

</div>

---

## Araştırma sorusu

Bir görüntü modelinin hedef görevdeki başarısını neler belirliyor? Bu çalışmada aynı ViT-Base ölçeğindeki **Supervised ViT-B/16**, **Self-Supervised DINOv2 ViT-B/14** ve **Multimodal CLIP ViT-B/16** modellerini modern CNN referansı **ConvNeXt-Tiny** ile karşılaştırıyoruz.

Modelleri **Linear Probing**, **LoRA** ve **Full Fine-Tuning** ile uyarlıyor; eğitimin yalnızca **%10, %25 veya %100**'ünde kullanılabildiği senaryoları değerlendiriyoruz. Ölçüm seti Top-1 Accuracy ve Macro-F1'in yanında calibration, corruption robustness, inference latency, VRAM kullanımı ve stratified cross-validation sonuçlarını kapsıyor.

## Deney tasarımı

| Model | Pre-training paradigması | Pre-training verisi | Parametre | Medyan gecikme* |
| :--- | :--- | :--- | ---: | ---: |
| **ViT-B/16** | Supervised | ImageNet-1k · 1,3M | ~86M | 7,39 ms |
| **DINOv2 ViT-B/14** | Self-Supervised | LVD-142M · 142M | ~86M | 6,63 ms |
| **CLIP ViT-B/16** | Multimodal contrastive | WIT-400M · 400M | ~86M | **6,55 ms** |
| **ConvNeXt-Tiny** | Supervised CNN | ImageNet-1k · 1,3M | ~28,9M | 8,29 ms |

<sub>* RTX 5060 üzerinde `bfloat16` ile ölçülen temiz görüntü çıkarım gecikmesi.</sub>

Oxford-IIIT Pet'in **3.680 görüntülük eğitim havuzu**, sınıf dengesi korunarak Train ve Validation kümelerine ayrıldı. Resmî **3.669 görüntülük test kümesi** model seçimi sırasında kullanılmadı. Hiperparametre seçimi iki aşamalı doğrulama aramasıyla yapıldı; ana deneyler sabit `seed=42` ile yürütüldü.

## Öne çıkan sonuçlar

| Koşul | Sonuç |
| :--- | :--- |
| **Az veri · %10** | DINOv2 + Linear Probing: **%91,63 Accuracy**, **0,0974 ECE** |
| **Tam veri · %100** | DINOv2 + LoRA: **%95,50 Accuracy**, **%95,45 Macro-F1** |
| **LoRA ile güncellenen ViT ağırlıkları** | Modele göre parametrelerin yalnızca **%0,29–%0,55'i** |
| **Bozulmuş görüntülerde calibration** | En düşük corruption ECE: **CLIP + LoRA · 0,0844** |
| **5-fold cross-validation** | DINOv2 + LoRA: **%96,90 ± 0,38 Accuracy** |

Az veride Full Fine-Tuning her modelde daha düşük doğruluk ve daha yüksek calibration error üretti. Tam veri rejiminde LoRA, ViT-Sup ve CLIP'te Full Fine-Tuning'i sırasıyla **1,12** ve **0,62 yüzde puan** geçti; DINOv2'de **0,24 puan** daha yüksek sonuç verdi. Full Fine-Tuning'e kıyasla LoRA deneylerinde tepe VRAM kullanımı **%30–%35 daha düşüktü**.

Sentetik Gaussian Noise, Gaussian Blur, Low Contrast ve Patch Occlusion testlerinde DINOv2 genel olarak dayanıklılığını korudu. Dört modelin tamamında Full Fine-Tuning'in mean Corruption Accuracy (mCA) değeri LoRA'dan **1,0–4,0 puan** düşük ölçüldü. 5-fold analizinde DINOv2'nin üstünlüğü üç referans modele karşı Nadeau–Bengio ve Holm–Bonferroni düzeltmelerinden sonra da anlamlı kaldı (`p ≤ 0,0408`).

## Sonuçları gör

### Veri miktarı ve Fine-tuning stratejisi

Eğitim verisi azaldıkça stratejilerin performansı nasıl değişiyor? Grafik, Linear Probing, LoRA ve Full Fine-Tuning sonuçlarını üç veri oranında yan yana gösteriyor.

<p align="center">
  <img src="outputs/figures/fig3_data_efficiency.png" alt="Dört model için veri miktarı ve Fine-tuning stratejisine göre test doğruluğu" width="100%">
</p>

### Bozulma dayanıklılığı ve az veride calibration

Sol: dört sentetik bozulma şiddetinde mCA. Sağ: %10 veri rejiminde Expected Calibration Error (ECE). Düşük ECE, modelin güven skorlarının doğrulukla daha iyi örtüştüğünü gösterir.

<p align="center">
  <img src="outputs/figures/fig9_strategy_mca_ece.png" alt="Fine-tuning stratejilerine göre corruption accuracy ve yüzde 10 veri rejiminde calibration error" width="100%">
</p>

### Corruption altında model davranışı

Her panel farklı bir bozulma türünü gösteriyor. Yatay eksende bozulma şiddeti arttıkça test doğruluğunun nasıl değiştiğini izleyebilirsiniz.

<p align="center">
  <img src="outputs/figures/fig5_corruption_robustness.png" alt="Gaussian Noise, Gaussian Blur, Low Contrast ve Patch Occlusion altında model doğruluğu" width="100%">
</p>

### Başarım ve kaynak kullanımı

Nokta şekli Fine-tuning stratejisini, renk model ailesini ve nokta boyutu tepe VRAM kullanımını gösteriyor. X ekseni eğitilebilir parametre oranını log ölçekte veriyor.

<p align="center">
  <img src="outputs/figures/fig6_efficiency_pareto.png" alt="Test doğruluğu, eğitilebilir parametre oranı ve tepe VRAM arasındaki ilişki" width="100%">
</p>

<details>
<summary>Diğer grafikler: calibration, hyperparameter araması ve cross-validation</summary>

#### Reliability diagrams

<p align="center">
  <img src="outputs/figures/fig4_reliability_diagrams.png" alt="Modellerin güven skorları ve gözlenen doğruluk arasındaki ilişki" width="100%">
</p>

#### 5-fold ve 10-fold sonuçları

<p align="center">
  <img src="outputs/figures/fig8_cv_5_vs_10_fold.png" alt="Modellerin 5-fold ve 10-fold cross-validation doğrulukları" width="100%">
</p>

#### Hyperparameter araması

<p align="center">
  <img src="outputs/figures/fig1_grid_search_heatmaps.png" alt="İki aşamalı hyperparameter arama sonuçları" width="100%">
</p>

</details>

## Deneyleri yeniden üret

### Kurulum

```bash
git clone https://github.com/bedirhanorseloglu/Pre-trained-ViT-Paradigma-Olcek-ve-Fine-tuning-Analizi.git
cd Pre-trained-ViT-Paradigma-Olcek-ve-Fine-tuning-Analizi

python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Notebook'u çalıştır

`deneyler.ipynb` dosyasını Jupyter'de açıp hücreleri sırayla çalıştırın. Depodaki önceden hesaplanmış `outputs/tables/` dosyalarıyla tablolar ve grafikler GPU eğitimi olmadan yeniden üretilebilir. Eğitimi sıfırdan başlatmak için ilgili sonuç tablolarını kaldırıp notebook'u çalıştırın; veri kümesi `torchvision` üzerinden indirilir.

Deneyler RTX 5060 8 GB VRAM üzerinde PyTorch `2.11`, `bfloat16` ve batch size `32` ile yürütüldü. GPU eğitimi için uygun bir NVIDIA ortamı gerekir.

## Depo içeriği

```text
.
├── deneyler.ipynb                  # Deney akışı, analizler ve grafik üretimi
├── outputs/
│   ├── figures/                    # PNG ve vektörel PDF grafikler
│   └── tables/                     # CSV ve JSON sonuçlar
├── paper/
│   ├── main.tex                    # IEEEtran LaTeX kaynağı
│   ├── main.pdf                    # Derlenmiş bildiri
│   └── figures/                    # Bildiride kullanılan PDF şekiller
├── bildiri_overleaf.zip            # Overleaf kaynak paketi
├── PROJE_OZETI_VE_YOL_HARITASI.md  # Deney protokolü ve proje özeti
└── requirements.txt                # Python bağımlılıkları
```

## Atıf

```bibtex
@misc{orseloglu2026vit,
  author       = {Bedirhan {\"O}rselo{\u{g}}lu},
  title        = {Adapting Pre-trained Vision Models Across Data Regimes: A Comparison of Accuracy, Calibration, Corruption Robustness, and Computational Cost},
  year         = {2026},
  howpublished = {Karadeniz Teknik {\"U}niversitesi, Fen Bilimleri Enstit{\"u}s{\"u}},
  url          = {https://github.com/bedirhanorseloglu/Pre-trained-ViT-Paradigma-Olcek-ve-Fine-tuning-Analizi}
}
```

## Lisans

**Copyright © 2026 Bedirhan Örseloğlu — Tüm Hakları Saklıdır (*All Rights Reserved*).** Kullanım koşulları için [LICENSE](LICENSE) dosyasına bakın.
