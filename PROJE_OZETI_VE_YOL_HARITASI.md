# Bildiri Çalışma Notları ve Deney Planı

**Hedef Yayın Biçimi:** Türkçe, IEEE / SİU iki sütunlu LaTeX bildirisi (`main.tex` ve `references.bib`)  
**Veri Kümesi:** Oxford-IIIT Pet (37 kedi ve köpek ırkı, ~7.349 fotoğraf)  
**Donanım:** NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM)

---

## Ne Araştırıyoruz?

37 farklı kedi ve köpek ırkını ayırt etmeye çalışıyoruz. Asıl merak ettiğimiz şey şu: Bir Vision Transformer modelinin daha önce **hangi yöntemle eğitildiği** (etiketli mi, etiketsiz mi, yoksa metin-görüntü çiftleriyle mi) ve yeni göreve **nasıl uyarlandığı** (sadece son karar katmanı mı, küçük LoRA ekleri mi, yoksa tüm ağırlıklar mı) üç önemli sonucu nasıl değiştiriyor?

1. Elimizde az fotoğraf varken ne kadar doğru tahmin yapıyor?
2. Yanlış tahmin yaptığında "%99 eminim" diye aşırı özgüvenli mi davranıyor, yoksa bilmediği yerde düşük olasılık vererek dürüst mü kalıyor?
3. Fotoğraflara gürültü, bulanıklık, düşük kontrast veya kapatma eklendiğinde başarımı ne kadar düşüyor?

---

## Karşılaştırdığımız 4 Model

Aynı temel yapıya (**ViT-Base**) sahip ama üç farklı yöntemle önceden eğitilmiş üç Vision Transformer modeli ile bir modern CNN modelini aynı koşullarda test ediyoruz:

- **Supervised ViT-B/16:** Klasik yöntemle milyonlarca etiketli ImageNet fotoğrafına ("bu araba, bu köpek") bakarak eğitilmiş.
- **DINOv2 (ViT-B/14):** Kimse etiket söylemeden milyonlarca fotoğrafı inceleyip nesne şekillerini ve dokularını kendi kendine öğrenmiş (Self-Supervised).
- **CLIP (ViT-B/16):** Fotoğrafları altındaki metin açıklamalarıyla eşleştirerek öğrenmiş; yani görüntüyü dil bilgisiyle birlikte anlamış (Multimodal).
- **ConvNeXt-Tiny:** Transformer değil, evrişimli (CNN) bir mimari. Bir fotoğraftaki yakın piksellere ve yerel dokulara bakmaya tasarım gereği yatkın (*Inductive Bias*).

---

## 3 Uyarlama Yöntemi (Hazır Modelleri Yeni Göreve Nasıl Öğretiyoruz?)

- **Linear Probing (Yalnızca Son Katmanı Eğitme):** Hazır modelin önceden öğrendiği hiçbir ağırlığa (sayısal katsayıya) dokunmuyoruz; eğitim sırasında bu ağırlıklar sabit kalıyor ve güncellenmiyor. Model fotoğrafı kendi eski bilgisiyle özet bir sayı dizisine (özellik vektörüne) çeviriyor, biz yalnızca en sona eklediğimiz 37 sınıflı küçük bir doğrusal karar katmanını eğitiyoruz. Çok hızlı çalışır ama model yeni göreve göre kendi iç filtrelerini güncelleyemez.
- **LoRA / PEFT (Küçük Ek Parçalarla Uyarlama):** Hazır modelin ana ağırlıkları yine sabit bırakılıyor ama modelin içindeki önemli katmanların yanına çok küçük boyutlu iki yardımcı matris ekleniyor. Eğitim boyunca yalnızca bu küçük ek parçalar ile en sondaki sınıflandırma katmanı güncelleniyor (toplam ağırlıkların ~%0,5–%2'si). Böylece hem GPU belleği az harcanıyor hem de az veriyle çalışırken modelin eski bilgilerini unutup veriyi ezberlemesi önleniyor.
- **Full Fine-Tuning (Tüm Ağırlıkları Yeniden Eğitme):** Hiçbir katmanı sabitlemeden modelin bütün ağırlıklarını 37 kedi/köpek ırkı problemine göre baştan sona güncelliyoruz. Modele en yüksek uyarlama esnekliğini verir ama az sayıda fotoğrafla eğitildiğinde ezber yapma (*overfitting*) ve daha fazla GPU belleği tüketme riski taşır.

---

## Aşırı Öğrenmeyi (Overfitting) Nasıl Önledik?

- **Early Stopping (Erken Durdurma, `patience=3`):** Eğitim sırasında her tur sonunda doğrulama doğruluğunu kontrol ediyoruz. Başarım art arda 3 tur boyunca en az %0,1 artmazsa eğitimi boşuna devam ettirmeyip durduruyoruz ve o ana kadarki en iyi doğrulama ağırlıklarını geri yüklüyoruz.
- **Label Smoothing (`0.05`):** Modele "doğru sınıf kesin %100, diğerleri kesin %0" diye sert hedef vermek yerine hedefi hafifçe yumuşatıyoruz (doğru sınıf ~%95, diğerlerine çok küçük pay). Bu işlem modelin aşırı kesin konuşup ezber yapmasını ve kalibrasyon hatasını azaltır.
- **Veri Artırma ve Düzenlileştirme:** Eğitim fotoğraflarını her turda hafifçe rastgele kırpıp (`RandomResizedCrop`), yatay çevirip (`RandomHorizontalFlip`) parlaklık/kontrastını hafifçe değiştirerek (`ColorJitter`) modelin aynı fotoğrafı birebir ezberlemesini engelliyoruz. Ayrıca ağırlıkların aşırı büyümesini frenlemek için `AdamW` (weight decay) ve ani büyük güncelleme sıçramalarını kesmek için gradyan kırpma (`max_norm=1.0`) uyguluyoruz.

---

## Neden Ek Karşılaştırmalar Yaptık?

1. **Grid Search (Yalnızca Doğrulama Kümesinde):**
   - Farklı öğrenme oranları (`1e-5, 1e-4, 5e-4, 1e-3`) ve ağırlık azaltma değerleri (`0.0, 1e-3, 1e-2`) tek tek denenip ısı haritasıyla raporlanır.
   - LoRA için farklı kapasite boyutları (`rank = 4, 8, 16`) denenerek en dengeli değer seçilir.
   - `Linear` ve `Full` yöntemleri için kendi uygun öğrenme oranları ayrı ayrı taranır.
2. **Veri Miktarı Testi (%10, %25, %100):** Eğitim fotoğraflarının yalnızca %10'unu, %25'ini ve tamamını kullanarak her 37 sınıftan eşit oranda örnek alınır (*tabakalı örnekleme*) ve az veride hangi modelin ayakta kaldığı ölçülür.
3. **Bölme Oranı Duyarlılığı (80/20, 75/25, 70/30):** Eğitim/Doğrulama ayrımını yalnızca 80/20 yapıp bırakmıyoruz; 75/25 ve 70/30 olarak böldüğümüzde modellerin test başarımı ve sıralamasının değişip değişmediğini kontrol ediyoruz.
4. **5-Katlı ve 10-Katlı Çapraz Doğrulama (Cross-Validation):** Veriyi 5 ve 10 eşit parçaya bölüp her seferinde farklı bir parçayı doğrulama seti olarak ayırıyoruz. Böylece sonuçların tek bir şanslı bölmeye bağlı olmadığını Ortalama ± Standart Sapma ($\mu \pm \sigma$) ile gösteriyoruz.

---

## Test Kümesinde Ölçtüğümüz Metrikler

Test kümesi (~3.669 fotoğraf) eğitim ve hiperparametre arama boyunca hiç gösterilmez. Yalnızca en son değerlendirmede kullanılır:

- **Top-1 Accuracy ve Macro-F1:** Genel doğru tahmin yüzdesi ile 37 ırkın tamamına eşit ağırlık veren sınıf bazlı başarım skoru.
- **ECE (Expected Calibration Error — Beklenen Kalibrasyon Hatası):** Modelin tahminlerine verdiği güven yüzdesi ile gerçekte ne kadar doğru bildiği arasındaki ortalama farktır. 0'a yaklaştıkça model daha dürüst, büyüdükçe daha aşırı özgüvenli demektir.
- **Bozulma Dayanıklılığı:** Test fotoğraflarına 3 farklı şiddet seviyesinde Gaussian gürültü (karıncalanma), bulanıklık, düşük kontrast ve merkezi kapatma uygulanarak doğruluk kaybı ve ECE artışı ölçülür.
- **Donanım Maliyeti:** Güncellenen parametre yüzdesi, RTX 5060 üzerinde tek bir fotoğrafın işlenme süresi (ms) ve kullanılan en yüksek GPU belleği (VRAM).

---