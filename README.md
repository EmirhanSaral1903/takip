# takip — UAV Tracker

Webcam görüntüsü üzerinde **YOLOv8 + ByteTrack** ile nesne tespiti ve takibi yapan, askeri HUD tarzında bir gerçek zamanlı takip arayüzü.

## Özellikler

- YOLOv8 ile nesne tespiti, ByteTrack ile kalıcı nesne takibi (ID'ler kareler arası korunur)
- Hedef seçimi: TAB ile sıradaki hedefe geçiş, fare ile tıklayarak seçim
- Kilit modu: seçili hedefi kilitleme; kilitli hedef kısa süre kaybolursa 30 kare bekler ve geri gelirse takibe devam eder
- Seçili hedef paneli: ID, sınıf, güven oranı, boyut ve merkez koordinatı
- "Seeker view": seçili hedefin yakınlaştırılmış görüntüsü
- New York ve İstanbul saatleri, FPS göstergesi
- Tam ekran desteği

## Gereksinimler

- Python 3.10+
- Bir webcam
- Python paketleri:

```powershell
pip install ultralytics opencv-python torch numpy
```

GPU varsa (CUDA) `torch` otomatik olarak GPU kullanır; yoksa CPU'da çalışır.

## Kurulum ve çalıştırma

Model dosyaları (`yolov8n.pt`, `yolov8s.pt`) repoda bulunur. Başka bir model kullanmak için `MODEL_PATH` değerini değiştirmeniz yeterlidir; Ultralytics eksik modelleri otomatik indirir.

```powershell
cd takip
python uav_tracker.py
```

Kamera açılmazsa `CAM_INDEX` değerini (0, 1, 2 ...) değiştirmeyi deneyin.

## Kontroller

| Tuş / Eylem | İşlev |
|---|---|
| Fare sol tık | Tıklanan hedefi seç |
| `TAB` | Sıradaki hedefe geç (ekran numarasına göre sıralı) |
| `L` | Seçili hedefi kilitle / kilidi aç (Caps Lock fark etmez) |
| `F` | Tam ekran / pencere modu |
| `Q` veya `Esc` | Çıkış |

Durum çubuğu:
- `STATUS: SEARCHING` — hedef aranıyor / seçim serbest
- `STATUS: LOCKED` — seçili hedef kilitli ve görünür
- `STATUS: LOST` — kilitli hedef kayboldu, geri dönmesi bekleniyor

## Ayarlar

Tüm ayarlar `uav_tracker.py` içinde, dosyanın başındaki "Ayarlar" bölümündedir:

| Değişken | Varsayılan | Açıklama |
|---|---|---|
| `CAM_INDEX` | `0` | Kamera indeksi |
| `CAM_W`, `CAM_H` | `1280`, `720` | Kamera çözünürlüğü |
| `MODEL_PATH` | `yolov8s.pt` | Hız gerekirse `yolov8n.pt` |
| `IMG_SIZE` | `640` | Çıkarım görüntü boyutu |
| `CONF_THRES` | `0.35` | Minimum güven eşiği |
| `IOU_THRES` | `0.5` | NMS IoU eşiği |
| `MAX_DET` | `20` | Karede en fazla tespit |
| `MIN_BOX_AREA` | `1200` | Bu piksel alanından küçük kutular yok sayılır |
| `LOST_GRACE_FRAMES` | `30` | Kilitli hedefin kayıptan sonra beklenen kare sayısı |
| `ALLOWED_CLASSES` | `None` | Örn. `{"person", "cup"}` ile yalnızca bu sınıflar gösterilir |
| `START_FULLSCREEN` | `True` | Açılışta tam ekran |

## Platform notları

Kamera backend'i işletim sistemine göre seçilir:
- Windows: `CAP_DSHOW`
- Linux: `CAP_V4L2`
- macOS: `CAP_AVFOUNDATION`

Fare koordinatları OpenCV tarafından görüntü uzayına çevrilir; tam ekranda tıklama ek ölçekleme gerektirmez (OpenCV Windows kaynak kodu incelenerek doğrulanmıştır; diğer platformlar test edilmemiştir).

## Bilinen sınırlamalar

- ByteTrack, hedef uzun süre kaybolup geri geldiğinde genellikle yeni bir ham ID verir; bu durumda kilit düşer ve sistem ilk hedefi seçer.
- Mesafe ve hız gibi ölçümler henüz yok; panel yalnızca piksel tabanlı bilgi verir.
- Kayıt (video/CSV) özelliği henüz yok.

## Lisans

Belirtilmemiştir.
