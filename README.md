# takip — UAV Tracker

Webcam (veya video dosyası) üzerinde **YOLOv8 + ByteTrack** ile nesne tespiti ve takibi yapan, askeri HUD tarzında gerçek zamanlı bir takip arayüzü.

## Özellikler

- YOLOv8 ile tespit, ByteTrack ile kalıcı takip (ID'ler kareler arası korunur)
- Hedef seçimi: TAB ile sıradaki hedefe geçiş, fare ile tıklayarak seçim
- Kilit modu: kilitli hedef kısa süre kaybolursa 30 kare bekler, geri gelirse takibe devam eder (`STATUS: LOST`)
- Seçili hedef paneli: ID, sınıf, güven, boyut, merkez, merkezden sapma (dx/dy), açı (az/el), hız, yön
- Hedef izi (son noktaların çizgisi) ve ekran merkezinden hedefe çizgi
- "Seeker view": hedefin oranı bozulmadan yakınlaştırılmış görüntüsü
- Dijital zoom (Z), sınıf filtresi (C): ALL / PERSON / VEHICLE / AIR
- Kayıt (R): işlenmiş görüntü MP4 olarak + her kare için hedef verisi CSV olarak
- Ekran yüksekliğine göre yazı ve panel ölçeği (1080p'de otomatik büyür)
- İstanbul ve New York saatleri, FPS ve çıkarım süresi (ms)

## Gereksinimler

- Python 3.10+
- Bir webcam veya test için bir video dosyası
- Python paketleri:

```powershell
pip install ultralytics opencv-python torch numpy
```

GPU varsa (CUDA) `torch` otomatik olarak GPU kullanır; yoksa CPU'da çalışır.

## Çalıştırma

Model dosyaları (`yolov8n.pt`, `yolov8s.pt`) repoda bulunur. Eksik bir model olursa Ultralytics otomatik indirir.

```powershell
cd takip
python uav_tracker.py
```

Komut satırı seçenekleri:

| Seçenek | Varsayılan | Açıklama |
|---|---|---|
| `--model` | `yolov8s.pt` | Model. Hız için `yolov8n.pt` |
| `--imgsz` | `640` | Çıkarım boyutu. Hız için `480` |
| `--conf` | `0.35` | Minimum güven eşiği |
| `--cam` | `0` | Kamera indeksi (0, 1, 2 ...) |
| `--source` | — | Kamera yerine video dosyası yolu |
| `--windowed` | — | Tam ekran yerine pencere |

Örnek (hızlı mod):

```powershell
python uav_tracker.py --model yolov8n.pt --imgsz 480
```

Kamera açılmazsa `--cam 1` gibi başka bir indeks deneyin.

## Kontroller

| Tuş / Eylem | İşlev |
|---|---|
| Fare sol tık | Tıklanan hedefi seç |
| `TAB` | Sıradaki hedefe geç (ekran numarasına göre sıralı) |
| `L` | Seçili hedefi kilitle / kilidi aç (Caps Lock fark etmez) |
| `Z` | Dijital zoom aç / kapa (seçili hedefin etrafında 2x) |
| `C` | Sınıf filtresi: ALL → PERSON → VEHICLE → AIR |
| `R` | Kayıt başlat / durdur |
| `F` | Tam ekran / pencere |
| `Q` veya `Esc` | Çıkış |

Durum çubuğu: `STATUS: SEARCHING` (arama), `STATUS: LOCKED` (kilitli ve görünür), `STATUS: LOST` (kilitli hedef kayıp, bekleniyor).

## Kayıt çıktısı

`R` ile kayıt başlatıldığında `kayitlar/` klasörüne iki dosya yazılır:

- `takip_<tarih_saat>.mp4`: ekranda gösterilen görüntü
- `takip_<tarih_saat>.csv`: her kare ve her hedef için şu sütunlar:
  `timestamp_utc, frame, raw_id, display_id, class, conf, x1, y1, x2, y2, cx, cy, dx_px, dy_px, speed_px_s, heading_deg`

Hız ve yön, son yarım saniyedeki hareketten hesaplanır; yeterli veri yoksa boş bırakılır. Video kaydı 30 FPS varsayımıyla yazılır (kaynağın FPS'i bilinmiyorsa).

## Ayarlar

Ayarlar `uav_tracker.py` içindeki "Ayarlar" bölümündedir:

| Değişken | Varsayılan | Açıklama |
|---|---|---|
| `CAM_W`, `CAM_H` | `1280`, `720` | Kamera çözünürlüğü (MJPG ile istenir) |
| `CAM_HFOV_DEG` | `60.0` | Kameranın yatay görüş açısı. Açı ölçümü için doğru değeri girin |
| `MIN_BOX_AREA` | `1200` | Bu piksel alanından küçük kutular yok sayılır |
| `MAX_DET` | `20` | Karede en fazla tespit |
| `LOST_GRACE_FRAMES` | `30` | Kilitli hedefin kayıptan sonra beklenen kare sayısı |
| `TRAIL_LEN` | `40` | İzde tutulan nokta sayısı |
| `SPEED_WINDOW_S` | `0.5` | Hız hesabında geriye bakılan süre (sn) |
| `ZOOM_FACTOR` | `2.0` | Z ile zoom katsayısı |
| `RECORD_DIR` | `kayitlar` | Kayıt klasörü |
| `CLASS_PRESETS` | ALL/PERSON/VEHICLE/AIR | C tuşunun döndüğü sınıf grupları |
| `START_FULLSCREEN` | `True` | Açılışta tam ekran |

## Platform notları

Kamera backend'i işletim sistemine göre seçilir: Windows `CAP_DSHOW`, Linux `CAP_V4L2`, macOS `CAP_AVFOUNDATION`.

Fare koordinatları OpenCV tarafından görüntü uzayına çevrilir. Zoom açıkken tıklama, ekrandaki karenin koordinatından kamera koordinatına geri çevrilir. Windows'ta OpenCV kaynak kodu incelenerek doğrulanmıştır; diğer platformlar test edilmemiştir.

## Testler

Birim testleri kamera ve model gerektirmez:

```powershell
python -m unittest discover -s tests -v
```

Kamerayla elle test için: `python uav_tracker.py` ile çalıştırıp TAB, L, Z, C, R tuşlarını sırayla deneyin; `kayitlar/` klasöründe oluşan CSV ve MP4'ü kontrol edin.

## Bilinen sınırlamalar

- ByteTrack, hedef uzun süre kaybolup geri geldiğinde genellikle yeni bir ham ID verir; bu durumda kilit düşer ve sistem ilk hedefi seçer.
- Mesafe (metre) tahmini yok; açı ölçümü `CAM_HFOV_DEG` değerine bağlıdır.
- Video dosyası kaynağında kareler gerçek zamanlıdan hızlı okunabilir ve bazı kareler atlanabilir.

## Lisans

Belirtilmemiştir.
