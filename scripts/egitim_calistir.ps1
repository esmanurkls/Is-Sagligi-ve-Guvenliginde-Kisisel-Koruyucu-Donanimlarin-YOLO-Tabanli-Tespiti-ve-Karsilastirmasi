# =============================================================================
# egitim_calistir.ps1
# AMAC: YOLOv5s ve YOLOv5m modellerini AYNI kosullarda, arka arkaya egitmek.
#
# ADIL KARSILASTIRMA: Iki model de ayni --img, --batch, --epochs, --patience,
# --seed ve ayni veri bolunmesi ile egitilir. Tek fark model mimarisidir.
#
# Bu betik Start-Process ile BAGIMSIZ sureç olarak baslatilir; VS Code veya
# Terminal oturumu kapansa bile calismaya devam eder.
# =============================================================================

$ErrorActionPreference = "Continue"

# Windows + yeni PyTorch + coklu worker kombinasyonunda "CUDA error: resource
# already mapped" hatasini onler. Sadece performans ayari, sonuclari etkilemez.
$env:PIN_MEMORY = "false"

$KOK    = "C:\Users\User\Desktop\ppe-yolo"
$PY     = "$KOK\.venv\Scripts\python.exe"
$LOGLAR = "$KOK\ciktilar\loglar"

Set-Location "$KOK\yolov5"

# Her iki model icin ORTAK parametreler.
#   --batch 8    : 4 GB VRAM'e sigan en buyuk deger (16'da sistem RAM'ine
#                  tasip 7.4 kat yavasliyordu)
#   --workers 2  : veri setinde 30 MP'ye varan goruntuler var; 8 worker ile
#                  RAM tasmasi yasandi
#   --patience 30: 30 epoch boyunca iyilesme yoksa erken durdur
#   --seed 0     : tekrar uretilebilirlik
$ORTAK = @(
    "--img", "640",
    "--batch", "8",
    "--epochs", "100",
    "--patience", "30",
    "--workers", "2",
    "--seed", "0",
    "--data", "$KOK\chv_local.yaml",
    "--device", "0",
    "--project", "$KOK\ciktilar\egitim",
    "--exist-ok"
)

Write-Output "=== YOLOv5s BASLADI : $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
& $PY train.py @ORTAK --weights yolov5s.pt --name yolov5s_chv 2>&1 |
    Tee-Object -FilePath "$LOGLAR\egitim_yolov5s.txt"
Write-Output "=== YOLOv5s BITTI   : $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="

Write-Output "=== YOLOv5m BASLADI : $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
& $PY train.py @ORTAK --weights yolov5m.pt --name yolov5m_chv 2>&1 |
    Tee-Object -FilePath "$LOGLAR\egitim_yolov5m.txt"
Write-Output "=== YOLOv5m BITTI   : $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="

Write-Output "TUM EGITIMLER TAMAMLANDI"
