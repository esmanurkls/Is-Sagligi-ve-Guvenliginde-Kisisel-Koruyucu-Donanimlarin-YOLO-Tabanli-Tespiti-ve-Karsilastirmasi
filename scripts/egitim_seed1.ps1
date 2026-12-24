# =============================================================================
# egitim_seed1.ps1
# AMAC: Ayni iki modeli FARKLI bir rastgelelik tohumu (seed = 1) ile yeniden
#       egitmek.
#
# NEDEN: Ilk kosuda (seed = 0) YOLOv5m, YOLOv5s'ten mAP@0.5'te 0.4 puan onde
#        cikti. Bu farkin gercek bir model farki mi yoksa egitim varyansi mi
#        oldugu tek kosuyla ayirt edilemez. Ikinci bir tohumla egitim, bu
#        ayrimi yapabilmemizi saglar.
#
# ONEMLI: Seed DISINDA hicbir ayar degismiyor. Ayni --img, --batch, --epochs,
#         --patience, --workers ve ayni veri bolunmesi kullaniliyor. Boylece
#         gozlenen fark yalnizca rastgelelikten kaynaklanir.
#
# Bu betik Start-Process ile BAGIMSIZ surec olarak baslatilir; VS Code veya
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

# Ilk kosuyla BIREBIR AYNI parametreler -- tek fark: --seed 1
$ORTAK = @(
    "--img", "640",
    "--batch", "8",
    "--epochs", "100",
    "--patience", "30",
    "--workers", "2",
    "--seed", "1",                      # <-- TEK DEGISEN AYAR (ilk kosuda 0 idi)
    "--data", "$KOK\chv_local.yaml",
    "--device", "0",
    "--project", "$KOK\ciktilar\egitim",
    "--exist-ok"
)

Write-Output "=== SEED 1 KOSUSU BASLADI : $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="

Write-Output "=== YOLOv5s (seed 1) BASLADI : $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
& $PY train.py @ORTAK --weights yolov5s.pt --name yolov5s_chv_seed1 2>&1 |
    Tee-Object -FilePath "$LOGLAR\egitim_yolov5s_seed1.txt"
Write-Output "=== YOLOv5s (seed 1) BITTI   : $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="

Write-Output "=== YOLOv5m (seed 1) BASLADI : $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
& $PY train.py @ORTAK --weights yolov5m.pt --name yolov5m_chv_seed1 2>&1 |
    Tee-Object -FilePath "$LOGLAR\egitim_yolov5m_seed1.txt"
Write-Output "=== YOLOv5m (seed 1) BITTI   : $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="

Write-Output "SEED 1 KOSUSU TAMAMLANDI"
