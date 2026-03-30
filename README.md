first run this:
{
# 1. Create folders
New-Item -ItemType Directory -Force -Path "weights", "outputs"

# 2. Download GroundingDINO Config
Write-Host "Downloading GroundingDINO config..." -ForegroundColor Cyan
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/IDEA-Research/GroundingDINO/main/groundingdino/config/GroundingDINO_SwinT_OGC.py" -OutFile "weights/GroundingDINO_SwinT_OGC.py"

# 3. Download GroundingDINO Weights (~662MB)
Write-Host "Downloading GroundingDINO weights..." -ForegroundColor Cyan
$urlDino = "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"
(New-Object System.Net.WebClient).DownloadFile($urlDino, "weights/groundingdino_swint_ogc.pth")

# 4. Download SAM Weights (~2.5GB) - This will take a while!
Write-Host "Downloading SAM weights (2.5GB)... Please wait." -ForegroundColor Cyan
$urlSam = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
(New-Object System.Net.WebClient).DownloadFile($urlSam, "weights/sam_vit_h_4b8939.pth")

Write-Host "✅ All weights ready!" -ForegroundColor Green
}

then this:


pip install -r requirements.txt

# 3. Run the app
python app.py
