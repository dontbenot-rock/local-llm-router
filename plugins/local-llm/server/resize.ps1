# Shrink images for the local vision models. Reads one path per line on stdin; for each prints
#   <original>|<path to use>|<width>|<height>
# Images whose long side exceeds -Max are re-encoded as JPEG into -OutDir; others are passed through.
param([string]$OutDir, [int]$Max = 1568)
Add-Type -AssemblyName System.Drawing
New-Item -ItemType Directory -Force $OutDir | Out-Null
$jpeg = [System.Drawing.Imaging.ImageCodecInfo]::GetImageEncoders() | Where-Object MimeType -eq 'image/jpeg'
$ep = New-Object System.Drawing.Imaging.EncoderParameters 1
$ep.Param[0] = New-Object System.Drawing.Imaging.EncoderParameter ([System.Drawing.Imaging.Encoder]::Quality), 88L
while ($null -ne ($p = [Console]::In.ReadLine())) {
    if (-not $p) { continue }
    try {
        $img = [System.Drawing.Image]::FromFile($p)
        $w = $img.Width; $h = $img.Height
        $long = [Math]::Max($w, $h)
        if ($long -le $Max) { $img.Dispose(); "$p|$p|$w|$h"; continue }
        $s = $Max / $long; $nw = [int]($w * $s); $nh = [int]($h * $s)
        $bmp = New-Object System.Drawing.Bitmap $nw, $nh
        $g = [System.Drawing.Graphics]::FromImage($bmp)
        $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
        $g.DrawImage($img, 0, 0, $nw, $nh)
        $out = Join-Path $OutDir ([IO.Path]::GetRandomFileName() + '.jpg')
        $bmp.Save($out, $jpeg, $ep)
        $g.Dispose(); $bmp.Dispose(); $img.Dispose()
        "$p|$out|$nw|$nh"
    } catch {
        "$p|$p|0|0"   # unreadable by System.Drawing (e.g. webp): pass through, Ollama may still decode it
    }
}
