Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "  Pushing to GitHub: ShaikSajid3406     " -ForegroundColor Green
Write-Host "  Repo: deep-fruit-veg                   " -ForegroundColor Green
Write-Host "=========================================" -ForegroundColor Cyan

$gitExe = "$env:LOCALAPPDATA\Programs\Git\cmd\git.exe"
if (-not (Test-Path $gitExe)) {
    $gitExe = "git"
}

& $gitExe push -u origin main

if ($LASTEXITCODE -eq 0) {
    Write-Host "`nProject successfully published to: https://github.com/ShaikSajid3406/deep-fruit-veg" -ForegroundColor Green
} else {
    Write-Host "`nIf you received an error, make sure you created the repository 'deep-fruit-veg' on GitHub first!" -ForegroundColor Yellow
}
