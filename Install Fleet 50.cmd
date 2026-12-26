@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
title Fleet 50 - Windows setup
set "FLEET_CACHE=%LOCALAPPDATA%\Fleet50\runtime-v1"
set "FLEET_TOOLS=%FLEET_CACHE%\tools"
if not exist "bin\VImenu.asi" (
 echo Download and extract the Windows release ZIP from GitHub Releases first.
 goto fail
)
echo Preparing Fleet 50. Your vehicles and generated files stay on this PC.
set "FLEET_MODE="
if /i "%~1"=="--check" set "FLEET_MODE=--check"
if /i "%~1"=="--report" set "FLEET_MODE=--report"
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop';$d=$env:FLEET_CACHE;New-Item -Force -ItemType Directory -Path $env:FLEET_TOOLS|Out-Null;$z=Join-Path $d 'python.zip';function ZipHash { [BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([IO.File]::ReadAllBytes($z))).Replace('-','') };$sha='4ACBED6DD1C744B0376E3B1CF57CE906F9DC9E95E68824584C8099A63025A3C3';if(!(Test-Path -LiteralPath $z) -or (ZipHash) -ne $sha){$ProgressPreference='SilentlyContinue';Invoke-WebRequest -UseBasicParsing 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip' -OutFile $z};if((ZipHash) -ne $sha){throw 'Python checksum mismatch'};Add-Type -AssemblyName System.IO.Compression.FileSystem; $p=Join-Path $d ('python-'+[guid]::NewGuid().ToString('N'));[IO.Compression.ZipFile]::ExtractToDirectory($z,$p);[IO.File]::WriteAllLines((Join-Path $p 'python312._pth'),[string[]]@('python312.zip','.',(Get-Location).Path,(Join-Path (Get-Location).Path 'native_import')),[Text.UTF8Encoding]::new($false));$opts=@('-B','-u','setup_windows.py');if($env:FLEET_MODE){$opts+=$env:FLEET_MODE};& (Join-Path $p 'python.exe') @opts;exit $LASTEXITCODE"
if errorlevel 1 goto fail
echo Finished.
if /i "%~1"=="--check" exit /b 0
pause
exit /b 0
:fail
echo Setup did not complete. Read the message above before retrying.
pause
exit /b 1
