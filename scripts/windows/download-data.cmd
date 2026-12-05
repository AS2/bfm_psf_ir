@echo off
rem Wrapper for Download-BfmData.ps1 (double-click or run from cmd).
rem All arguments are passed through, e.g.:
rem   download-data.cmd -Destination D:\datasets\bfm_psf_ir\data
rem   download-data.cmd -Only processed/minibench
rem   download-data.cmd -ListOnly
chcp 65001 >nul
setlocal

set "SCRIPT=%~dp0Download-BfmData.ps1"
if not exist "%SCRIPT%" (
    echo [x] Download-BfmData.ps1 not found next to this file
    exit /b 1
)

rem Windows PowerShell 5.1 reads .ps1 as ANSI unless the file starts with a UTF-8 BOM.
rem Without the BOM Cyrillic literals turn into smart quotes and parsing fails.
set "BOMSTATE="
for /f "usebackq delims=" %%B in (`powershell.exe -NoProfile -Command "$b=[IO.File]::ReadAllBytes('%~dp0Download-BfmData.ps1'); if ($b.Length -ge 3 -and $b[0] -eq 239 -and $b[1] -eq 187 -and $b[2] -eq 191) { 'ok' } else { 'nobom' }"`) do set "BOMSTATE=%%B"
if /i not "%BOMSTATE%"=="ok" (
    echo [!] Download-BfmData.ps1 has no UTF-8 BOM.
    echo     PowerShell 5.1 will misread Cyrillic and fail with "unexpected token".
    echo     Re-save the file as "UTF-8 with BOM" or copy it from the repo again.
    echo.
)

powershell.exe -NoProfile -NoLogo -ExecutionPolicy Bypass -File "%SCRIPT%" %*
set "RC=%ERRORLEVEL%"

echo.
if "%RC%"=="0" (
    echo [ok] done, exit code 0
) else (
    echo [x] exit code %RC%
)

rem Pause only when started by double-click, not from another script.
echo %CMDCMDLINE% | find /i "%~nx0" >nul && pause
exit /b %RC%
