@echo off
REM  morning_token.bat -- daily Fyers login for the Equity BTST board (:8055).
REM  Fyers tokens die at about 06:00 IST, so log in once each trading morning.
REM  Tradebot and its VM get no token since 10 Dec 2026.

title Equity BTST Fyers login
setlocal
set REPO=d:\Python Projects\Tradebot

cd /d "%REPO%"


echo.
echo [1/2] Opening Fyers login in your browser -- log in (FY_ID, PIN, TOTP)...
".venv\Scripts\python.exe" fyers_auth.py
if errorlevel 1 (
  echo.
  echo  LOGIN FAILED -- token not refreshed. Fix and re-run.
  pause & exit /b 1
)

echo.
echo [2/2] Done. Token saved to Equity_Intra_BTST\data\secrets\fyers_access_token.txt
echo       Used by the Equity BTST board, Index F^&O page. You can close this window.
echo.
pause
