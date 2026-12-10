@echo off
REM ============================================================================
REM  morning_token.bat  --  one-click daily Fyers token refresh for the cloud VM
REM
REM  Fyers tokens die at a fixed ~06:00-IST cutoff (NOT 24h from issue), and its
REM  unattended TOTP API login is anti-bot blocked, so each trading morning run
REM  this once on your laptop:
REM    1. Opens a browser, you log into Fyers (FY_ID / PIN / TOTP)
REM    2. Saves the fresh access_token.txt locally
REM    3. Uploads it to the VM over SSH (key-only)
REM    4. Restarts the VM capture so it picks up the new token
REM  Then close the laptop -- the VM captures + serves all session, anywhere.
REM ============================================================================

setlocal
set REPO=d:\Python Projects\Tradebot
set PEM=%USERPROFILE%\Downloads\tradebot-key.pem
set VM=ubuntu@13.233.88.148

cd /d "%REPO%"

REM --- make sure Windows ssh accepts the key (perms must be private) ----------
icacls "%PEM%" /inheritance:r /grant:r "%USERNAME%:R" >nul 2>&1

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
echo       2026-12-10: Tradebot gets NO Fyers token (its access_token.txt is retired) and
echo       nothing goes to the VM. Only Equity_Intra_BTST Index F^&O option chains use it.
echo       Old 5-step VM flow kept in morning_token.vm.bat.bak
echo.
pause
