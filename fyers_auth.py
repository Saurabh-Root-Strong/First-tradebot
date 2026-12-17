"""
fyers_auth.py: Daily Fyers access-token generator with auto-capture.

Run this ONCE before starting TradeBot each trading day.
Fyers tokens expire at a fixed ~06:00-IST cutoff the morning after issue (NOT 24h
from issue), so run this each trading morning before the session.

Requirements: only 'requests' (already installed)

Usage:
    python fyers_auth.py

What happens:
    1. A local server starts on http://127.0.0.1:8085
    2. Your browser opens the Fyers login page
    3. You log in — Fyers redirects to http://127.0.0.1:8085 automatically
    4. The server captures the auth_code — NO copy-paste needed
    5. Access token is generated and saved to access_token.txt
    6. TradeBot.py reads it automatically

IMPORTANT — One-time Fyers Dashboard setup:
    Your app's redirect URI must be set to: http://127.0.0.1:8085
    Dashboard → your app → Edit (⋮) → change http://127.0.0.1 to http://127.0.0.1:8085 → Save
"""

import hashlib
import http.server
import os
import sys
import webbrowser
from pathlib import Path
from urllib.parse import urlencode, urlparse, parse_qs

import requests

# ── Credentials ────────────────────────────────────────────────────────────────
CLIENT_ID    = os.environ.get("FYERS_APP_ID",     "WVDZUTO6HL-100")
SECRET_KEY   = os.environ.get("FYERS_SECRET_KEY", "").strip()
if not SECRET_KEY:
    # 2026-12-11: no secret in the source any more (this repo is public). Same git-ignored
    # file the eqbtst board's login button reads.
    try:
        SECRET_KEY = open(os.environ.get(
            "EQBTST_FYERS_SECRET_FILE",
            r"d:/Python Projects/Equity_Intra_BTST/data/secrets/fyers_app_secret.txt"),
            encoding="utf-8").read().strip()
    except OSError:
        SECRET_KEY = ""   # main() then asks for it
LOCAL_PORT   = int(os.environ.get("FYERS_PORT",   "8085"))
REDIRECT_URI = f"http://127.0.0.1:{LOCAL_PORT}"

# Fyers V3 endpoints
_AUTH_CODE_URL = "https://api-t1.fyers.in/api/v3/generate-authcode"
_VALIDATE_URL  = "https://api-t1.fyers.in/api/v3/validate-authcode"

from tradebot.adapters.broker.token import TOKEN_FILE   # single broker-token source

# 2026-12-10 (user): Tradebot no longer receives the Fyers feed. The token goes ONLY to
# Equity_Intra_BTST (Index F&O option chains), in its git-ignored data/secrets/. Tradebot's
# own access_token.txt is retired (renamed *.retired), so no Tradebot program can use Fyers.
from pathlib import Path as _P
EQBTST_TOKEN_FILE = _P(os.environ.get(
    "EQBTST_FYERS_TOKEN_FILE",
    r"d:/Python Projects/Equity_Intra_BTST/data/secrets/fyers_access_token.txt"))


# ── Local OAuth callback server ────────────────────────────────────────────────

class _CallbackHandler(http.server.BaseHTTPRequestHandler):
    """Handles the single GET redirect from Fyers after login."""

    captured: dict = {}   # shared across handler instances

    def do_GET(self) -> None:
        params = parse_qs(urlparse(self.path).query)
        # Fyers sends both 'code' and 'auth_code' — prefer 'auth_code'
        code = (params.get("auth_code") or params.get("code") or [None])[0]

        if code:
            _CallbackHandler.captured["auth_code"] = code
            html = (
                b"<html><body style='font-family:sans-serif;text-align:center;margin-top:80px'>"
                b"<h2 style='color:#2e7d32'>&#10003; Login successful!</h2>"
                b"<p>Auth code captured. Return to the terminal.</p>"
                b"</body></html>"
            )
        else:
            html = (
                b"<html><body style='font-family:sans-serif;text-align:center;margin-top:80px'>"
                b"<h2 style='color:#c62828'>&#10007; No auth code received.</h2>"
                b"<p>Run fyers_auth.py again.</p>"
                b"</body></html>"
            )

        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(html)

    def log_message(self, *_) -> None:
        pass  # suppress server access logs


def _wait_for_auth_code(timeout: int = 120) -> str:
    """Start local server, block until Fyers redirects with auth_code."""
    _CallbackHandler.captured.clear()
    server = http.server.HTTPServer(("127.0.0.1", LOCAL_PORT), _CallbackHandler)
    server.timeout = 2  # check every 2s so we can detect timeout

    deadline = timeout
    while "auth_code" not in _CallbackHandler.captured and deadline > 0:
        server.handle_request()
        deadline -= 2

    server.server_close()

    if "auth_code" not in _CallbackHandler.captured:
        raise TimeoutError(f"No redirect received within {timeout} seconds. Did you log in?")

    return _CallbackHandler.captured["auth_code"]


def _eqbtst_listener() -> bool:
    """Is the eqbtst board's login listener on our port? (its /url answers with its mark)"""
    import json
    import urllib.request
    try:
        with urllib.request.urlopen(f"{REDIRECT_URI}/url", timeout=1.5) as r:
            return json.loads(r.read().decode("utf-8")).get("app") == "eqbtst-fyers-login"
    except Exception:
        return False


# ── Token exchange ─────────────────────────────────────────────────────────────

def generate_access_token(auth_code: str, secret_key: str) -> str:
    app_id_hash = hashlib.sha256(
        f"{CLIENT_ID}:{secret_key}".encode("utf-8")
    ).hexdigest()

    resp = requests.post(
        _VALIDATE_URL,
        json={
            "grant_type": "authorization_code",
            "appIdHash":  app_id_hash,
            "code":       auth_code,
        },
        headers={"Content-Type": "application/json"},
        timeout=20,
    )

    try:
        data = resp.json()
    except Exception:
        data = {}

    if not resp.ok:
        msg = data.get("message") or data.get("errmsg") or resp.text or "Unknown error"
        raise RuntimeError(f"HTTP {resp.status_code} from Fyers: {msg}")

    if data.get("s") != "ok":
        raise RuntimeError(f"Fyers rejected token: {data}")

    token = data.get("access_token", "")
    if not token:
        raise RuntimeError(f"Empty token in response: {data}")
    return token


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    sep = "=" * 62
    print(sep)
    print("  FYERS DAILY TOKEN GENERATOR")
    print(sep)
    print(f"  App ID      : {CLIENT_ID}")
    print(f"  Redirect URI: {REDIRECT_URI}")
    print(sep)

    secret_key = SECRET_KEY
    if not secret_key:
        secret_key = input(
            "\nEnter your App Secret (Fyers API Dashboard → your app): "
        ).strip()
        if not secret_key:
            print("ERROR: App Secret is required.")
            sys.exit(1)

    # Build Fyers login URL
    auth_url = (
        f"{_AUTH_CODE_URL}?"
        + urlencode({
            "client_id":     CLIENT_ID,
            "redirect_uri":  REDIRECT_URI,
            "response_type": "code",
            "state":         "tradebot",
            "scope":         "",
            "nonce":         "",
        })
    )

    # 2026-12-11: the eqbtst board (Index F&O page) runs its own listener on this port for
    # its "Log in to Fyers" button. If it holds the port, hand the redirect to it: it swaps
    # the code and saves the same token file; here we only open the browser and wait.
    if _eqbtst_listener():
        before = EQBTST_TOKEN_FILE.stat().st_mtime if EQBTST_TOKEN_FILE.exists() else 0.0
        print(f"\nThe eqbtst board is listening on {REDIRECT_URI} — it will save the token.")
        print("Opening Fyers login in your browser...\n")
        webbrowser.open(auth_url, new=1)
        print("Waiting for the green tick page (timeout: 3 minutes)...")
        import time
        for _ in range(90):
            time.sleep(2)
            if EQBTST_TOKEN_FILE.exists() and EQBTST_TOKEN_FILE.stat().st_mtime > before:
                print()
                print(sep)
                print("  SUCCESS — token saved by the eqbtst board")
                print(f"  Saved to    : {EQBTST_TOKEN_FILE.resolve()}")
                print(sep)
                return
        print("\nERROR: no new token within 3 minutes. Use the board's 'Log in to Fyers' "
              "button, or close the board and run this again.")
        sys.exit(1)

    print(f"\nStarting local callback server on {REDIRECT_URI} ...")
    print("Opening Fyers login in your browser...\n")

    # Open browser AFTER server is ready (server starts on first handle_request call)
    webbrowser.open(auth_url, new=1)

    print("Waiting for you to log in (timeout: 2 minutes)...")
    print("After login, the browser shows a green success page automatically.\n")

    try:
        auth_code = _wait_for_auth_code(timeout=120)
    except TimeoutError as exc:
        print(f"\nERROR: {exc}")
        print("Make sure the redirect URI in your Fyers Dashboard is exactly:")
        print(f"  {REDIRECT_URI}")
        sys.exit(1)

    print("Auth code captured automatically.")
    print("\nGenerating access token...")

    try:
        access_token = generate_access_token(auth_code, secret_key)
    except Exception as exc:
        print(f"\nERROR: {exc}")
        print("\nCommon causes:")
        print("  - auth_code expired  (took more than 60s after login)")
        print("  - wrong Secret Key")
        print("  - redirect URI mismatch between code and Fyers Dashboard")
        sys.exit(1)

    EQBTST_TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    EQBTST_TOKEN_FILE.write_text(access_token, encoding="utf-8")

    print()
    print(sep)
    print("  SUCCESS — Access token generated")
    print(sep)
    print(f"  Saved to    : {EQBTST_TOKEN_FILE.resolve()}")
    print()

    # Ship it to the VM in the SAME action that minted it. The VM cannot mint its own
    # (headless TOTP is 404-blocked by Fyers), so the upload is the only path — and as
    # a separate manual step it was skipped on 2026-08-28, costing the VM every tick
    # from 09:15 to 09:46. Best-effort: the token is already on disk, so a failed or
    # skipped push (no SSH key, laptop offline, local-only dev) must never look like a
    # failed login. push_token.py prints exactly what it did and how to retry.
    # 2026-12-10: Tradebot retired as a Fyers consumer. The token now feeds only
    # Equity_Intra_BTST's Index F&O capture on this laptop; a VM copy would restart the
    # VM capturer and spend the same login's 5,000/day Data budget. Push only on request.
    try:
        if os.environ.get("TRADEBOT_PUSH_VM", "0") != "1":
            raise RuntimeError("off (set TRADEBOT_PUSH_VM=1 to send the token to the VM)")
        from push_token import push
        push()
    except Exception as exc:                       # import/OS error — never fatal here
        print(f"  VM push skipped ({type(exc).__name__}: {exc}) — "
              f"run push_token.py manually if the VM needs this token.")
    print()
    print("  TradeBot.py will auto-read access_token.txt on startup.")
    print()
    print("  Now run:  .venv\\Scripts\\python.exe TradeBot.py")
    print(sep)


if __name__ == "__main__":
    main()
