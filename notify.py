"""Telegram alerts. Reads TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from environment variables
(GitHub Actions secrets in the cloud). If they are missing, alerts are skipped silently.
A failed alert never stops the agent."""
import json
import os
import urllib.parse
import urllib.request


def enabled():
    return bool(os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID"))


def send(text):
    if not enabled():
        return False
    token, chat = os.environ["TELEGRAM_BOT_TOKEN"].strip(), os.environ["TELEGRAM_CHAT_ID"].strip()
    data = urllib.parse.urlencode({"chat_id": chat, "text": text, "parse_mode": "HTML",
                                   "disable_web_page_preview": "true"}).encode()
    try:
        req = urllib.request.Request(f"https://api.telegram.org/bot{token}/sendMessage", data=data)
        with urllib.request.urlopen(req, timeout=15) as r:
            ok = json.loads(r.read().decode()).get("ok", False)
        if not ok:
            print("  telegram: message rejected")
        return ok
    except Exception as e:
        # never print the token; the URL contains it
        print("  telegram: send failed:", type(e).__name__)
        return False
