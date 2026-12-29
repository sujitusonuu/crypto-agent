"""Telegram alerts. Reads TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from environment variables
(GitHub Actions secrets in the cloud). If they are missing, alerts are skipped silently.
If the chat ID is wrong (for example the bot's own ID), the agent looks up the private chat
that messaged the bot, remembers it in models/telegram_chat.json and uses that instead.
A failed alert never stops the agent."""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

from profile_paths import LABEL, PROFILE

SAVED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "telegram_chat.json")


def enabled():
    return bool(os.environ.get("TELEGRAM_BOT_TOKEN") and (os.environ.get("TELEGRAM_CHAT_ID") or os.path.exists(SAVED)))


def _api(method, params=None):
    token = os.environ["TELEGRAM_BOT_TOKEN"].strip()
    data = urllib.parse.urlencode(params or {}).encode()
    req = urllib.request.Request(f"https://api.telegram.org/bot{token}/{method}", data=data)
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode())


def _chat_id():
    if os.path.exists(SAVED):
        with open(SAVED) as f:
            return str(json.load(f)["chat_id"])
    return os.environ.get("TELEGRAM_CHAT_ID", "").strip()


def _discover_chat():
    """Most recent private chat (a person, not a bot) that sent a message to the bot."""
    try:
        res = _api("getUpdates").get("result", [])
    except Exception:
        return None
    for u in reversed(res):
        m = u.get("message") or u.get("edited_message") or u.get("my_chat_member") or {}
        chat = m.get("chat") or {}
        if chat.get("type") == "private" and not (m.get("from") or {}).get("is_bot"):
            return chat.get("id")
    return None


def _send_to(chat, text):
    return _api("sendMessage", {"chat_id": chat, "text": text, "parse_mode": "HTML",
                                "disable_web_page_preview": "true"}).get("ok", False)


def send(text):
    if not enabled():
        return False
    if PROFILE:                      # say which agent is talking
        text = f"⚡ <b>[{LABEL}]</b>\n{text}"
    return _deliver(text)


def _deliver(text, retry=True):
    try:
        return _send_to(_chat_id(), text)
    except urllib.error.HTTPError as e:
        # Telegram explains the problem in the response body (never contains the token)
        try:
            body = json.loads(e.read().decode())
        except Exception:
            body = {}
        why = body.get("description", "")
        if e.code == 429 and retry:      # many trades at once: Telegram asks to slow down
            time.sleep(min(60, int(body.get("parameters", {}).get("retry_after", 5))) + 1)
            return _deliver(text, retry=False)
        print(f"  telegram: send failed: HTTP {e.code} {why}")
        if e.code in (400, 403) and ("bot" in why or "chat not found" in why):
            cid = _discover_chat()
            if cid and str(cid) != _chat_id():
                try:
                    if _send_to(cid, text):
                        os.makedirs(os.path.dirname(SAVED), exist_ok=True)
                        with open(SAVED, "w") as f:
                            json.dump({"chat_id": cid}, f)
                        print("  telegram: found your chat from messages sent to the bot - using it from now on")
                        return True
                except Exception:
                    pass
            print("  telegram: open the bot in Telegram, press Start and send it any message, then run again")
        return False
    except Exception as e:
        # never print the token; the URL contains it
        print("  telegram: send failed:", type(e).__name__)
        return False
