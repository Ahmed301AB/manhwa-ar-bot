"""Which Cloudflare account does each key belong to, and which email owns it.

Prints the account name and id, then whatever identity the token is allowed to
read: the user endpoint for a user-owned token, the memberships for a scoped
one. The key itself is never printed.
"""
import json
import os
import urllib.error
import urllib.request

KEYS = [
    ("CLOUDFLARE_API_KEY (pool 1)", os.environ.get("TRANSLATE_API_KEY", "")),
    ("CLOUDFLARE2_API_KEY (pool 2)", os.environ.get("CLOUDFLARE2_API_KEY", "")),
]


def get(path: str, key: str):
    req = urllib.request.Request(
        "https://api.cloudflare.com/client/v4" + path,
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(body)
        except Exception:  # noqa: BLE001
            return e.code, {"raw": body[:300]}
    except Exception as exc:  # noqa: BLE001
        return 0, {"error": str(exc)}


for label, key in KEYS:
    print("=" * 60)
    print(label)
    if not key:
        print("  no key in the environment")
        continue
    status, data = get("/accounts", key)
    print("  GET /accounts ->", status)
    for acc in (data.get("result") or [])[:10]:
        if isinstance(acc, dict):
            print("   account:", acc.get("name"), "| id:", acc.get("id"))
    if status != 200:
        print("   body:", json.dumps(data)[:300])
    status, data = get("/user", key)
    print("  GET /user ->", status)
    if status == 200:
        u = data.get("result") or {}
        print("   email:", u.get("email"), "| name:", u.get("first_name"), u.get("last_name"))
    else:
        print("   body:", json.dumps(data)[:300])
    status, data = get("/memberships", key)
    print("  GET /memberships ->", status)
    for m in (data.get("result") or [])[:10]:
        if isinstance(m, dict):
            acc = m.get("account") or {}
            user = m.get("user") or {}
            print("   member of:", acc.get("name"), "| account id:", acc.get("id"),
                  "| user email:", user.get("email"))
