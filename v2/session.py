"""Sign-in pass (`ls_auth` cookie) — the FastAPI reading side.

The Next.js site seals the pass (lsprofit-app lib/api/session.ts) and writes
the session row to `auth_sessions`; FastAPI only reads both.

Format: base64url(iv[12] | tag[16] | ciphertext), AES-256-GCM, key =
sha256(SESSION_SECRET), payload {"uid": users.id, "sid": auth_sessions.id,
"exp": unix ms}.

⚠️ The format is shared with lib/api/session.ts and lib/api/session-edge.ts in
lsprofit-app. Change the algorithm, iv length, part order or key derivation in
all three together, or sign-in silently splits between the site and the API.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
import os
import time
import uuid
from typing import Optional

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

log = logging.getLogger(__name__)

IV_LEN = 12
TAG_LEN = 16


def open_pass(token: str) -> Optional[dict]:
    """Unseal the pass and check its expiry. None for anything not a live pass:
    no secret, damaged, forged, another key, expired, or an old plain-JSON pass."""
    secret = os.environ.get("SESSION_SECRET")
    if not secret:
        log.error("SESSION_SECRET is not set — every pass is rejected")
        return None
    try:
        raw = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4))
    except (binascii.Error, ValueError):
        return None
    if len(raw) <= IV_LEN + TAG_LEN:
        return None
    iv, tag, enc = raw[:IV_LEN], raw[IV_LEN:IV_LEN + TAG_LEN], raw[IV_LEN + TAG_LEN:]
    key = hashlib.sha256(secret.encode("utf-8")).digest()
    try:
        # The site stores the tag before the ciphertext; AESGCM wants it at the end.
        payload = json.loads(AESGCM(key).decrypt(iv, enc + tag, None))
    except (InvalidTag, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    uid, sid, exp = payload.get("uid"), payload.get("sid"), payload.get("exp")
    # bool is an int subclass in Python: `true` must not pass as user 1
    if isinstance(uid, bool) or not isinstance(uid, int) or not isinstance(sid, str) \
            or isinstance(exp, bool) or not isinstance(exp, (int, float)):
        return None
    if exp < time.time() * 1000:
        return None
    try:
        payload["sid"] = uuid.UUID(sid)
    except ValueError:
        return None
    return payload


async def session_user_id(conn, payload: dict) -> Optional[int]:
    """The user id if the pass's session row is live (not revoked, not expired)
    and belongs to the same user the pass names; otherwise None."""
    row = await conn.fetchrow(
        """
        SELECT user_id FROM auth_sessions
         WHERE id = $1 AND revoked_at IS NULL AND expires_at > NOW()
        """,
        payload["sid"],
    )
    if row is None or row["user_id"] != payload["uid"]:
        return None
    return row["user_id"]
