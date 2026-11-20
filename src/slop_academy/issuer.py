"""A local stand-in for an OAuth authorization server: one signing key pair on disk, and signed
JWT access tokens with the claims a resource server checks.

Lab 10's remote part puts `search_docs` behind Streamable HTTP and makes the server an OAuth
resource server. The server's side of that (validating the signature, the issuer, the audience,
the expiry and a scope per tool, and answering 401 or 403 with the right challenge) is the lab.
This module is the other side, so the lab needs no identity provider: it mints tokens the way an
authorization server would after a client asked for one with a `resource` (RFC 8707) and a
`scope`, and it mints the bad ones a rejection test needs (no audience, the wrong audience,
missing scopes, the wrong issuer, expired, or signed by a key the issuer never published).

Tokens follow the JWT access-token profile (RFC 9068): header `typ` `at+jwt`, claims `iss`,
`sub`, `aud`, `client_id`, `iat`, `exp`, `jti` and a space-separated `scope`. The key is RSA
2048 with RS256, the default algorithm most JWT verifiers expect. The private key never leaves
the issuer's directory (`<data dir>/auth`); a server reads the public key (`public_key_pem()`,
or `issuer-public.pem` in that directory) or the key set (`jwks()`, `jwks.json`).
"""

from __future__ import annotations

import json
import os
import secrets
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from joserfc import jwt
from joserfc.jwk import KeySet, RSAKey

from .errors import ConfigError

# An identifier, not an address: nothing listens there. A server checks `iss` against it.
DEFAULT_ISSUER = "https://issuer.slop.localhost"
DEFAULT_SUBJECT = "lab-client"
DEFAULT_CLIENT_ID = "slop-lab"
# Short-lived by default, as the MCP authorization spec asks of access tokens.
DEFAULT_TTL_S = 300
ALGORITHM = "RS256"
TOKEN_TYPE = "at+jwt"
KEY_BITS = 2048
# How long ago an expired token ran out: past any clock-skew leeway a verifier allows.
EXPIRED_BY_S = 600

PRIVATE_KEY_FILE = "issuer-private.pem"
PUBLIC_KEY_FILE = "issuer-public.pem"
JWKS_FILE = "jwks.json"


@dataclass(frozen=True)
class MintedToken:
    """A signed token and what went into it, for a test table or a debugging print."""

    token: str
    header: dict[str, Any] = field(default_factory=dict)
    claims: dict[str, Any] = field(default_factory=dict)


class LocalIssuer:
    """Signs access tokens with one RSA key. `load_or_create()` keeps the key in a directory so
    every process (the token command, two server replicas, a measurement script) shares it."""

    def __init__(self, key: RSAKey, issuer: str = DEFAULT_ISSUER) -> None:
        if not key.is_private:
            raise ValueError("the issuer needs the private key to sign")
        if not issuer:
            raise ConfigError("the issuer identifier must not be empty")
        self.key = key
        self.issuer = issuer

    @classmethod
    def generate(cls, issuer: str = DEFAULT_ISSUER) -> LocalIssuer:
        """A new key pair in memory only (tests, or a throwaway issuer)."""
        return cls(_new_key(), issuer)

    @classmethod
    def load_or_create(
        cls, directory: Path, issuer: str = DEFAULT_ISSUER
    ) -> tuple[LocalIssuer, bool]:
        """The issuer whose key lives in `directory`, creating the key pair on first use.

        Returns the issuer and whether the key was created just now. The private key file is
        readable by its owner only; the public key and the key set are rewritten from it on
        every load, so deleting them is harmless and deleting the private key rotates the key
        (every token signed before then stops verifying)."""
        directory.mkdir(parents=True, exist_ok=True)
        private = directory / PRIVATE_KEY_FILE
        created = False
        if not private.exists():
            key = _new_key()
            try:
                fd = os.open(private, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                pass  # another process created it first: use theirs
            else:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(key.as_pem(private=True))
                created = True
        try:
            key = RSAKey.import_key(private.read_bytes(), parameters={"use": "sig"})
        except ValueError as exc:
            raise ConfigError(
                f"the issuer key in {private} is not a readable RSA private key",
                "delete it to create a new key pair",
            ) from exc
        key.ensure_kid()
        issuer_obj = cls(key, issuer)
        _write_if_changed(directory / PUBLIC_KEY_FILE, issuer_obj.public_key_pem())
        _write_if_changed(directory / JWKS_FILE, json.dumps(issuer_obj.jwks(), indent=2) + "\n")
        return issuer_obj, created

    @property
    def key_id(self) -> str:
        """The `kid` every token's header carries: the key's RFC 7638 thumbprint."""
        return self.key.kid or self.key.thumbprint()

    def public_key_pem(self) -> str:
        return self.key.as_pem(private=False).decode("ascii")

    def jwks(self) -> dict[str, Any]:
        """The public key set, as an authorization server publishes it at its `jwks_uri`."""
        public = self.key.as_dict(private=False)
        public.update({"kid": self.key_id, "use": "sig", "alg": ALGORITHM})
        return KeySet([RSAKey.import_key(public)]).as_dict()

    def mint(
        self,
        *,
        audience: str | Iterable[str] | None,
        scopes: Iterable[str] = (),
        subject: str = DEFAULT_SUBJECT,
        client_id: str = DEFAULT_CLIENT_ID,
        ttl_s: int = DEFAULT_TTL_S,
        issuer: str | None = None,
        expired: bool = False,
        untrusted_key: bool = False,
        now: float | None = None,
    ) -> MintedToken:
        """Sign an access token.

        `audience` is the resource the token is for (the canonical URI of the MCP server, as a
        client passes it in the `resource` parameter); None leaves `aud` out. `scopes` become the
        space-separated `scope` claim, in the order given, duplicates dropped; none leaves the
        claim out. `issuer` overrides `iss` for this token only. `expired` back-dates the token
        so it ran out `EXPIRED_BY_S` seconds ago. `untrusted_key` signs with a fresh key that is
        never saved or published, under this issuer's `kid`, so only a signature check can tell
        the token from a good one."""
        if ttl_s <= 0:
            raise ConfigError(f"the token lifetime must be positive, got {ttl_s} seconds")
        issued = int(time.time() if now is None else now)
        if expired:
            issued -= ttl_s + EXPIRED_BY_S
        claims: dict[str, Any] = {
            "iss": self.issuer if issuer is None else issuer,
            "sub": subject,
            "client_id": client_id,
            "iat": issued,
            "exp": issued + ttl_s,
            "jti": secrets.token_urlsafe(16),
        }
        aud = _audience(audience)
        if aud is not None:
            claims["aud"] = aud
        scope = " ".join(dict.fromkeys(s for s in scopes if s))
        if scope:
            claims["scope"] = scope
        header = {"alg": ALGORITHM, "typ": TOKEN_TYPE, "kid": self.key_id}
        key = _new_key() if untrusted_key else self.key
        return MintedToken(jwt.encode(header, claims, key), header, claims)


def _new_key() -> RSAKey:
    key = RSAKey.generate_key(KEY_BITS, parameters={"use": "sig"}, private=True)
    key.ensure_kid()
    return key


def _audience(audience: str | Iterable[str] | None) -> str | list[str] | None:
    if audience is None:
        return None
    if isinstance(audience, str):
        return audience or None
    values = list(dict.fromkeys(a for a in audience if a))
    if not values:
        return None
    return values[0] if len(values) == 1 else values


def _write_if_changed(path: Path, text: str) -> None:
    if not path.exists() or path.read_text(encoding="ascii") != text:
        path.write_text(text, encoding="ascii")
