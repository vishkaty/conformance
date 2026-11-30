#   Copyright 2026 UCP Authors
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.

"""Sign outgoing requests per RFC 9421, so the suite can present a credential.

Until now the runner sent none, which left two Business MUSTs unexercisable:
`REQ-SHOPPING-ORDER-0009` names API keys, OAuth 2.0, mutual TLS or HTTP
Message Signatures as the mechanisms, and a test cannot show a business
enforcing one without holding one. `UCP-Agent` is not a credential: it is a
self-asserted profile URI, and a Platform MUST at that.

The signer covers exactly the components `signatures.md` requires of a
verifier, which is the set that makes a signature cover the message:
`@method`, `@authority` and `@path` always, `@query` when the target has one,
`content-digest` and `content-type` when there is a body, and
`idempotency-key`, `ucp-agent` and `signature-agent` when those headers are
present. Omitting one while the element is present means the signature does
not cover the message, so the set is derived from the request rather than
configured.

Two details are easy to get wrong and are tested. The ECDSA signature is the
raw `r||s` pair of RFC 9421, not the ASN.1 DER a signing library returns by
default, which is the defect issue #105 reports in another SDK. And
`@signature-params` carries no `alg`: the algorithm comes from the key the
verifier resolved, not from the message, so a signer cannot name a weaker one.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
from typing import Any
from urllib.parse import urlsplit

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric import utils as asym_utils


# Headers that join the covered set once they are on the message, in the order
# `signatures.md` lists them.
_CONDITIONAL_HEADERS = ("idempotency-key", "ucp-agent", "signature-agent")
_LABEL = "sig1"
_COORDINATE_BYTES = 32  # P-256


def _b64u(data: bytes) -> str:
  """Base64url without padding, the JOSE encoding."""
  return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def content_digest(body: bytes) -> str:
  """Return the RFC 9530 Content-Digest value for the raw body bytes."""
  digest = hashlib.sha256(body).digest()
  return "sha-256=:" + base64.b64encode(digest).decode("ascii") + ":"


def jwk_thumbprint(jwk: dict[str, Any]) -> str:
  """Return the RFC 7638 SHA-256 thumbprint of an EC JWK, base64url.

  The member order is the lexicographic one RFC 7638 fixes, which is also
  what the reference verifier hashes, so the keyid we send selects the key we
  published.
  """
  canonical = json.dumps(
    {member: jwk[member] for member in ("crv", "kty", "x", "y")},
    separators=(",", ":"),
  )
  return _b64u(hashlib.sha256(canonical.encode("utf-8")).digest())


class RequestSigner:
  """Signs requests with one P-256 key and publishes its public half."""

  def __init__(
    self,
    private_key: ec.EllipticCurvePrivateKey,
    profile_url: str,
    label: str = _LABEL,
  ) -> None:
    """Hold the key and the profile URL the keyid will be resolved through."""
    if not isinstance(private_key.curve, ec.SECP256R1):
      raise ValueError(
        f"the signer is P-256 only; got {private_key.curve.name}"
      )
    self._key = private_key
    self.profile_url = profile_url
    self.label = label
    self._jwk = self._build_jwk()
    self.key_id = jwk_thumbprint(self._jwk)
    self._jwk["kid"] = self.key_id
    self.last_signature_base: bytes | None = None

  def _build_jwk(self) -> dict[str, Any]:
    numbers = self._key.public_key().public_numbers()
    return {
      "kty": "EC",
      "crv": "P-256",
      "x": _b64u(numbers.x.to_bytes(_COORDINATE_BYTES, "big")),
      "y": _b64u(numbers.y.to_bytes(_COORDINATE_BYTES, "big")),
    }

  def public_jwk(self) -> dict[str, Any]:
    """Return the public JWK to publish, with its kid and no private half."""
    return dict(self._jwk)

  def covered_components(
    self, url: str, headers: dict[str, str], has_body: bool
  ) -> list[str]:
    """Return the components this message requires, in order."""
    lower = {name.lower() for name in headers}
    components = ["@method", "@authority", "@path"]
    if urlsplit(url).query:
      components.append("@query")
    if has_body:
      components.extend(["content-digest", "content-type"])
    components.extend(name for name in _CONDITIONAL_HEADERS if name in lower)
    return components

  def sign(
    self,
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None = None,
  ) -> dict[str, str]:
    """Return the headers to add so this request carries a signature.

    `Content-Digest` is returned alongside when there is a body, because the
    digest is one of the covered components and has to be the one on the wire.
    """
    parts = urlsplit(url)
    sending = {name.lower(): value for name, value in headers.items()}
    added: dict[str, str] = {}
    if body:
      digest = sending.get("content-digest") or content_digest(body)
      sending["content-digest"] = digest
      added["Content-Digest"] = digest

    components = self.covered_components(url, sending, bool(body))
    created = int(time.time())
    inner = " ".join(f'"{name}"' for name in components)
    raw_params = f'({inner});created={created};keyid="{self.key_id}"'

    def resolve(component: str) -> str | None:
      if component == "@method":
        return method.upper()
      if component == "@authority":
        return parts.netloc
      if component == "@path":
        return parts.path or "/"
      if component == "@query":
        return f"?{parts.query}"
      return sending.get(component)

    lines = []
    for component in components:
      value = resolve(component)
      if value is None:
        raise ValueError(f"cannot resolve the covered component {component!r}")
      lines.append(f'"{component}": {value}')
    lines.append(f'"@signature-params": {raw_params}')
    base = "\n".join(lines).encode("utf-8")
    self.last_signature_base = base

    der = self._key.sign(base, ec.ECDSA(hashes.SHA256()))
    r, s = asym_utils.decode_dss_signature(der)
    raw = r.to_bytes(_COORDINATE_BYTES, "big") + s.to_bytes(
      _COORDINATE_BYTES, "big"
    )
    added["Signature-Input"] = f"{self.label}={raw_params}"
    added["Signature"] = (
      f"{self.label}=:" + base64.b64encode(raw).decode("ascii") + ":"
    )
    return added


def generate_key() -> ec.EllipticCurvePrivateKey:
  """Return a fresh P-256 private key."""
  return ec.generate_private_key(ec.SECP256R1())
