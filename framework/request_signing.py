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
`idempotency-key`, `ucp-agent`, `webhook-id`, `webhook-timestamp` and
`signature-agent` when those headers are present. Omitting one while the
element is present means the signature does not cover the message, so the set
is derived from the request rather than configured.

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
from pathlib import Path
import time
from typing import Any
from urllib.parse import urlsplit

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric import utils as asym_utils
import httpx


# Headers that join the covered set once they are on the message. This is
# the Required column of the Signed Components table in signatures.md, which
# is also the verifier coverage gate: a signature that leaves one of these
# uncovered while the request carries it is treated as unsigned, with
# coverage_insufficient. The webhook pair is here because the signer has to
# be a correct signer, not because the suite sends a webhook delivery.
# `signature-agent` is covered bare, which satisfies that gate. A signer
# that actually sent the header would be making a WBA shape signature,
# which additionally needs the `;key="<label>"` component parameter,
# `created`, `expires` and `tag="web-bot-auth"` (signatures.md items 5 and 6),
# and SHOULD carry a `nonce`; none of that is produced here and the suite sets
# no such header.
_CONDITIONAL_HEADERS = (
  "idempotency-key",
  "ucp-agent",
  "webhook-id",
  "webhook-timestamp",
  "signature-agent",
)
_LABEL = "sig1"
_COORDINATE_BYTES = 32  # P-256
# Less than the order of P-256 (about 1.158e77), so a value reduced into
# [1, _SCALAR_BOUND] is always a valid private scalar.
_SCALAR_BOUND = 2**255
# The port a scheme implies, which RFC 9421 leaves out of `@authority`.
_DEFAULT_PORTS = {"http": 80, "https": 443}
# httpx request extension that asks the hook to leave one request unsigned,
# so a test can show what a business does with no credential. An extension
# rather than a header: a header would travel to the server, where it would
# be an uncovered component nobody asked for. Groundwork: no test uses it
# yet, and the refusal tests that will are not in this change.
SKIP_SIGNING = "ucp_skip_signing"
# What the standing test key is derived from. Changing it changes the key
# the suite publishes, which a business holding a cached profile will not
# recognise until its cache expires.
DEFAULT_KEY_LABEL = "ucp-conformance default request signing key"


def _b64u(data: bytes) -> str:
  """Base64url without padding, the JOSE encoding."""
  return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _authority(parts) -> str:
  """Return the `@authority` value RFC 9421 derives from a target URI.

  The host is lowercased and the port left out when it is the scheme's
  default. A verifier rebuilds this from the Host header of the request, so
  a signer that copied the raw netloc would sign a different string than the
  verifier checks.

  The Python reference strips `:80` and `:443` whichever scheme is in use,
  so it would also refuse `https://host:80`. This follows RFC 9421 rather
  than that behaviour, and no such target is reachable in practice.

  `urlsplit` already lowercases `hostname` and `scheme`. It also strips the
  brackets from an IPv6 literal, which have to go back: `::1` is one of the
  local hosts this suite supports as a target, and a Host header carries it
  as `[::1]`, so an unbracketed authority signs a string the verifier never
  builds.
  """
  host = parts.hostname or ""
  if ":" in host:
    host = f"[{host}]"
  port = parts.port
  if port is None or port == _DEFAULT_PORTS.get(parts.scheme):
    return host
  return f"{host}:{port}"


def raw_signature(der: bytes) -> bytes:
  """Return the RFC 9421 `r||s` pair for a DER ECDSA signature, 64 bytes.

  Each half is FIXED WIDTH. About one signature in 256 has an r or an s whose
  minimal big-endian form is shorter than 32 bytes, and an unpadded encoding of
  that one is 63 bytes, which a verifier either rejects or reads with the two
  halves misaligned. It is the same shape of defect conformance#105 reports in
  `ucp-php-sdk`, where a signer and its own verifier agreed on DER and nothing
  caught it. ECDSA is randomised, so a test cannot search for a short
  coordinate repeatably; `tests/request_signing_test.py` builds the DER from
  chosen integers instead.
  """
  r, s = asym_utils.decode_dss_signature(der)
  return r.to_bytes(_COORDINATE_BYTES, "big") + s.to_bytes(
    _COORDINATE_BYTES, "big"
  )


def coordinate_b64u(value: int) -> str:
  """Return a P-256 public coordinate as fixed-width base64url.

  Same hazard as `raw_signature`, and worse: a short `x` or `y` changes the
  RFC 7638 thumbprint, so the keyid the signer publishes stops matching the
  keyid a verifier computes from the profile, and every request is refused
  with an unknown key rather than a bad signature.
  """
  return _b64u(value.to_bytes(_COORDINATE_BYTES, "big"))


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
      "x": coordinate_b64u(numbers.x),
      "y": coordinate_b64u(numbers.y),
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
        return _authority(parts)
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
    raw = raw_signature(der)
    added["Signature-Input"] = f"{self.label}={raw_params}"
    added["Signature"] = (
      f"{self.label}=:" + base64.b64encode(raw).decode("ascii") + ":"
    )
    return added


def generate_key() -> ec.EllipticCurvePrivateKey:
  """Return a fresh P-256 private key."""
  return ec.generate_private_key(ec.SECP256R1())


def default_key() -> ec.EllipticCurvePrivateKey:
  """Return the suite's standing test key, derived from a fixed label.

  Deliberately the same key in every run. A verifier caches the keys it
  resolved from a profile URL, and the reference holds them for five
  minutes, so a key generated per run would be published at the same
  profile URL the cached profile already covers: the verifier would keep
  checking against the previous key and refuse every request in a second
  run inside that window with key_not_found.

  This is a published test identity, not a secret, and nothing it signs is
  worth anything. Pass --signing_key to sign with a key of your own, and
  note that swapping keys inside the cache window has the same effect on
  the run that follows.
  """
  digest = hashlib.sha256(DEFAULT_KEY_LABEL.encode("utf-8")).digest()
  # A scalar has to lie in [1, n - 1], and SHA-256 can land above n, so the
  # digest is reduced. The bound is 2**255 rather than the curve order read
  # from the library: 2**255 is less than the order of P-256, so the result is
  # always a valid scalar, and it needs no API newer than `derive_private_key`
  # itself. Reading `curve.group_order` would have pinned `cryptography` to a
  # recent release for every consumer of this package, for one constant.
  return ec.derive_private_key(
    int.from_bytes(digest, "big") % _SCALAR_BOUND + 1, ec.SECP256R1()
  )


def load_private_key(path) -> ec.EllipticCurvePrivateKey:
  """Read an unencrypted PEM private key, refusing anything but P-256.

  Args:
    path: The PEM file holding the key.

  Returns:
    The P-256 private key the file holds.

  Raises:
    ValueError: The file is not a readable PEM private key, or the key is
      not P-256. The message names the path, because a mistyped flag is the
      likely cause and the error is otherwise hard to place.

  """
  try:
    key = serialization.load_pem_private_key(
      Path(path).read_bytes(), password=None
    )
  except (OSError, TypeError, ValueError) as error:
    raise ValueError(
      f"cannot read a private key from {path}: {error}"
    ) from error
  if not isinstance(key, ec.EllipticCurvePrivateKey) or not isinstance(
    key.curve, ec.SECP256R1
  ):
    raise ValueError(f"{path} does not hold a P-256 key")
  return key


def signing_hook(signer: RequestSigner):
  """Return an httpx request event hook that signs what httpx will send.

  Install it after the Content-Digest hook so the signature is taken over
  the headers going on the wire. The digest is covered as it stands rather
  than recomputed, so a negative test that sends a deliberately invalid
  digest still sends a signature that covers the message it sent.

  Args:
    signer: The signer whose key the requests are signed with.

  Returns:
    A callable httpx can install as a `request` event hook.

  """

  def hook(request: httpx.Request) -> None:
    if request.extensions.get(SKIP_SIGNING):
      return
    body = request.read()
    for name, value in signer.sign(
      request.method, str(request.url), dict(request.headers), body or None
    ).items():
      request.headers[name] = value

  return hook
