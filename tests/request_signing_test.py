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

"""Unit tests for the RFC 9421 request signer.

The signature is verified here with the public key alone, so these tests say
what the wire bytes are rather than what our own code thinks of them. The
coverage rule is the one signatures.md states for verification: a signature
that omits a required component while the element is present does not cover
the message, so the signer has to include exactly those components.
"""

import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric import utils as asym_utils
from framework import request_signing
from framework.content_digest import add_content_digest
import httpx


_KEY = ec.generate_private_key(ec.SECP256R1())


def _signer(**kwargs) -> request_signing.RequestSigner:
  return request_signing.RequestSigner(
    private_key=_KEY, profile_url="https://agent.example/p.json", **kwargs
  )


def _covered(signature_input: str) -> list[str]:
  """Return the component identifiers one Signature-Input line covers."""
  inner = signature_input.split("(", 1)[1].split(")", 1)[0]
  return [part.strip('"') for part in inner.split()]


def _verify(signature_input: str, signature: str, base: bytes) -> bool:
  """Verify the raw r||s signature over `base` with the public key."""
  del signature_input
  raw = base64.b64decode(_sf_byte_sequence(signature))
  if len(raw) != 64:
    return False
  r = int.from_bytes(raw[:32], "big")
  s = int.from_bytes(raw[32:], "big")
  der = asym_utils.encode_dss_signature(r, s)
  try:
    _KEY.public_key().verify(der, base, ec.ECDSA(hashes.SHA256()))
  except Exception:  # noqa: BLE001 - any failure is a failed verification
    return False
  return True


def _sf_byte_sequence(value: str) -> str:
  """Unwrap a Structured Fields byte sequence, sig1=:BASE64:."""
  return value.split("=:", 1)[1].rstrip(":")


def _base_line(signer: request_signing.RequestSigner, component: str) -> str:
  """Return the value the last signature base gave one component."""
  prefix = f'"{component}": '
  for line in signer.last_signature_base.decode().split("\n"):
    if line.startswith(prefix):
      return line[len(prefix) :]
  raise AssertionError(
    f"{component} is not covered by:\n{signer.last_signature_base.decode()}"
  )


def _send(signer, method="POST", url="http://store.example/c", **kwargs):
  """Send one request through the hooks and return it as httpx built it.

  The digest hook runs first, as it does in the suite, so the signature is
  taken over the headers httpx is about to put on the wire rather than over
  a set this test assembled.
  """
  sent = []

  def handler(request: httpx.Request) -> httpx.Response:
    sent.append(request)
    return httpx.Response(200, json={})

  hooks = [add_content_digest]
  if signer is not None:
    hooks.append(request_signing.signing_hook(signer))
  with httpx.Client(
    transport=httpx.MockTransport(handler), event_hooks={"request": hooks}
  ) as client:
    client.request(method, url, **kwargs)
  return sent[0]


def _verify_as_a_verifier_would(request: httpx.Request) -> None:
  """Rebuild the signature base from the request and verify over that.

  This is what a verifier actually does: it never sees the string the signer
  built, only the message on the wire and the `Signature-Input` line. A
  check that verifies over `signer.last_signature_base` passes however that
  base was assembled, so it cannot catch a base built from the wrong method,
  authority, path, query or header value, or one whose lines are in an order
  the component list does not name.

  Raises:
    AssertionError: The labels disagree.
    InvalidSignature: The signature does not verify over the rebuilt base.

  """
  signature_input = request.headers["signature-input"]
  signature = request.headers["signature"]
  input_label, params = signature_input.split("=", 1)
  signature_label, encoded = signature.split("=:", 1)
  if input_label != signature_label:
    raise AssertionError(
      f"Signature-Input is labelled {input_label!r} and Signature "
      f"{signature_label!r}, so a verifier pairs neither with the other"
    )
  inner = params.split("(", 1)[1].split(")", 1)[0]
  components = [part.strip('"') for part in inner.split()]
  url = request.url

  # The coverage gate of signatures.md, restated from the request rather
  # than from the signer. Without this a signature that simply left a
  # component out would verify, because the base is rebuilt from the list
  # the signer published: dropping the query from the signed URL would
  # produce a self consistent signature that attests to nothing about it.
  required = ["@method", "@authority", "@path"]
  if url.query:
    required.append("@query")
  if request.read():
    required.extend(["content-digest", "content-type"])
  for name in (
    "idempotency-key",
    "ucp-agent",
    "webhook-id",
    "webhook-timestamp",
    "signature-agent",
  ):
    if name in request.headers:
      required.append(name)
  missing = [name for name in required if name not in components]
  if missing:
    raise AssertionError(
      f"the signature does not cover {missing}, so a verifier treats the "
      f"request as unsigned with coverage_insufficient: {components}"
    )
  lines = []
  for component in components:
    if component == "@method":
      value = request.method
    elif component == "@authority":
      value = request.headers["host"]
    elif component == "@path":
      value = url.raw_path.decode("ascii").split("?", 1)[0] or "/"
    elif component == "@query":
      value = "?" + url.query.decode("ascii")
    else:
      value = request.headers[component]
    lines.append(f'"{component}": {value}')
  lines.append(f'"@signature-params": {params}')
  base = "\n".join(lines).encode("utf-8")
  raw = base64.b64decode(encoded.rstrip(":"))
  der = asym_utils.encode_dss_signature(
    int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big")
  )
  _KEY.public_key().verify(der, base, ec.ECDSA(hashes.SHA256()))


class ComponentCoverageTest(unittest.TestCase):
  """The signer covers exactly the components the rule requires."""

  def test_a_bare_get_covers_the_three_mandatory_components(self):
    """Method, authority and path are always covered."""
    headers = {"ucp-agent": 'profile="https://agent.example/p.json"'}
    signed = _signer().sign("GET", "https://store.example/orders/o1", headers)
    self.assertEqual(
      _covered(signed["Signature-Input"]),
      ["@method", "@authority", "@path", "ucp-agent"],
      signed["Signature-Input"],
    )

  def test_a_query_string_is_covered_when_present(self):
    """`@query` joins the set only when the target carries one."""
    signed = _signer().sign("GET", "https://store.example/orders?limit=2", {})
    self.assertIn("@query", _covered(signed["Signature-Input"]))

  def test_a_body_brings_the_digest_and_the_type(self):
    """A request with a body covers content-digest and content-type."""
    headers = {"content-type": "application/json"}
    signed = _signer().sign(
      "POST", "https://store.example/c", headers, body=b'{"a":1}'
    )
    covered = _covered(signed["Signature-Input"])
    self.assertIn("content-digest", covered)
    self.assertIn("content-type", covered)
    self.assertIn("Content-Digest", signed)

  def test_an_idempotency_key_is_covered_when_present(self):
    """It is a header the rule names once it is on the message."""
    signed = _signer().sign(
      "POST",
      "https://store.example/c",
      {"idempotency-key": "k1", "content-type": "application/json"},
      body=b"{}",
    )
    self.assertIn("idempotency-key", _covered(signed["Signature-Input"]))

  def test_a_body_without_a_content_type_is_refused(self):
    """Rather than signing a set that does not cover the message.

    A body makes content-type a required component, so a caller that omits
    the header is asking for a signature a verifier will treat as not
    covering the message. Saying so is better than sending it.
    """
    with self.assertRaises(ValueError) as caught:
      _signer().sign("POST", "https://store.example/c", {}, body=b"{}")
    self.assertIn("content-type", str(caught.exception))

  def test_the_webhook_headers_are_covered_when_present(self):
    """signatures.md requires both once the delivery carries them.

    The suite never sends a webhook delivery, so this is about the signer
    being a correct signer rather than about a test that exists today. A
    verifier runs one coverage gate for every request it receives, and a
    signature that leaves a header it carries uncovered is treated as
    unsigned with coverage_insufficient.
    """
    signed = _signer().sign(
      "POST",
      "https://agent.example/webhooks/order",
      {
        "webhook-id": "evt_1",
        "webhook-timestamp": "1738617600",
        "content-type": "application/json",
      },
      body=b"{}",
    )
    covered = _covered(signed["Signature-Input"])
    self.assertIn("webhook-id", covered)
    self.assertIn("webhook-timestamp", covered)

  def test_the_full_required_set_is_covered(self):
    """Every row of the Required column, on one message that carries all.

    The list is the verifier coverage gate of signatures.md, which is the
    set a verifier refuses a signature for not covering.
    """
    signed = _signer().sign(
      "POST",
      "https://store.example/checkout-sessions?expand=order",
      {
        "content-type": "application/json",
        "idempotency-key": "k1",
        "ucp-agent": 'profile="https://agent.example/p.json"',
        "signature-agent": '"https://agent.example"',
        "webhook-id": "evt_1",
        "webhook-timestamp": "1738617600",
      },
      body=b"{}",
    )
    self.assertEqual(
      sorted(_covered(signed["Signature-Input"])),
      sorted(
        [
          "@method",
          "@authority",
          "@path",
          "@query",
          "content-digest",
          "content-type",
          "idempotency-key",
          "ucp-agent",
          "signature-agent",
          "webhook-id",
          "webhook-timestamp",
        ]
      ),
    )

  def test_nothing_absent_is_covered(self):
    """A component for an element the message lacks is not claimed."""
    signed = _signer().sign("GET", "https://store.example/orders/o1", {})
    covered = _covered(signed["Signature-Input"])
    for absent in (
      "@query",
      "content-digest",
      "content-type",
      "idempotency-key",
      "ucp-agent",
      "webhook-id",
      "webhook-timestamp",
    ):
      self.assertNotIn(absent, covered, covered)


class SignatureBytesTest(unittest.TestCase):
  """The signature verifies against the public key, in the right encoding."""

  def test_the_signature_verifies_over_the_signature_base(self):
    """The bytes are a signature of the base this signer built.

    This says the signing step is sound, and nothing more: the base is the
    one the signer produced. Whether that base describes the message is
    SigningHookTest, which rebuilds it from the request.
    """
    headers = {"ucp-agent": 'profile="https://agent.example/p.json"'}
    signer = _signer()
    signed = signer.sign("GET", "https://store.example/orders/o1", headers)
    base = signer.last_signature_base
    self.assertTrue(
      _verify(signed["Signature-Input"], signed["Signature"], base),
      f"the signature does not verify over:\n{base.decode()}",
    )

  def test_the_signature_is_raw_r_s_and_not_der(self):
    """64 bytes, not an ASN.1 sequence.

    This is the defect issue #105 describes in another SDK: a DER signature
    is the right numbers in the wrong encoding, and a verifier reading
    RFC 9421 rejects it.
    """
    signed = _signer().sign("GET", "https://store.example/o", {})
    raw = base64.b64decode(_sf_byte_sequence(signed["Signature"]))
    self.assertEqual(len(raw), 64, f"{len(raw)} bytes, so not raw r||s")
    self.assertNotEqual(raw[0], 0x30, "starts with an ASN.1 SEQUENCE tag")

  def test_signature_params_carry_no_alg(self):
    """The algorithm comes from the key, not the message.

    signatures.md leaves `alg` out, and a verifier that trusts a message
    supplied algorithm would let a signer choose a weaker one.
    """
    signed = _signer().sign("GET", "https://store.example/o", {})
    self.assertNotIn("alg=", signed["Signature-Input"])

  def test_the_keyid_is_the_jwk_thumbprint(self):
    """So a verifier can select the key the profile published.

    The thumbprint is recomputed here from the published JWK, not read back
    off the signer: comparing the signer to itself would pass whatever it
    put in the keyid.
    """
    signer = _signer()
    signed = signer.sign("GET", "https://store.example/o", {})
    jwk = signer.public_jwk()
    canonical = json.dumps(
      {m: jwk[m] for m in ("crv", "kty", "x", "y")}, separators=(",", ":")
    )
    expected = (
      base64.urlsafe_b64encode(
        hashlib.sha256(canonical.encode("utf-8")).digest()
      )
      .decode("ascii")
      .rstrip("=")
    )
    self.assertIn(f'keyid="{expected}"', signed["Signature-Input"])
    self.assertEqual(jwk["kid"], expected)

  def test_the_base_ends_with_the_signature_params_line(self):
    """RFC 9421 puts it last, and a verifier rebuilds the base expecting it.

    Read off the base itself rather than compared with what the signer
    believes: a check that signs and verifies the same bytes passes however
    the base is built.
    """
    signer = _signer()
    signed = signer.sign("GET", "https://store.example/o", {})
    lines = signer.last_signature_base.decode().split("\n")
    self.assertEqual(len(lines), 4, lines)
    self.assertEqual(lines[0], '"@method": GET')
    self.assertEqual(lines[1], '"@authority": store.example')
    self.assertEqual(lines[2], '"@path": /o')
    params = signed["Signature-Input"].split("=", 1)[1]
    self.assertEqual(lines[3], f'"@signature-params": {params}')

  def test_a_tampered_base_does_not_verify(self):
    """The kill test for the verification helper itself."""
    signer = _signer()
    signed = signer.sign("GET", "https://store.example/o", {})
    self.assertFalse(
      _verify(signed["Signature-Input"], signed["Signature"], b"not the base")
    )


class PublishedKeyTest(unittest.TestCase):
  """The public half is publishable as a JWK the reference can read."""

  def test_the_jwk_is_a_p256_public_key(self):
    """EC, P-256, with x and y and no private member."""
    jwk = _signer().public_jwk()
    self.assertEqual(jwk["kty"], "EC")
    self.assertEqual(jwk["crv"], "P-256")
    for member in ("x", "y", "kid"):
      self.assertIn(member, jwk)
    self.assertNotIn("d", jwk, "the private scalar must never be published")

  def test_the_jwk_round_trips_through_json(self):
    """It is served over HTTP, so it has to be plain JSON."""
    jwk = _signer().public_jwk()
    self.assertEqual(json.loads(json.dumps(jwk)), jwk)


class AuthorityTest(unittest.TestCase):
  """`@authority` is the normalised authority, not the raw netloc.

  RFC 9421 derives it from the target URI with the host lowercased and the
  port left out when it is the default for the scheme. A verifier rebuilds
  the base from its own Host header, which arrives normalised, so a signer
  that copies the netloc verbatim signs a different string than the verifier
  checks and every signature fails.
  """

  def test_a_default_port_is_left_out(self):
    """443 on https is the default, so it is not in the authority."""
    signer = _signer()
    signer.sign("GET", "https://store.example:443/o", {})
    self.assertEqual(_base_line(signer, "@authority"), "store.example")

  def test_the_other_scheme_default_is_left_out_too(self):
    """80 on http, so the rule is not hard coded to one scheme."""
    signer = _signer()
    signer.sign("GET", "http://store.example:80/o", {})
    self.assertEqual(_base_line(signer, "@authority"), "store.example")

  def test_a_port_that_is_not_the_default_is_kept(self):
    """The local reference answers on 8182, which has to be covered."""
    signer = _signer()
    signer.sign("GET", "http://localhost:8182/o", {})
    self.assertEqual(_base_line(signer, "@authority"), "localhost:8182")

  def test_the_host_is_lowercased(self):
    """A verifier reading its Host header sees the lowercase form."""
    signer = _signer()
    signer.sign("GET", "https://Store.EXAMPLE/o", {})
    self.assertEqual(_base_line(signer, "@authority"), "store.example")


class SigningHookTest(unittest.TestCase):
  """The httpx hook signs the message httpx is about to send.

  These go through a real client rather than calling `sign` with a
  hand-built dict, because the headers that end up on the wire are httpx's
  and the digest hook's, not the caller's.
  """

  def test_a_request_comes_out_signed(self):
    """Both headers are set, and a verifier can check the message.

    The base is rebuilt from the request rather than read off the signer,
    so this says the signature covers what was sent.
    """
    signer = _signer()
    request = _send(signer, json={"a": 1})
    self.assertIn("signature", request.headers)
    self.assertIn("signature-input", request.headers)
    _verify_as_a_verifier_would(request)

  def test_a_verifier_can_check_every_shape_the_suite_sends(self):
    """One rebuild per message shape, including ones no test sends today.

    `@query` and an IPv6 authority are exercised by no test in the suite, so
    without this they are covered by nothing at all.
    """
    signer = _signer()
    cases = (
      ("GET", "http://store.example/orders/o1", {}),
      ("GET", "http://store.example/", {}),
      ("GET", "http://store.example", {}),
      ("GET", "http://store.example/orders?limit=2&cursor=a%20b", {}),
      ("POST", "http://store.example/c?expand=order", {"json": {"a": 1}}),
      ("POST", "http://[::1]:8182/c", {"json": {"a": 1}}),
      ("GET", "http://[::1]/orders?x=1", {}),
      ("POST", "https://store.example:443/c", {"json": {"a": 1}}),
      (
        "POST",
        "http://store.example/c",
        {
          "json": {"a": 1},
          "headers": {
            "UCP-Agent": 'profile="https://agent.example/p.json"',
            "idempotency-key": "k1",
            "webhook-id": "evt_1",
            "webhook-timestamp": "1738617600",
          },
        },
      ),
    )
    for method, url, kwargs in cases:
      with self.subTest(method=method, url=url):
        request = _send(signer, method=method, url=url, **kwargs)
        _verify_as_a_verifier_would(request)

  def test_created_is_the_time_the_request_was_signed(self):
    """A fixed or absent `created` tells a verifier nothing about freshness.

    RFC 9421 leaves enforcement to the application and UCP does not mandate
    it, so this is not a refusal anyone owes us. It is still the difference
    between a parameter that means something and one that does not.
    """
    before = int(time.time())
    request = _send(_signer(), json={"a": 1})
    after = int(time.time())
    created = int(
      re.search(r"created=(\d+)", request.headers["signature-input"]).group(1)
    )
    self.assertGreaterEqual(created, before)
    self.assertLessEqual(created, after)

  def test_the_rebuild_rejects_a_signature_that_covers_too_little(self):
    """The kill test for the coverage gate in the rebuild helper."""
    signer = _signer()
    request = _send(signer, method="GET", url="http://store.example/o?x=1")
    stripped = request.headers["signature-input"].replace(' "@query"', "", 1)
    request.headers["signature-input"] = stripped
    with self.assertRaises(AssertionError) as caught:
      _verify_as_a_verifier_would(request)
    self.assertIn("@query", str(caught.exception))

  def test_the_rebuild_rejects_a_tampered_message(self):
    """The kill test for the rebuild itself.

    If it passed whatever it was given, every case above would be vacuous.
    """
    signer = _signer()
    request = _send(signer, json={"a": 1})
    request.headers["content-digest"] = request_signing.content_digest(
      b'{"a": 2}'
    )
    with self.assertRaises(InvalidSignature):
      _verify_as_a_verifier_would(request)

  def test_the_rebuild_rejects_mismatched_labels(self):
    """The other way the rebuild could pass without checking anything."""
    signer = _signer()
    request = _send(signer, json={"a": 1})
    request.headers["signature"] = request.headers["signature"].replace(
      "sig1=", "sig2=", 1
    )
    with self.assertRaises(AssertionError):
      _verify_as_a_verifier_would(request)

  def test_the_covered_digest_is_the_one_on_the_wire(self):
    """What the signature covers is what the server will read."""
    signer = _signer()
    request = _send(signer, json={"a": 1})
    self.assertEqual(
      _base_line(signer, "content-digest"), request.headers["content-digest"]
    )

  def test_a_deliberately_wrong_digest_is_signed_as_it_stands(self):
    """A negative test sends a bad digest, and it must still be covered.

    `add_content_digest` leaves an explicit header alone so a test can send
    an invalid digest. If the signer recomputed one from the body instead of
    covering the header, the signature would cover a message the server
    never received, and the server would answer digest_mismatch or
    signature_invalid depending on the order it checks, which is not the
    refusal the test is asserting.
    """
    wrong = "sha-256=:" + base64.b64encode(b"n" * 32).decode() + ":"
    signer = _signer()
    request = _send(signer, json={"a": 1}, headers={"Content-Digest": wrong})
    self.assertEqual(request.headers["content-digest"], wrong)
    self.assertEqual(_base_line(signer, "content-digest"), wrong)

  def test_the_covered_authority_is_the_host_header(self):
    """The verifier rebuilds `@authority` from Host, so they must agree."""
    signer = _signer()
    request = _send(signer, url="http://store.example:8182/c", json={"a": 1})
    self.assertEqual(_base_line(signer, "@authority"), request.headers["host"])

  def test_the_opt_out_leaves_a_request_unsigned(self):
    """So a test can show what a business does with no credential.

    The opt-out is an httpx extension rather than a header, because a magic
    header would travel to the server and be covered by nothing.
    """
    signer = _signer()
    request = _send(
      signer,
      json={"a": 1},
      extensions={request_signing.SKIP_SIGNING: True},
    )
    self.assertNotIn("signature", request.headers)
    self.assertNotIn("signature-input", request.headers)
    self.assertIn("content-digest", request.headers)

  def test_a_get_is_signed_with_no_body_components(self):
    """A bodiless request covers neither the digest nor the type."""
    signer = _signer()
    request = _send(signer, method="GET", url="http://store.example/o")
    self.assertIn("signature", request.headers)
    covered = _covered(request.headers["signature-input"])
    self.assertEqual(covered, ["@method", "@authority", "@path"])

  def test_the_headers_httpx_adds_are_covered(self):
    """`ucp-agent` is added by the caller and has to be in the set."""
    signer = _signer()
    request = _send(
      signer,
      json={"a": 1},
      headers={
        "UCP-Agent": 'profile="https://agent.example/p.json"',
        "idempotency-key": "k1",
      },
    )
    covered = _covered(request.headers["signature-input"])
    self.assertEqual(
      covered,
      [
        "@method",
        "@authority",
        "@path",
        "content-digest",
        "content-type",
        "idempotency-key",
        "ucp-agent",
      ],
    )


class PrivateKeyFileTest(unittest.TestCase):
  """A key can be read from a PEM file, so a run can reuse a credential."""

  def test_a_pem_round_trips_to_the_same_key(self):
    """The key read back signs with the keyid the file's key has."""
    pem = _KEY.private_bytes(
      encoding=serialization.Encoding.PEM,
      format=serialization.PrivateFormat.PKCS8,
      encryption_algorithm=serialization.NoEncryption(),
    )
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / "agent.pem"
      path.write_bytes(pem)
      loaded = request_signing.load_private_key(path)
    self.assertEqual(
      request_signing.RequestSigner(loaded, "https://a.example/p").key_id,
      _signer().key_id,
    )

  def test_a_key_that_is_not_p256_is_refused(self):
    """The signer is P-256 only, and says so rather than signing."""
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / "p384.pem"
      path.write_bytes(
        ec.generate_private_key(ec.SECP384R1()).private_bytes(
          encoding=serialization.Encoding.PEM,
          format=serialization.PrivateFormat.PKCS8,
          encryption_algorithm=serialization.NoEncryption(),
        )
      )
      with self.assertRaises(ValueError) as caught:
        request_signing.load_private_key(path)
    self.assertIn("P-256", str(caught.exception))

  def test_a_file_that_is_not_a_key_is_refused_by_name(self):
    """The message names the path, because the flag is the likely mistake."""
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / "notes.txt"
      path.write_text("not a key", encoding="utf-8")
      with self.assertRaises(ValueError) as caught:
        request_signing.load_private_key(path)
    self.assertIn("notes.txt", str(caught.exception))


class DefaultKeyTest(unittest.TestCase):
  """The key a run signs with when no key file is given.

  It is the same key in every run, and that is the whole point. A verifier
  caches the keys it resolved from a profile URL, and the reference holds
  them for five minutes. A key generated per run would be published at the
  same profile URL as the last one, the verifier would keep serving itself
  the cached profile, and every request in a second run inside that window
  would be refused with key_not_found: measured here as 82 of 95 tests
  failing, 79 of them with that code, which reads as a broken suite rather
  than a stale cache.
  """

  def _default_value_in_a_new_process(self) -> str:
    """Return the default key's scalar as a fresh interpreter sees it."""
    result = subprocess.run(
      [
        sys.executable,
        "-c",
        "from framework import request_signing as r;"
        "print(r.default_key().private_numbers().private_value)",
      ],
      cwd=Path(__file__).resolve().parent.parent,
      capture_output=True,
      text=True,
      check=True,
    )
    return result.stdout.strip()

  def test_the_default_key_is_the_same_in_a_new_process(self):
    """Two interpreters derive one key, so a cached profile stays right.

    Run in subprocesses on purpose: a value memoised in this process would
    look stable however it was produced, and what has to be stable is the
    key a later run publishes.
    """
    self.assertEqual(
      self._default_value_in_a_new_process(),
      self._default_value_in_a_new_process(),
    )

  def test_a_generated_key_is_not_the_default_one(self):
    """The kill test for the one above: generate_key is still random."""
    self.assertNotEqual(
      request_signing.generate_key().private_numbers().private_value,
      request_signing.default_key().private_numbers().private_value,
    )

  def test_the_default_key_signs_and_verifies(self):
    """It is a usable P-256 key, not just a reproducible number."""
    key = request_signing.default_key()
    signer = request_signing.RequestSigner(key, "https://a.example/p.json")
    signed = signer.sign("GET", "https://store.example/o", {})
    raw = base64.b64decode(_sf_byte_sequence(signed["Signature"]))
    der = asym_utils.encode_dss_signature(
      int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big")
    )
    key.public_key().verify(
      der, signer.last_signature_base, ec.ECDSA(hashes.SHA256())
    )

  def test_the_default_key_is_in_range_for_the_curve(self):
    """A scalar has to be below the group order, and not zero."""
    value = request_signing.default_key().private_numbers().private_value
    self.assertGreater(value, 0)
    self.assertLess(value, ec.SECP256R1().group_order)


if __name__ == "__main__":
  unittest.main()


class FixedWidthEncodingTest(unittest.TestCase):
  """Both halves of the signature, and both coordinates, are 32 bytes.

  ECDSA is randomised, so signing a message twice gives different r and s and a
  test cannot search for a short coordinate repeatably. These build the inputs
  from chosen integers instead, which is what makes the case deterministic. The
  defect class is conformance#105's: a signer and its own verifier agreeing on
  an encoding no third party reads.
  """

  def test_a_short_r_is_left_padded_to_32_bytes(self):
    """An r of 1 encodes as 31 zero bytes and a 1, not as a single byte."""
    der = asym_utils.encode_dss_signature(1, 2**255 - 19)
    raw = request_signing.raw_signature(der)
    self.assertEqual(len(raw), 64, raw.hex())
    self.assertEqual(raw[:32], b"\x00" * 31 + b"\x01")

  def test_a_short_s_is_left_padded_to_32_bytes(self):
    """An s of 1 is padded the same way, in the second half."""
    der = asym_utils.encode_dss_signature(2**255 - 19, 1)
    raw = request_signing.raw_signature(der)
    self.assertEqual(len(raw), 64, raw.hex())
    self.assertEqual(raw[32:], b"\x00" * 31 + b"\x01")

  def test_both_halves_round_trip_whatever_their_width(self):
    """Both halves read back as the integers that went in.

    An unpadded encoding still round-trips through code that knows the widths
    it wrote, which is why the width is asserted above and the values here.
    """
    for r, s in (
      (1, 1),
      (255, 2**248),
      (2**255 - 19, 7),
      (0x00FF << 240, 0x01),
    ):
      with self.subTest(r=r, s=s):
        raw = request_signing.raw_signature(
          asym_utils.encode_dss_signature(r, s)
        )
        self.assertEqual(len(raw), 64)
        self.assertEqual(int.from_bytes(raw[:32], "big"), r)
        self.assertEqual(int.from_bytes(raw[32:], "big"), s)

  def test_a_short_coordinate_is_left_padded(self):
    """A 31 byte x would change the thumbprint, so the keyid would not match."""

    def decoded(value: int) -> bytes:
      encoded = request_signing.coordinate_b64u(value)
      return base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))

    self.assertEqual(decoded(1), b"\x00" * 31 + b"\x01")
    for value in (1, 255, 2**248, 2**255 - 19):
      with self.subTest(value=value):
        raw = decoded(value)
        self.assertEqual(len(raw), 32, raw.hex())
        self.assertEqual(int.from_bytes(raw, "big"), value)

  def test_a_real_signature_is_always_64_bytes(self):
    """Exercise the live path over enough signatures to meet a short half."""
    signer = request_signing.RequestSigner(
      request_signing.default_key(), "https://agent.example/p.json"
    )
    for i in range(300):
      added = signer.sign("GET", f"https://store.example/carts?i={i}", {})
      value = added["Signature"].split("=:", 1)[1].rstrip(":")
      self.assertEqual(len(base64.b64decode(value)), 64, f"i={i}")
