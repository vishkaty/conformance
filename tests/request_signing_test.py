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
import unittest

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric import utils as asym_utils
from framework import request_signing


_KEY = ec.generate_private_key(ec.SECP256R1())


def _signer(**kwargs) -> request_signing.RequestSigner:
  return request_signing.RequestSigner(
    private_key=_KEY, profile_url="https://agent.example/p.json", **kwargs
  )


def _covered(signature_input: str) -> list[str]:
  """The component identifiers a Signature-Input line covers, in order."""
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
    signed = _signer().sign(
      "GET", "https://store.example/orders?limit=2", {}
    )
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

  def test_nothing_absent_is_covered(self):
    """A component for an element the message lacks is not claimed."""
    signed = _signer().sign("GET", "https://store.example/orders/o1", {})
    covered = _covered(signed["Signature-Input"])
    for absent in ("@query", "content-digest", "content-type",
                   "idempotency-key", "ucp-agent"):
      self.assertNotIn(absent, covered, covered)


class SignatureBytesTest(unittest.TestCase):
  """The signature verifies against the public key, in the right encoding."""

  def test_the_signature_verifies_over_the_signature_base(self):
    """The bytes are a signature of the base this signer built."""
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
      _verify(
        signed["Signature-Input"], signed["Signature"], b"not the base"
      )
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


if __name__ == "__main__":
  unittest.main()
