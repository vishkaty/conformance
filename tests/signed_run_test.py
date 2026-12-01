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

"""Tests for turning request signing on, and for leaving it off.

Signing is off by default, and that default is the subject of half of these
tests: a business that verifies nothing has to see the traffic it saw
before, or this change is a behaviour change to every run rather than a new
option.
"""

import base64
import hashlib
import json
from pathlib import Path
import re
import socket
import tempfile
import unittest

from absl.testing import flagsaver
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from framework import request_signing
from common.payments.ap2_support import Ap2AgentProfileServer
from common.payments.terms_support import TermsAgentProfileServer
from framework.agent_profile_server import AgentProfileServer
from framework.base_test import (
  build_client,
  describe_request,
  BaseIntegrationTest,
  agent_profile_url,
  request_hooks,
  request_signer,
)
from framework.content_digest import add_content_digest
import httpx
import runner
from tests.remote_target_test import run_main


def _write_key(folder: str, key=None) -> Path:
  """Write an unencrypted PEM P-256 key and return its path."""
  key = key or ec.generate_private_key(ec.SECP256R1())
  path = Path(folder) / "agent.pem"
  path.write_bytes(
    key.private_bytes(
      encoding=serialization.Encoding.PEM,
      format=serialization.PrivateFormat.PKCS8,
      encryption_algorithm=serialization.NoEncryption(),
    )
  )
  return path


def _thumbprint(key) -> str:
  """Recompute RFC 7638 for a key, independently of the signer."""
  numbers = key.public_key().public_numbers()

  def b64u(value: int) -> str:
    return (
      base64.urlsafe_b64encode(value.to_bytes(32, "big"))
      .decode("ascii")
      .rstrip("=")
    )

  canonical = json.dumps(
    {
      "crv": "P-256",
      "kty": "EC",
      "x": b64u(numbers.x),
      "y": b64u(numbers.y),
    },
    separators=(",", ":"),
  )
  return (
    base64.urlsafe_b64encode(hashlib.sha256(canonical.encode()).digest())
    .decode("ascii")
    .rstrip("=")
  )


# The keyid of the standing test key, as a literal. Changing the label the
# key is derived from changes this, and has to be a deliberate act: a
# business holding a cached agent profile keeps checking requests against
# the previous key until its cache expires, so every run inside that window
# is refused with key_not_found.
_STANDING_KEY_ID = "0rZis2j75MPJUIAPWij6vCDaDtv4l4oV4XCM14WXUF0"


class SignerSelectionTest(unittest.TestCase):
  """Whether the run holds a credential, and which one."""

  def test_the_standing_key_is_the_published_one(self):
    """Pinned, so the suite's identity cannot drift by accident."""
    self.assertEqual(
      _thumbprint(request_signing.default_key()), _STANDING_KEY_ID
    )

  def test_signing_is_off_by_default(self):
    """No flag, no signer, so no request carries a signature."""
    with flagsaver.flagsaver(sign_requests=False):
      self.assertIsNone(request_signer())

  def test_the_flag_turns_signing_on(self):
    """The signer resolves through the profile the UCP-Agent header names."""
    with flagsaver.flagsaver(sign_requests=True):
      signer = request_signer()
    self.assertIsNotNone(signer)
    self.assertEqual(signer.profile_url, agent_profile_url())

  def test_one_signer_serves_the_whole_run(self):
    """A key per test would be refused.

    A verifier may cache the agent profile it fetched, and the reference
    holds it for five minutes, so the key the first request published is
    the key every later request is checked against.
    """
    with flagsaver.flagsaver(sign_requests=True):
      self.assertIs(request_signer(), request_signer())

  def test_a_pem_file_supplies_the_key(self):
    """So a run can present a credential a business already knows.

    The keyid is recomputed from the file's own key rather than read back
    off the signer, which would pass whatever the signer chose.
    """
    key = ec.generate_private_key(ec.SECP256R1())
    with tempfile.TemporaryDirectory() as folder:
      path = _write_key(folder, key)
      with flagsaver.flagsaver(sign_requests=True, signing_key=str(path)):
        signer = request_signer()
      self.assertEqual(signer.key_id, _thumbprint(key))

  def test_without_a_key_file_the_standing_test_key_is_used(self):
    """So two runs inside a verifier's cache window publish one key."""
    with flagsaver.flagsaver(sign_requests=True, signing_key=None):
      signer = request_signer()
    self.assertEqual(signer.key_id, _thumbprint(request_signing.default_key()))

  def test_a_profile_elsewhere_needs_a_key_of_your_own(self):
    """The standing key must not be published at a reachable address.

    It is derived from a label in this repository, so anyone holding the
    repository could sign as that agent for as long as the profile serves
    it. A local mock profile is nobody else's to reach.
    """
    with (
      flagsaver.flagsaver(
        sign_requests=True,
        signing_key=None,
        agent_profile_url="https://agent.example/profiles/agent.json",
      ),
      self.assertRaises(ValueError) as caught,
    ):
      request_signer()
    self.assertIn("--signing_key", str(caught.exception))
    self.assertIn("agent.example", str(caught.exception))

  def test_a_profile_elsewhere_is_fine_with_a_key_of_your_own(self):
    """The kill test for the gate: it refuses the key, not the address."""
    with tempfile.TemporaryDirectory() as folder:
      path = _write_key(folder)
      with flagsaver.flagsaver(
        sign_requests=True,
        signing_key=str(path),
        agent_profile_url="https://agent.example/profiles/agent.json",
      ):
        signer = request_signer()
    self.assertEqual(
      signer.profile_url, "https://agent.example/profiles/agent.json"
    )

  def test_a_key_file_that_is_not_a_key_is_reported_by_path(self):
    """A mistyped flag is the likely cause, so the path is in the message."""
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / "notes.txt"
      path.write_text("not a key", encoding="utf-8")
      with (
        flagsaver.flagsaver(sign_requests=True, signing_key=str(path)),
        self.assertRaises(ValueError) as caught,
      ):
        request_signer()
    self.assertIn("notes.txt", str(caught.exception))


class AgentServerArgumentsTest(unittest.TestCase):
  """The arguments every agent profile server in the suite is built from.

  Tested here rather than through setUp, which needs a server: the integration
  evidence that setUp uses these is the signed suite run against a reference
  that refuses an unsigned request.
  """

  class _Probe(BaseIntegrationTest):
    """Just enough of the base class to read the arguments off it."""

    conformance_config: dict = {}

    def __init__(self, signer):  # noqa: D107 - a stand-in, not a test case
      self.signer = signer
      self.conformance_config = {}

    def runTest(self):  # noqa: N802 - unittest spelling
      """Never run."""

  def test_the_signing_key_is_among_them_when_signing(self):
    """Or a custom profile is published without it, which is finding one."""
    signer = request_signing.RequestSigner(
      request_signing.default_key(), "https://agent.example/p.json"
    )
    kwargs = self._Probe(signer).agent_server_kwargs()
    self.assertEqual(kwargs["signing_jwk"], signer.public_jwk())
    self.assertIn("kid", kwargs["signing_jwk"])

  def test_there_is_no_key_when_signing_is_off(self):
    """So an unsigned run publishes the profile it always published."""
    kwargs = self._Probe(None).agent_server_kwargs()
    self.assertIsNone(kwargs["signing_jwk"])


class ClientHooksTest(unittest.TestCase):
  """What the suite's HTTP client does to an outgoing request."""

  def test_without_a_signer_the_client_is_what_it_was(self):
    """One hook, the digest, so an unsigned run is unchanged."""
    self.assertEqual(request_hooks(None), [add_content_digest])

  def test_with_a_signer_the_digest_still_runs_first(self):
    """The signature is taken over the headers going on the wire."""
    signer = request_signing.RequestSigner(
      request_signing.generate_key(), "https://agent.example/p.json"
    )
    hooks = request_hooks(signer)
    self.assertEqual(len(hooks), 2)
    self.assertIs(hooks[0], add_content_digest)

  def test_the_suite_own_hooks_run_last(self):
    """A hook the suite already had sees the request as it goes out.

    `--verbose_http` logs from a request hook of its own, so it has to run
    after the signature or it logs a request the business never saw. The
    unsigned list is the suite's own hooks behind the digest and nothing
    else.
    """
    signer = request_signing.RequestSigner(
      request_signing.generate_key(), "https://agent.example/p.json"
    )

    def note(request: httpx.Request) -> None:
      del request

    self.assertEqual(request_hooks(None, note), [add_content_digest, note])
    hooks = request_hooks(signer, note)
    self.assertEqual(len(hooks), 3)
    self.assertIs(hooks[0], add_content_digest)
    self.assertIs(hooks[-1], note)

  def test_the_built_client_runs_the_hooks_in_order(self):
    """Assert on what `build_client` returns, which is what setUp uses.

    `request_hooks` returning the right list is not the contract: a caller
    that spread those hooks into its own mapping could put the logger first,
    every unit test here would still pass, and a signed suite run would still
    be green, because the request is signed either way. The only symptom is a
    log showing an unsigned request. So the mapping is built in one function
    and this reads it.
    """
    signer = request_signing.RequestSigner(
      request_signing.generate_key(), "https://agent.example/p.json"
    )

    def note_request(request: httpx.Request) -> None:
      del request

    def note_response(response: httpx.Response) -> None:
      del response

    client = build_client(
      "https://store.example", signer, note_request, note_response
    )
    self.addCleanup(client.close)
    hooks = client.event_hooks["request"]
    self.assertEqual(len(hooks), 3, hooks)
    self.assertIs(hooks[0], add_content_digest)
    self.assertIs(hooks[-1], note_request)
    self.assertEqual(client.event_hooks["response"], [note_response])

    # and unsigned, the suite's own hook is still last and there is no signer
    plain = build_client(
      "https://store.example", None, note_request, note_response
    )
    self.addCleanup(plain.close)
    self.assertEqual(
      plain.event_hooks["request"], [add_content_digest, note_request]
    )

  def test_the_built_client_signs_before_the_suite_hook_runs(self):
    """Driven: run the built client's hooks over a real request, in order."""
    signer = request_signing.RequestSigner(
      request_signing.generate_key(), "https://agent.example/p.json"
    )
    seen: list[dict[str, str]] = []

    def note_request(request: httpx.Request) -> None:
      seen.append({k.lower(): v for k, v in request.headers.items()})

    def note_response(response: httpx.Response) -> None:
      del response

    client = build_client(
      "https://store.example", signer, note_request, note_response
    )
    self.addCleanup(client.close)
    request = httpx.Request(
      "POST", "https://store.example/carts", json={"a": 1}
    )
    for hook in client.event_hooks["request"]:
      hook(request)
    self.assertEqual(len(seen), 1)
    self.assertIn("signature", seen[0], sorted(seen[0]))
    self.assertIn("signature-input", seen[0])
    self.assertIn("content-digest", seen[0])

  def test_a_later_hook_sees_the_signature(self):
    """Driven, not inspected: the hooks run in order over a real request.

    The order is the whole claim, so this runs the list the client is built
    with and reads what the last hook received.
    """
    signer = request_signing.RequestSigner(
      request_signing.generate_key(), "https://agent.example/p.json"
    )
    seen: dict[str, str] = {}

    def note(request: httpx.Request) -> None:
      seen.update({k.lower(): v for k, v in request.headers.items()})

    request = httpx.Request(
      "POST",
      "https://store.example/checkout-sessions",
      json={"a": 1},
      headers={"ucp-agent": 'profile="https://agent.example/p.json"'},
    )
    for hook in request_hooks(signer, note):
      hook(request)

    self.assertIn("signature", seen, f"the logger saw {sorted(seen)}")
    self.assertIn("signature-input", seen)
    self.assertIn("content-digest", seen)
    covered = seen["signature-input"]
    self.assertIn('"content-digest"', covered)
    self.assertIn('"ucp-agent"', covered)

  def test_the_verbose_log_does_not_print_the_signature(self):
    """The suite's own renderer redacts the credential.

    This flag is what makes a signature appear in a log at all, so the
    redaction is pinned here rather than assumed from the header list.
    """
    signer = request_signing.RequestSigner(
      request_signing.generate_key(), "https://agent.example/p.json"
    )
    request = httpx.Request(
      "POST", "https://store.example/carts", json={"a": 1}
    )
    for hook in request_hooks(signer):
      hook(request)
    rendered = describe_request(request)
    self.assertNotIn(request.headers["signature"], rendered)
    self.assertIn("<redacted>", rendered)


class PublishedKeyTest(unittest.TestCase):
  """The agent profile carries the public key, named by release."""

  def test_the_member_is_signing_keys_before_the_rename(self):
    """`signing_keys` at 2026-04-08."""
    jwk = {"kty": "EC", "crv": "P-256", "x": "x", "y": "y", "kid": "k"}
    server = AgentProfileServer(
      port=0, webhook_port=8284, ucp_version="2026-04-08", signing_jwk=jwk
    )
    profile = server.render_profile()
    self.assertEqual(profile["signing_keys"], [jwk])
    self.assertNotIn("keys", profile)

  def test_the_member_is_keys_after_the_rename(self):
    """`keys` from 2026-08-25, which is ucp#566."""
    jwk = {"kty": "EC", "crv": "P-256", "x": "x", "y": "y", "kid": "k"}
    server = AgentProfileServer(
      port=0, webhook_port=8284, ucp_version="2026-08-25", signing_jwk=jwk
    )
    profile = server.render_profile()
    self.assertEqual(profile["keys"], [jwk])
    self.assertNotIn("signing_keys", profile)

  def test_an_unsigned_run_publishes_no_key_member(self):
    """The profile a business reads is the one it read before."""
    server = AgentProfileServer(port=0, webhook_port=8284)
    profile = server.render_profile()
    self.assertNotIn("signing_keys", profile)
    self.assertNotIn("keys", profile)

  def test_the_published_key_is_a_copy(self):
    """Rendering twice must not let a caller mutate the stored key."""
    jwk = {"kty": "EC", "crv": "P-256", "x": "x", "y": "y", "kid": "k"}
    server = AgentProfileServer(
      port=0, webhook_port=8284, ucp_version="2026-08-25", signing_jwk=jwk
    )
    server.render_profile()["keys"][0]["x"] = "tampered"
    self.assertEqual(server.render_profile()["keys"][0]["x"], "x")


class EveryProfilePathTest(unittest.TestCase):
  """Every profile the suite publishes carries the signing key.

  A test class that negotiates an extension serves its own profile on its
  own path and names that path in `UCP-Agent`. A business resolves the key
  from the URL in that header, so a profile without the key is refused with
  profile_malformed, or with key_not_found when the profile publishes some
  other key. Both were reproduced against the reference before this was
  fixed, which is why the check is over every path rather than the default.
  """

  _JWK = {
    "kty": "EC",
    "crv": "P-256",
    "x": "x",
    "y": "y",
    "kid": "the-signer-key",
  }

  def _kids(self, profile: dict) -> list:
    return [
      key.get("kid")
      for member in ("keys", "signing_keys")
      for key in profile.get(member, [])
      if isinstance(key, dict)
    ]

  def test_every_profile_path_publishes_the_signing_key(self):
    """Across both releases, because the member is named by release."""
    cases = (
      (AgentProfileServer, "render_profile"),
      (TermsAgentProfileServer, "render_profile"),
      (TermsAgentProfileServer, "render_terms_profile"),
      (Ap2AgentProfileServer, "render_profile"),
      (Ap2AgentProfileServer, "render_ap2_profile"),
    )
    for cls, renderer in cases:
      for release in ("2026-04-08", "2026-08-25"):
        with self.subTest(cls=cls.__name__, renderer=renderer, rel=release):
          server = cls(
            port=0,
            webhook_port=8284,
            ucp_version=release,
            signing_jwk=self._JWK,
          )
          kids = self._kids(getattr(server, renderer)())
          self.assertIn(self._JWK["kid"], kids, kids)

  def test_the_ap2_platform_key_is_kept_alongside_it(self):
    """The platform key is what the AP2 flow needs; it is not replaced."""
    server = Ap2AgentProfileServer(
      port=0,
      webhook_port=8284,
      ucp_version="2026-08-25",
      signing_jwk=self._JWK,
    )
    kids = self._kids(server.render_ap2_profile())
    self.assertIn(self._JWK["kid"], kids)
    self.assertIn(Ap2AgentProfileServer.AP2_PLATFORM_KEY["kid"], kids)

  def test_an_unsigned_run_publishes_no_key_on_any_path(self):
    """Signing off leaves every profile as it was."""
    for cls, renderer in (
      (TermsAgentProfileServer, "render_terms_profile"),
      (Ap2AgentProfileServer, "render_ap2_profile"),
    ):
      with self.subTest(cls=cls.__name__):
        server = cls(port=0, webhook_port=8284, ucp_version="2026-04-08")
        kids = self._kids(getattr(server, renderer)())
        self.assertNotIn(self._JWK["kid"], kids)

  def test_a_custom_profile_also_carries_the_webhook_address(self):
    """It renders through the base, so it gets that substitution too.

    This was wrong before the same fix: both custom profiles substituted
    the template themselves and kept localhost under --webhook_base_url.
    """
    server = TermsAgentProfileServer(
      port=0,
      webhook_port=8284,
      ucp_version="2026-04-08",
      webhook_base_url="https://hooks.example",
    )
    text = json.dumps(server.render_terms_profile())
    self.assertIn("https://hooks.example", text)
    self.assertNotIn("localhost:8284", text)


def _free_port() -> int:
  """Return a port nothing is listening on, for a server under test."""
  with socket.socket() as probe:
    probe.bind(("127.0.0.1", 0))
    return probe.getsockname()[1]


class ServedProfileTest(unittest.TestCase):
  """What a business actually receives when it fetches a profile.

  Over HTTP rather than through the render methods, because the headers are
  the route's and a profile served without them is a profile a conformant
  verifier may refuse to cache.
  """

  def test_every_profile_route_sends_a_shared_cache_directive(self):
    """overview.md Profile Requirements, Hosting rule 3.

    A published profile MUST carry Cache-Control with `public` and a
    max-age of at least 60 seconds, and MUST NOT be private, no-store or
    no-cache. It matters now that a business fetches this profile to
    resolve a signing key.
    """
    port = _free_port()
    server = Ap2AgentProfileServer(
      port=port, webhook_port=8284, ucp_version="2026-08-25"
    )
    server.start()
    self.addCleanup(server.stop)
    paths = (
      AgentProfileServer.PROFILE_PATH,
      AgentProfileServer.LEGACY_PROFILE_PATH,
      Ap2AgentProfileServer.AP2_PROFILE_PATH,
    )
    # The terms class serves its own profile on its own path, so the directive
    # has to be asserted there too: dropping it on that one route alone
    # survived every other test in this file.
    terms_port = _free_port()
    terms = TermsAgentProfileServer(
      port=terms_port, webhook_port=8284, ucp_version="2026-08-25"
    )
    terms.start()
    self.addCleanup(terms.stop)
    for path in (
      TermsAgentProfileServer.TERMS_PROFILE_PATH,
      AgentProfileServer.PROFILE_PATH,
    ):
      with self.subTest(server="terms", path=path):
        response = httpx.get(f"http://localhost:{terms_port}{path}", timeout=10)
        self.assertEqual(response.status_code, 200)
        directive = response.headers.get("cache-control", "")
        self.assertIn("public", directive)
        age = re.search(r"max-age=(\d+)", directive)
        self.assertIsNotNone(age, directive)
        self.assertGreaterEqual(int(age.group(1)), 60, directive)
    for path in paths:
      with self.subTest(path=path):
        response = httpx.get(f"http://localhost:{port}{path}", timeout=10)
        self.assertEqual(response.status_code, 200)
        directive = response.headers.get("cache-control", "")
        self.assertIn("public", directive)
        ages = re.findall(r"max-age=(\d+)", directive)
        self.assertTrue(ages, directive)
        self.assertGreaterEqual(int(ages[0]), 60, directive)
        for forbidden in ("private", "no-store", "no-cache"):
          self.assertNotIn(forbidden, directive)


class RunnerOptionsTest(unittest.TestCase):
  """The runner's options reach the tests, and default to off."""

  def test_the_runner_leaves_signing_off(self):
    """No flag on the command line, nothing turned on for the tests."""
    run = run_main(
      "--server_url=http://localhost:8182", names=("sign_requests",)
    )
    self.assertFalse(run["sign_requests"])

  def test_the_runner_forwards_the_signing_options(self):
    """Both the switch and the key reach the suite."""
    with tempfile.TemporaryDirectory() as folder:
      path = _write_key(folder)
      run = run_main(
        "--server_url=http://localhost:8182",
        "--sign_requests",
        f"--signing_key={path}",
        names=("sign_requests", "signing_key"),
      )
    self.assertTrue(run["sign_requests"])
    self.assertEqual(run["signing_key"], str(path))

  def test_a_signing_key_that_is_not_there_stops_the_run(self):
    """Rather than running every test unsigned against a strict business."""
    run = run_main(
      "--server_url=http://localhost:8182",
      "--sign_requests",
      "--signing_key=/nonexistent/agent.pem",
    )
    self.assertEqual(run["code"], 1)
    self.assertIn("--signing_key", run["output"])

  def test_a_signing_key_turns_signing_on(self):
    """A key that was given and then ignored would run unsigned.

    Which is the failure the missing-file check exists to stop, so the
    sibling path must not do it either.
    """
    with tempfile.TemporaryDirectory() as folder:
      path = _write_key(folder)
      run = run_main(
        "--server_url=http://localhost:8182",
        f"--signing_key={path}",
        names=("sign_requests", "signing_key"),
      )
    self.assertTrue(run["sign_requests"])
    self.assertEqual(run["signing_key"], str(path))

  def test_a_target_folder_can_turn_signing_on(self):
    """A target describes one business, including whether it wants a key."""
    with tempfile.TemporaryDirectory() as folder:
      Path(folder, runner.TARGET_FILE).write_text(
        json.dumps(
          {"server_url": "http://localhost:8182", "sign_requests": True}
        ),
        encoding="utf-8",
      )
      run = run_main(f"--target_dir={folder}", names=("sign_requests",))
    self.assertTrue(run["sign_requests"])

  def test_a_target_switch_that_is_not_a_boolean_is_refused(self):
    """Rather than being read as truthy and silently turning signing on.

    A string there is a mistake worth stopping on: "false" would otherwise
    turn signing on, which is the opposite of what it says.
    """
    with tempfile.TemporaryDirectory() as folder:
      Path(folder, runner.TARGET_FILE).write_text(
        json.dumps(
          {"server_url": "http://localhost:8182", "sign_requests": "yes"}
        ),
        encoding="utf-8",
      )
      with self.assertRaises(SystemExit) as caught:
        run_main(f"--target_dir={folder}")
      self.assertEqual(caught.exception.code, 2)
      with self.assertRaises(runner.TargetError) as refusal:
        runner.load_target(folder)
    self.assertIn("sign_requests", str(refusal.exception))

  def test_a_target_folder_can_carry_the_key(self):
    """A target describes one business, and the credential is part of it."""
    with tempfile.TemporaryDirectory() as folder:
      _write_key(folder)
      Path(folder, runner.TARGET_FILE).write_text(
        json.dumps(
          {"server_url": "http://localhost:8182", "signing_key": "agent.pem"}
        ),
        encoding="utf-8",
      )
      run = run_main(
        f"--target_dir={folder}", "--sign_requests", names=("signing_key",)
      )
    self.assertEqual(run["signing_key"], str(Path(folder, "agent.pem")))


if __name__ == "__main__":
  unittest.main()
