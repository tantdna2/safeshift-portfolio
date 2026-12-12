"""CPU-only checks for Studio, synthetic fixtures and local review flow."""

from copy import deepcopy
from hashlib import sha256
import http.client
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from safeshift.evaluation import ct3_audit as audit
from safeshift.evaluation import ct3_ui as ui
from safeshift.evaluation.ct3_ui_server import CT3UIServer


class StudioSmoke(unittest.TestCase):
    def test_all_presets_and_resealed_tamper(self):
        for preset, cases, capacity in (("v11", 4, "WITHIN_CAPACITY"),
                                        ("v1", 1, "WITHIN_CAPACITY"),
                                        ("overload", 1, "OVERLOAD")):
            with self.subTest(preset=preset):
                session = ui.CT3UISession(preset=preset, runtime_mode=ui.OFFLINE)
                state = session.verify()
                self.assertEqual((state["status"], state["verified_cases_n"]), ("VERIFIED", cases))
                self.assertEqual(state["data_mode"], ui.DEMO)
                self.assertEqual(state["workload"]["capacity_status"], capacity)
                self.assertFalse(state["allow_write"])
                queue = deepcopy(ui.build_preset(preset))
                queue["policy"] = "altered_policy"
                del queue["export_sha256"]
                queue["export_sha256"] = sha256(audit.canonical_bytes(queue)).hexdigest()
                with self.assertRaisesRegex(audit.AuditError, "UNTRUSTED_OR_UNPINNED_SEAL"):
                    audit.EvidenceIntegrityGate().verify(queue)

    def test_http_review_chain_and_offline_export(self):
        with TemporaryDirectory() as directory, patch.object(ui, "mkdtemp", return_value=directory):
            session = ui.CT3UISession()
            with CT3UIServer(session, port=0) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                try:
                    self.exercise_server(server, Path(directory))
                finally:
                    server.shutdown()
                    thread.join()

    def exercise_server(self, server, directory):
        def request(method, route, body=None, headers=None):
            connection = http.client.HTTPConnection(server.authority, timeout=3)
            try:
                connection.request(method, route, body, headers or {})
                response = connection.getresponse()
                return response.status, response.read(), dict(response.getheaders())
            finally:
                connection.close()

        status, html, headers = request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"SafeShift Studio", html)
        self.assertIn("default-src 'none'", headers["Content-Security-Policy"])
        self.assertIn(b'<script id="ct3-ui-app">', html)
        status, payload, _ = request("GET", "/api/state")
        self.assertEqual(status, 200)
        state = json.loads(payload)
        audit_id = state["cases"][0]["audit_case_id"]
        decision = json.dumps({"audit_case_id": audit_id, "reviewer_code": "demo-reviewer",
                               "policy_or_rubric_version": "demo-v1", "reason_code": "demo",
                               "reviewer_decision": "INSUFFICIENT_EVIDENCE",
                               "timestamp_utc": "2026-01-01T08:00:00Z"})
        headers = {"Origin": "http://" + server.authority, "Content-Type": "application/json"}
        status, _, _ = request("POST", "/api/append-decision", decision, headers)
        self.assertEqual(status, 403)
        headers["X-SafeShift-CSRF"] = server.csrf_token
        status, response, _ = request("POST", "/api/append-decision", decision, headers)
        self.assertEqual(status, 201)
        self.assertEqual(json.loads(response)["event"]["sequence"], 1)
        status, response, _ = request("POST", "/api/verify", "{}", headers)
        state = json.loads(response)
        self.assertEqual((status, state["review_events_n"]), (200, 1))
        self.assertEqual(state["chain_head_anchoring"], audit.ANCHORED)
        status, response, _ = request("POST", "/api/export-bundle", "{}", headers)
        self.assertEqual(status, 201)
        bundle = directory / json.loads(response)["bundle"]
        report = json.loads((bundle / "report.json").read_bytes())
        self.assertEqual(report["runtime_mode"], ui.OFFLINE)
        self.assertFalse(report["allow_write"])
        self.assertTrue((bundle / "ui_bundle.html").is_file())
        (directory / "review.jsonl").write_bytes(b"")
        status, response, _ = request("POST", "/api/verify", "{}", headers)
        self.assertEqual((status, json.loads(response)["status"]), (200, "INTEGRITY_HALT"))

    def test_public_launcher_exports_html_and_rejects_file_queue(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "offline.html"
            command = [sys.executable, "-B", "-m", "scripts.run_ct3_ui"]
            subprocess.run([*command, "export-bundle", "--output", str(output)], check=True)
            self.assertIn("SafeShift Studio", output.read_text(encoding="utf-8"))
            result = subprocess.run([*command, "serve", "--queue", "unused.json"], capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn(b"unrecognized arguments", result.stderr)
