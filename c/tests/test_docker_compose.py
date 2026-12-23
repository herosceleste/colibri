"""Check the rendered server configuration without a daemon or a model."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest


class ComposeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("docker") or subprocess.run(
                ["docker", "compose", "version"], capture_output=True).returncode:
            raise unittest.SkipTest("Docker Compose v2 required")

    def render(self, key):
        repo = Path(__file__).resolve().parents[2]
        return subprocess.run(
            ["docker", "compose", "-f", "docker/docker-compose.yml", "config", "--format", "json"],
            cwd=repo, capture_output=True, text=True,
            env=dict(os.environ, MODEL_DIR=str(repo), COLI_API_KEY=key, COLI_RAM="12"))

    def test_server_port_and_key(self):
        result = self.render("test-only-key")
        self.assertEqual(result.returncode, 0, result.stderr)
        service = json.loads(result.stdout)["services"]["colibri"]
        port, = service["ports"]
        self.assertEqual((port["host_ip"], str(port["published"])), ("127.0.0.1", "5000"))
        args = service["command"]
        self.assertEqual(args[args.index("--port") + 1], str(port["target"]))
        self.assertEqual(args[args.index("--ram") + 1], "12")
        self.assertEqual(service["environment"]["COLI_API_KEY"], "test-only-key")
        self.assertNotIn("test-only-key", " ".join(args))
        self.assertTrue(service["volumes"][0]["read_only"])

    def test_empty_key_stops_before_starting(self):
        result = self.render("")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("COLI_API_KEY", result.stderr)
