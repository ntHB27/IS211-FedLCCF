"""
Milestone 4 Test Suite: Local Simulation Orchestrator & Lifecycle Verification.

Verifies:
1. CLI Argument Parsing and Configuration Validation.
2. Pre-flight Environment and SQLite Partition Integrity Checks.
3. Windows Process Tree Management and Zombie Process Prevention via psutil.
4. Server Health Check Polling and Fast-Fail Startup Crash Detection.
5. Multi-Process Log Redirection (server.log, client_1..4.log, orchestrator.log).
6. Comprehensive Fault Tolerance (port collisions, client crashes, missing DBs, SIGINT).
7. End-to-End 1-round and 2-round Empirical Multi-Process Simulations.
"""

import argparse
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional
import unittest
from unittest.mock import MagicMock, patch
import urllib.error
import urllib.request

# Ensure workspace root is in sys.path
_CURRENT_DIR = Path(__file__).resolve().parent
_PROTOTYPE_DIR = _CURRENT_DIR.parent
_WORKSPACE_ROOT = _PROTOTYPE_DIR.parent
if str(_WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE_ROOT))

import psutil

from fedlccf_prototype.orchestrator.run_simulation import (
    LocalSimulationOrchestrator,
    _kill_process_tree,
    check_port_available,
    main,
    parse_args,
)

logging.basicConfig(level=logging.WARNING)


def _get_free_port() -> int:
    """Find an available ephemeral TCP port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestOrchestratorCLIAndConfig(unittest.TestCase):
    """Unit tests for CLI parsing, configuration, and pre-flight validation."""

    def test_default_cli_arguments(self) -> None:
        """Verify standard CLI defaults match project specifications."""
        args = parse_args([])
        self.assertEqual(args.rounds, 20)
        self.assertEqual(args.clients, 4)
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 8000)
        self.assertEqual(args.epochs, 5)
        self.assertEqual(args.mode, "full")

    def test_custom_cli_arguments(self) -> None:
        """Verify custom CLI flags are correctly parsed."""
        argv = [
            "--rounds", "2",
            "--clients", "2",
            "--port", "8888",
            "--epochs", "1",
            "--mode", "server-only",
            "--clean-logs",
            "--verbose",
        ]
        args = parse_args(argv)
        self.assertEqual(args.rounds, 2)
        self.assertEqual(args.clients, 2)
        self.assertEqual(args.port, 8888)
        self.assertEqual(args.epochs, 1)
        self.assertEqual(args.mode, "server-only")
        self.assertTrue(args.clean_logs)
        self.assertTrue(args.verbose)

    def test_preflight_success(self) -> None:
        """Verify pre-flight validation succeeds when client databases exist."""
        data_dir = _PROTOTYPE_DIR / "data"
        orc = LocalSimulationOrchestrator(
            rounds=1,
            clients=4,
            port=_get_free_port(),
            data_dir=data_dir,
            mode="dry-run",
        )
        self.assertTrue(orc.validate_preflight())

    def test_preflight_missing_db_raises(self) -> None:
        """Verify pre-flight validation raises FileNotFoundError on missing DB."""
        with tempfile.TemporaryDirectory() as td:
            orc = LocalSimulationOrchestrator(
                rounds=1,
                clients=4,
                port=_get_free_port(),
                data_dir=td,
                mode="dry-run",
            )
            with self.assertRaises(FileNotFoundError):
                orc.validate_preflight()

    def test_preflight_invalid_clients_or_rounds_raises(self) -> None:
        """Verify validate_preflight() raises ValueError for clients < 1 or rounds < 1."""
        # clients = 0
        orc_zero_clients = LocalSimulationOrchestrator(
            rounds=1,
            clients=0,
            port=_get_free_port(),
            mode="dry-run",
        )
        with self.assertRaises(ValueError) as ctx:
            orc_zero_clients.validate_preflight()
        self.assertIn("clients must be >= 1", str(ctx.exception))

        # clients = -1
        orc_neg_clients = LocalSimulationOrchestrator(
            rounds=1,
            clients=-1,
            port=_get_free_port(),
            mode="dry-run",
        )
        with self.assertRaises(ValueError) as ctx:
            orc_neg_clients.validate_preflight()
        self.assertIn("clients must be >= 1", str(ctx.exception))

        # rounds = 0
        orc_zero_rounds = LocalSimulationOrchestrator(
            rounds=0,
            clients=4,
            port=_get_free_port(),
            mode="dry-run",
        )
        with self.assertRaises(ValueError) as ctx:
            orc_zero_rounds.validate_preflight()
        self.assertIn("rounds must be >= 1", str(ctx.exception))

        # rounds = -5
        orc_neg_rounds = LocalSimulationOrchestrator(
            rounds=-5,
            clients=4,
            port=_get_free_port(),
            mode="dry-run",
        )
        with self.assertRaises(ValueError) as ctx:
            orc_neg_rounds.validate_preflight()
        self.assertIn("rounds must be >= 1", str(ctx.exception))

    def test_is_port_in_use_detection(self) -> None:
        """Verify check_port_available detects free vs bound ports."""
        port = _get_free_port()
        self.assertTrue(check_port_available(port, "127.0.0.1"))

        # Bind port and re-test
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", port))
        s.listen(1)
        try:
            self.assertFalse(check_port_available(port, "127.0.0.1"))
        finally:
            s.close()


class TestOrchestratorProcessLifecycle(unittest.TestCase):
    """Tests for Windows process tree termination and orphan prevention."""

    def test_kill_process_tree_terminates_descendants(self) -> None:
        """Empirically test that _kill_process_tree kills parent and grandchildren."""
        child_code = (
            "import subprocess, sys, time; "
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(100)']); "
            "print(f'GRANDCHILD_PID={p.pid}', flush=True); "
            "time.sleep(100)"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", child_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        grandchild_pid = None
        for _ in range(50):
            line = proc.stdout.readline()
            if "GRANDCHILD_PID=" in line:
                grandchild_pid = int(line.strip().split("=")[1])
                break
            time.sleep(0.05)

        self.assertIsNotNone(grandchild_pid)
        parent_pid = proc.pid

        try:
            # Execute tree kill
            _kill_process_tree(parent_pid)
            time.sleep(0.5)

            self.assertFalse(psutil.pid_exists(parent_pid))
            self.assertFalse(psutil.pid_exists(grandchild_pid))
        finally:
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
            proc.poll()

    def test_kill_process_tree_idempotency(self) -> None:
        """Verify _kill_process_tree handles non-existent or already-dead PIDs."""
        # Non-existent PID
        _kill_process_tree(999999)

        # Already exited process
        proc = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(0)"])
        proc.wait()
        _kill_process_tree(proc.pid)

    def test_stop_cleans_up_all_processes_and_ports(self) -> None:
        """Verify orchestrator.stop() terminates all subprocesses and frees ports."""
        port = _get_free_port()
        with tempfile.TemporaryDirectory() as td:
            orc = LocalSimulationOrchestrator(
                rounds=1,
                clients=1,
                port=port,
                log_dir=td,
                mode="server-only",
            )
            orc.validate_preflight()
            orc.start_server()
            orc.wait_for_server_healthy(timeout=10.0)

            server_pid = orc.server_process.pid
            self.assertTrue(psutil.pid_exists(server_pid))

            # Stop orchestrator
            orc.stop()
            time.sleep(0.5)

            # Assert server process dead
            self.assertFalse(psutil.pid_exists(server_pid))

            # Assert port is immediately available again
            self.assertTrue(check_port_available(port, "127.0.0.1"))


class TestOrchestratorHealthPolling(unittest.TestCase):
    """Tests for server health polling and fast-fail crash detection."""

    def test_wait_for_server_health_success(self) -> None:
        """Verify wait_for_server_healthy parses and returns healthy status dict."""
        orc = LocalSimulationOrchestrator(rounds=1, clients=1, port=_get_free_port(), mode="dry-run")
        try:
            with patch("urllib.request.urlopen") as mock_open:
                mock_resp = MagicMock()
                mock_resp.status = 200
                mock_resp.read.return_value = json.dumps({
                    "status": "healthy",
                    "current_round": 0,
                    "phase": 1,
                    "uptime_seconds": 2.5,
                }).encode("utf-8")
                mock_resp.__enter__.return_value = mock_resp
                mock_open.return_value = mock_resp

                health = orc.wait_for_server_healthy(timeout=2.0)
                self.assertEqual(health["status"], "healthy")
                self.assertEqual(health["phase"], 1)
        finally:
            orc.stop()

    def test_wait_for_server_health_fast_fail_on_crash(self) -> None:
        """Verify orchestrator fails immediately (<1.0s) if server crashes on boot."""
        port = _get_free_port()
        with tempfile.TemporaryDirectory() as td:
            orc = LocalSimulationOrchestrator(
                rounds=1,
                clients=1,
                port=port,
                log_dir=td,
                mode="server-only",
            )
            orc.validate_preflight()

            # Start dummy crashing server
            fake_log = open(Path(td) / "server.log", "w", encoding="utf-8")
            orc.log_files["server"] = fake_log
            orc.server_process = subprocess.Popen(
                [sys.executable, "-c", "import sys; sys.exit(42)"],
                stdout=fake_log,
                stderr=fake_log,
            )

            try:
                start_t = time.time()
                with self.assertRaises(RuntimeError):
                    orc.wait_for_server_healthy(timeout=15.0)
                elapsed = time.time() - start_t

                # Crucial assertion: Must fail fast (<1.0s), not hang for 15s timeout
                self.assertLess(elapsed, 1.0)
            finally:
                orc.stop()

    def test_wait_for_server_health_timeout(self) -> None:
        """Verify health polling raises TimeoutError when server does not respond."""
        port = _get_free_port()
        with tempfile.TemporaryDirectory() as td:
            orc = LocalSimulationOrchestrator(
                rounds=1,
                clients=1,
                port=port,
                log_dir=td,
                mode="server-only",
            )
            orc.validate_preflight()

            # Process that runs but doesn't bind to port
            fake_log = open(Path(td) / "server.log", "w", encoding="utf-8")
            orc.log_files["server"] = fake_log
            orc.server_process = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(5)"],
                stdout=fake_log,
                stderr=fake_log,
            )

            with self.assertRaises(TimeoutError):
                orc.wait_for_server_healthy(timeout=0.6)
            orc.stop()


class TestOrchestratorLogging(unittest.TestCase):
    """Tests for log directory creation, unbuffered capture, and file handle hygiene."""

    def test_log_directory_auto_creation(self) -> None:
        """Verify non-existent nested log directory is created automatically."""
        with tempfile.TemporaryDirectory() as td:
            nested_log = Path(td) / "a" / "b" / "logs"
            orc = LocalSimulationOrchestrator(
                rounds=1,
                clients=1,
                port=_get_free_port(),
                log_dir=nested_log,
                mode="dry-run",
            )
            orc.validate_preflight()
            self.assertTrue(nested_log.is_dir())

    def test_log_files_created_and_populated(self) -> None:
        """Verify server, client, and orchestrator log files are created and populated."""
        port = _get_free_port()
        with tempfile.TemporaryDirectory() as td:
            orc = LocalSimulationOrchestrator(
                rounds=1,
                clients=4,
                port=port,
                data_dir=_PROTOTYPE_DIR / "data",
                log_dir=td,
                epochs=1,
                poll_interval=0.2,
                health_timeout=15.0,
            )
            exit_code = orc.run()
            self.assertEqual(exit_code, 0)

            server_log = Path(td) / "server.log"
            self.assertTrue(server_log.exists())
            self.assertGreater(server_log.stat().st_size, 0)

            for cid in range(1, 5):
                client_log = Path(td) / f"client_{cid}.log"
                self.assertTrue(client_log.exists())
                self.assertGreater(client_log.stat().st_size, 0)

            orch_log = Path(td) / "orchestrator.log"
            self.assertTrue(orch_log.exists())
            self.assertGreater(orch_log.stat().st_size, 0)

    def test_file_handles_closed_no_lock(self) -> None:
        """Verify all log file handles are closed cleanly, preventing WinError 32."""
        with tempfile.TemporaryDirectory() as td:
            orc = LocalSimulationOrchestrator(
                rounds=1,
                clients=1,
                port=_get_free_port(),
                log_dir=td,
                mode="dry-run",
            )
            orc.validate_preflight()
            orc.stop()

            # Assert directory can be written without PermissionError
            log_file = Path(td) / "server.log"
            with open(log_file, "a", encoding="utf-8") as f:
                f.write("test write after stop\n")
            self.assertTrue(log_file.exists())


class TestOrchestratorErrorHandling(unittest.TestCase):
    """Fault injection tests for error resilience."""

    def test_port_conflict_aborts_cleanly(self) -> None:
        """Verify orchestrator cleanly aborts if target port is already in use."""
        port = _get_free_port()
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", port))
        s.listen(1)

        try:
            with tempfile.TemporaryDirectory() as td:
                orc = LocalSimulationOrchestrator(
                    rounds=1,
                    clients=1,
                    port=port,
                    log_dir=td,
                    mode="full",
                )
                with self.assertRaises(RuntimeError):
                    orc.run()
        finally:
            s.close()

    def test_missing_client_db_aborts_without_spawn(self) -> None:
        """Verify missing client DB aborts before any subprocess is spawned."""
        with tempfile.TemporaryDirectory() as td:
            orc = LocalSimulationOrchestrator(
                rounds=1,
                clients=4,
                port=_get_free_port(),
                data_dir=td,
                mode="full",
            )
            with self.assertRaises(FileNotFoundError):
                orc.run()
            self.assertIsNone(orc.server_process)
            self.assertEqual(len(orc.client_processes), 0)

    def test_client_crash_triggers_orchestrator_abort(self) -> None:
        """Verify client subprocess crash triggers simulation failure."""
        with tempfile.TemporaryDirectory() as td:
            orc = LocalSimulationOrchestrator(
                rounds=1,
                clients=1,
                port=_get_free_port(),
                log_dir=td,
                mode="clients-only",
                poll_interval=0.1,
            )
            orc.validate_preflight()

            # Launch a crashing client process
            fake_log = open(Path(td) / "client_1.log", "w", encoding="utf-8")
            orc.log_files["client_1"] = fake_log
            orc.client_processes[1] = subprocess.Popen(
                [sys.executable, "-c", "import sys; sys.exit(99)"],
                stdout=fake_log,
                stderr=fake_log,
            )
            success = orc.monitor_simulation()
            self.assertFalse(success)
            orc.stop()

    def test_server_crash_triggers_orchestrator_abort(self) -> None:
        """Verify monitor_simulation() returns False when server process is killed or crashes mid-run."""
        with tempfile.TemporaryDirectory() as td:
            orc = LocalSimulationOrchestrator(
                rounds=1,
                clients=1,
                port=_get_free_port(),
                log_dir=td,
                mode="clients-only",
                poll_interval=0.1,
            )
            orc.manage_server = True

            # Server process that terminates unexpectedly
            fake_server_log = open(Path(td) / "server.log", "w", encoding="utf-8")
            orc.log_files["server"] = fake_server_log
            orc.server_process = subprocess.Popen(
                [sys.executable, "-c", "import sys; sys.exit(1)"],
                stdout=fake_server_log,
                stderr=fake_server_log,
            )
            orc.server_process.wait()

            # Client process that is still running
            fake_client_log = open(Path(td) / "client_1.log", "w", encoding="utf-8")
            orc.log_files["client_1"] = fake_client_log
            client_proc = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(10)"],
                stdout=fake_client_log,
                stderr=fake_client_log,
            )
            orc.client_processes[1] = client_proc

            try:
                success = orc.monitor_simulation()
                self.assertFalse(success, "monitor_simulation() must return False on server crash")
            finally:
                orc.stop()

    def test_live_server_killed_mid_run_aborts_orchestrator(self) -> None:
        """Verify live central server killed mid-run causes monitor_simulation() to return False."""
        port = _get_free_port()
        with tempfile.TemporaryDirectory() as td:
            orc = LocalSimulationOrchestrator(
                rounds=2,
                clients=1,
                port=port,
                data_dir=_PROTOTYPE_DIR / "data",
                log_dir=td,
                epochs=1,
                mode="full",
                poll_interval=0.1,
            )
            orc.validate_preflight()
            orc.start_server()
            orc.wait_for_server_healthy(timeout=10.0)
            orc.start_clients()

            # Forcefully kill server process mid-run
            orc.server_process.kill()
            orc.server_process.wait()

            try:
                result = orc.monitor_simulation()
                self.assertFalse(result, "Must detect server crash and return False")
            finally:
                orc.stop()

    def test_keyboard_interrupt_graceful_shutdown(self) -> None:
        """Verify KeyboardInterrupt triggers clean exit code 130 and shutdown."""
        orc = LocalSimulationOrchestrator(rounds=1, clients=1, port=_get_free_port(), mode="dry-run")
        with patch.object(orc, "validate_preflight", side_effect=KeyboardInterrupt):
            exit_code = orc.run()
            self.assertEqual(exit_code, 130)


class TestOrchestratorE2E(unittest.TestCase):
    """Empirical multi-process integration tests."""

    @classmethod
    def setUpClass(cls) -> None:
        """Verify partition databases exist before launching E2E tests."""
        cls.data_dir = _PROTOTYPE_DIR / "data"
        for cid in range(1, 5):
            db = cls.data_dir / f"client_{cid}.db"
            if not db.exists():
                raise FileNotFoundError(f"Missing partition DB: {db}")

    def test_e2e_1_round_simulation_complete(self) -> None:
        """
        Run 1 full round with 4 real clients and 1 local epoch:
        - Server starts up and passes /health probe.
        - All 4 clients connect, train, and upload factors.
        - Round 1 barrier completes.
        - Clean shutdown with zero orphan processes and populated logs.
        """
        port = _get_free_port()
        with tempfile.TemporaryDirectory() as td:
            orc = LocalSimulationOrchestrator(
                rounds=1,
                clients=4,
                port=port,
                data_dir=self.data_dir,
                log_dir=td,
                epochs=1,
                poll_interval=0.2,
                health_timeout=15.0,
            )

            exit_code = orc.run()
            self.assertEqual(exit_code, 0)

            # Assert log files exist and are populated
            server_log = Path(td) / "server.log"
            self.assertTrue(server_log.exists())
            self.assertGreater(server_log.stat().st_size, 0)
            server_content = server_log.read_text(encoding="utf-8", errors="ignore")
            self.assertIn("Application startup complete", server_content)

            for cid in range(1, 5):
                client_log = Path(td) / f"client_{cid}.log"
                self.assertTrue(client_log.exists())
                self.assertGreater(client_log.stat().st_size, 0)
                client_content = client_log.read_text(encoding="utf-8", errors="ignore")
                self.assertIn(f"Client {cid}", client_content)
                self.assertIn("Round 01", client_content)

            # Assert port is freed immediately
            self.assertTrue(check_port_available(port, "127.0.0.1"))

    def test_e2e_2_rounds_simulation_progression(self) -> None:
        """Run 2 full rounds verifying multi-round barrier synchronization."""
        port = _get_free_port()
        with tempfile.TemporaryDirectory() as td:
            orc = LocalSimulationOrchestrator(
                rounds=2,
                clients=4,
                port=port,
                data_dir=self.data_dir,
                log_dir=td,
                epochs=1,
                poll_interval=0.2,
                health_timeout=15.0,
            )

            exit_code = orc.run()
            self.assertEqual(exit_code, 0)

            for cid in range(1, 5):
                client_log = Path(td) / f"client_{cid}.log"
                self.assertTrue(client_log.exists())
                client_content = client_log.read_text(encoding="utf-8", errors="ignore")
                self.assertIn("Round 02", client_content)

            self.assertTrue(check_port_available(port, "127.0.0.1"))

    def test_e2e_2_clients_simulation_without_deadlock(self) -> None:
        """Verify 2-client simulation propagates --clients to server and runs without deadlocking."""
        port = _get_free_port()
        with tempfile.TemporaryDirectory() as td:
            orc = LocalSimulationOrchestrator(
                rounds=1,
                clients=2,
                port=port,
                data_dir=self.data_dir,
                log_dir=td,
                epochs=1,
                poll_interval=0.2,
                health_timeout=15.0,
            )

            exit_code = orc.run()
            self.assertEqual(exit_code, 0, "2-client simulation should complete successfully with exit code 0")

            # Check client 1 and client 2 logs exist and completed
            for cid in range(1, 3):
                client_log = Path(td) / f"client_{cid}.log"
                self.assertTrue(client_log.exists())
                self.assertGreater(client_log.stat().st_size, 0)
                client_content = client_log.read_text(encoding="utf-8", errors="ignore")
                self.assertIn("Round 01", client_content)

            # Ensure client 3 and client 4 were NOT launched
            for cid in range(3, 5):
                client_log = Path(td) / f"client_{cid}.log"
                self.assertFalse(client_log.exists(), f"Client {cid} log should not exist in 2-client run")

            # Ensure port is released
            self.assertTrue(check_port_available(port, "127.0.0.1"))

    def test_cli_main_entrypoint_execution(self) -> None:
        """Verify run_simulation CLI entrypoint executes cleanly via subprocess."""
        port = _get_free_port()
        with tempfile.TemporaryDirectory() as td:
            cmd = [
                sys.executable,
                "-m", "fedlccf_prototype.orchestrator.run_simulation",
                "--rounds", "1",
                "--epochs", "1",
                "--port", str(port),
                "--log-dir", td,
                "--poll-interval", "0.2",
            ]
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                cwd=str(_WORKSPACE_ROOT),
                timeout=35.0,
            )
            self.assertEqual(result.returncode, 0, f"CLI stderr: {result.stderr}")
            self.assertIn("Round", result.stdout)

    def test_standalone_server_cli_argument_propagation(self) -> None:
        """Verify standalone server.py CLI invocation propagates --clients and --gamma without env vars."""
        port = _get_free_port()
        env = os.environ.copy()
        env["PYTHONPATH"] = str(_WORKSPACE_ROOT)
        env.pop("EXPECTED_CLIENTS", None)
        env.pop("GAMMA", None)

        cmd = [
            sys.executable,
            str(_PROTOTYPE_DIR / "cloud_server" / "server.py"),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--clients", "2",
            "--gamma", "5.0",
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            cwd=str(_WORKSPACE_ROOT),
        )

        try:
            url_health = f"http://127.0.0.1:{port}/health"
            url_status = f"http://127.0.0.1:{port}/api/v1/fl/round_status"
            started = False
            start_time = time.time()
            while time.time() - start_time < 15.0:
                if proc.poll() is not None:
                    out, err = proc.communicate(timeout=2.0)
                    self.fail(f"server.py exited prematurely with code {proc.returncode}. Stderr: {err}")
                try:
                    with urllib.request.urlopen(url_health, timeout=1.0) as resp:
                        if resp.status == 200:
                            started = True
                            break
                except Exception:
                    time.sleep(0.2)

            self.assertTrue(started, "server.py failed to start and respond to health check within 15 seconds")

            with urllib.request.urlopen(url_status, timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                status_data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(
                    status_data.get("expected_clients"),
                    2,
                    f"expected_clients must be 2 when started with --clients 2, got: {status_data}",
                )

            with urllib.request.urlopen(url_health, timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                health_data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(
                    health_data.get("total_clients_registered"),
                    2,
                    f"total_clients_registered must be 2 in health check, got: {health_data}",
                )
        finally:
            _kill_process_tree(proc.pid)
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
            self.assertTrue(check_port_available(port, "127.0.0.1"))


if __name__ == "__main__":
    unittest.main()

