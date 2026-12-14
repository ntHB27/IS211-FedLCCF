"""
Fed-LCCF Local Multi-Process Simulation Orchestrator.

Orchestrates central FastAPI aggregation server and 4 client worker processes
concurrently on a single machine using Python virtualenv. Manages startup health
checks, barrier tracking, real-time logging to logs/, per-client telemetry
aggregation into simulation_metrics.json (without touching test.db), and
graceful process tree termination.
"""

import argparse
from datetime import datetime
import json
import logging
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, TextIO, Union
import urllib.error
import urllib.request

logger = logging.getLogger("fedlccf.orchestrator")


def check_port_available(port: int, host: str = "127.0.0.1") -> bool:
    """
    Check if a TCP port is available on the specified host interface.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        try:
            s.bind((host, port))
            return True
        except (OSError, socket.error):
            return False


def _kill_process_tree(pid: int) -> None:
    """
    Recursively terminate a process and all its child/grandchild processes.
    Idempotent: safely handles already terminated or non-existent processes.
    """
    if pid is None or pid <= 0:
        return

    try:
        import psutil

        if not psutil.pid_exists(pid):
            return

        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
        for child in children:
            try:
                child.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        try:
            parent.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

        _, alive = psutil.wait_procs(children + [parent], timeout=1.5)
        if not alive:
            return
    except Exception:
        pass

    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except Exception:
            pass


def _parse_recluster_rounds(raw_val: Any) -> Optional[List[int]]:
    if raw_val is None:
        return None
    if isinstance(raw_val, str):
        tokens = [t.strip() for t in raw_val.replace(" ", ",").split(",") if t.strip()]
        return [int(t) for t in tokens] if tokens else None
    if isinstance(raw_val, (list, tuple)):
        out: List[int] = []
        for item in raw_val:
            if isinstance(item, str):
                out.extend(int(t.strip()) for t in item.replace(" ", ",").split(",") if t.strip())
            else:
                out.append(int(item))
        return out if out else None
    return [int(raw_val)]


class LocalSimulationOrchestrator:
    """
    Orchestrates local multi-process Fed-LCCF simulation.
    """

    def __init__(
        self,
        rounds: int = 20,
        clients: int = 4,
        host: str = "127.0.0.1",
        port: int = 8000,
        server_url: Optional[str] = None,
        data_dir: Optional[Union[str, Path]] = None,
        log_dir: Optional[Union[str, Path]] = None,
        mode: str = "full",
        epochs: int = 5,
        lr: float = 0.01,
        lr_decay: float = 0.89,
        latent_dim: int = 32,
        init_scale: float = 0.01,
        gamma: float = 10.0,
        gamma_decay: float = 0.88,
        bias_gamma: Optional[float] = 4.0,
        use_biases: bool = True,
        reg_bu: Optional[float] = None,
        reg_bi: Optional[float] = None,
        lambda_anchor: float = 0.02,
        enable_user_community_bias: bool = True,
        fedprox_mu: float = 0.02,
        leiden_objective: str = "rb",
        leiden_resolution: Optional[float] = 1.5,
        leiden_iterations: int = 5,
        recluster_interval: Optional[int] = 5,
        recluster_rounds: Optional[List[int]] = None,
        server_optimizer: str = "fedavgm",
        server_lr: Optional[float] = None,
        server_momentum: float = 0.25,
        seed: int = 42,
        health_timeout: float = 30.0,
        poll_interval: float = 1.0,
        poll_timeout: float = 120.0,
        clean_logs: bool = False,
        verbose: bool = False,
        sparse_upload: bool = False,
        dp_sigma: float = 0.0,
        dp_clip_norm: Optional[float] = None,
        dp_count_sigma: float = 0.0,
    ) -> None:
        self.rounds = int(rounds)
        self.clients = int(clients)
        self.host = str(host)
        self.port = int(port)
        self.mode = str(mode).lower()
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.lr_decay = float(lr_decay)
        self.latent_dim = int(latent_dim)
        self.init_scale = float(init_scale)
        self.gamma = float(gamma)
        self.gamma_decay = float(gamma_decay)
        self.bias_gamma = float(bias_gamma) if bias_gamma is not None else None
        self.use_biases = bool(use_biases)
        self.reg_bu = reg_bu
        self.reg_bi = reg_bi
        self.lambda_anchor = float(lambda_anchor)
        self.enable_user_community_bias = bool(enable_user_community_bias)
        self.fedprox_mu = float(fedprox_mu)
        self.leiden_objective = str(leiden_objective)
        self.leiden_resolution = float(leiden_resolution) if leiden_resolution is not None else None
        self.leiden_iterations = int(leiden_iterations)
        self.recluster_interval = (
            int(recluster_interval)
            if (recluster_interval is not None and int(recluster_interval) > 0)
            else None
        )
        self.recluster_rounds = _parse_recluster_rounds(recluster_rounds)
        self.server_optimizer = str(server_optimizer)
        self.server_lr = float(server_lr) if server_lr is not None else None
        self.server_momentum = float(server_momentum)
        self.seed = int(seed)
        self.health_timeout = float(health_timeout)
        self.poll_interval = float(poll_interval)
        self.poll_timeout = float(poll_timeout)
        self.clean_logs = bool(clean_logs)
        self.verbose = bool(verbose)
        self.sparse_upload = bool(sparse_upload)
        self.dp_sigma = float(dp_sigma)
        self.dp_clip_norm = float(dp_clip_norm) if dp_clip_norm is not None else None
        self.dp_count_sigma = float(dp_count_sigma)

        # Path resolutions
        self.orchestrator_dir = Path(__file__).resolve().parent
        self.prototype_root = self.orchestrator_dir.parent
        self.workspace_root = self.prototype_root

        self.data_dir = Path(data_dir).resolve() if data_dir else self.prototype_root / "data"
        self.log_dir = Path(log_dir).resolve() if log_dir else self.orchestrator_dir / "logs"
        self.client_script_path = self.prototype_root / "client_ml" / "client_agent.py"
        self.server_script_path = self.prototype_root / "cloud_server" / "server.py"

        # Networking
        self.connect_host = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        self.effective_server_url = server_url or f"http://{self.connect_host}:{self.port}"
        self.server_url = self.effective_server_url

        self.manage_server = self.mode in ("full", "server-only")
        self.manage_clients = self.mode in ("full", "clients-only")

        # Process & I/O Tracking
        self.server_process: Optional[subprocess.Popen] = None
        self.client_processes: Dict[int, subprocess.Popen] = {}
        self.log_files: Dict[str, TextIO] = {}
        self._is_stopped = False
        self.start_time: Optional[float] = None
        self.round_timings: Dict[int, float] = {}
        self.simulation_metrics: Optional[Dict[str, Any]] = None

    def _log_orchestrator(self, message: str) -> None:
        """Log structured message to stdout and to orchestrator.log."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        formatted = f"[Orchestrator] {message}"
        print(formatted)

        if "orchestrator" not in self.log_files and self.log_dir.is_dir():
            try:
                orch_log = self.log_dir / "orchestrator.log"
                self.log_files["orchestrator"] = open(orch_log, "a", encoding="utf-8")
            except Exception:
                pass

        if "orchestrator" in self.log_files:
            try:
                self.log_files["orchestrator"].write(f"{timestamp} {formatted}\n")
                self.log_files["orchestrator"].flush()
            except Exception:
                pass

    def validate_preflight(self) -> bool:
        """Validate environment prerequisites, SQLite partitions, and port availability."""
        if self.clients < 1:
            raise ValueError(f"clients must be >= 1, got {self.clients}")
        if self.rounds < 1:
            raise ValueError(f"rounds must be >= 1, got {self.rounds}")

        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory missing: {self.data_dir}")

        if self.manage_clients or self.mode == "dry-run":
            for cid in range(1, self.clients + 1):
                db_path = self.data_dir / f"client_{cid}.db"
                if not db_path.exists():
                    raise FileNotFoundError(
                        f"Database for client {cid} missing at {db_path}. "
                        "Run 'python data/preprocess_data.py' first."
                    )

        self.log_dir.mkdir(parents=True, exist_ok=True)
        if self.clean_logs:
            for log_file in self.log_dir.glob("*.log"):
                try:
                    log_file.unlink()
                except Exception as e:
                    logger.debug("Failed to purge %s: %s", log_file, e)
            for tel_file in list(self.log_dir.glob("client_*_telemetry.json")) + [
                self.log_dir / "simulation_metrics.json"
            ]:
                if tel_file.exists():
                    try:
                        tel_file.unlink()
                    except Exception as e:
                        logger.debug("Failed to purge %s: %s", tel_file, e)

        if self.manage_server:
            if not check_port_available(self.port, self.connect_host):
                raise RuntimeError(
                    f"Port {self.port} on {self.connect_host} is already in use. "
                    "Stop conflicting service or specify a different --port."
                )

        return True

    def start_server(self) -> subprocess.Popen:
        """Launch FastAPI aggregation server subprocess redirecting output to logs/server.log."""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        server_log_path = self.log_dir / "server.log"
        self.log_files["server"] = open(server_log_path, "w", encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(self.workspace_root)
        env["PYTHONUNBUFFERED"] = "1"
        env["EXPECTED_CLIENTS"] = str(self.clients)
        env["GAMMA"] = str(self.gamma)
        env["SEED"] = str(self.seed)
        env["INIT_SCALE"] = str(self.init_scale)
        env["GAMMA_DECAY"] = str(self.gamma_decay)

        cmd = [
            sys.executable,
            str(self.server_script_path),
            "--host", self.host,
            "--port", str(self.port),
            "--clients", str(self.clients),
            "--seed", str(self.seed),
            "--init-scale", str(self.init_scale),
            "--gamma", str(self.gamma),
            "--gamma-decay", str(self.gamma_decay),
            "--leiden-objective", self.leiden_objective,
            "--leiden-iterations", str(self.leiden_iterations),
            "--server-optimizer", self.server_optimizer,
            "--server-momentum", str(self.server_momentum),
            "--total-rounds", str(self.rounds),
        ]
        if self.bias_gamma is not None:
            cmd.extend(["--bias-gamma", str(self.bias_gamma)])
        if self.leiden_resolution is not None:
            cmd.extend(["--leiden-resolution", str(self.leiden_resolution)])
        if self.recluster_interval is not None:
            cmd.extend(["--recluster-interval", str(self.recluster_interval)])
        if self.recluster_rounds is not None:
            cmd.extend(["--recluster-rounds"] + [str(r) for r in self.recluster_rounds])
        if self.server_lr is not None:
            cmd.extend(["--server-lr", str(self.server_lr)])

        self._log_orchestrator(f"Starting Central FastAPI Server: {' '.join(cmd)}")
        self.server_process = subprocess.Popen(
            cmd,
            stdout=self.log_files["server"],
            stderr=subprocess.STDOUT,
            cwd=str(self.workspace_root),
            env=env,
        )
        self._log_orchestrator(f"Server started (PID: {self.server_process.pid})")
        return self.server_process

    def wait_for_server_healthy(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Poll /health endpoint until server responds HTTP 200 with healthy state."""
        effective_timeout = timeout if timeout is not None else self.health_timeout
        health_url = f"{self.effective_server_url}/health"
        deadline = time.time() + effective_timeout
        self._log_orchestrator(f"Awaiting server readiness on {health_url} ...")

        while time.time() < deadline:
            if self.server_process and self.server_process.poll() is not None:
                tail = self._tail_log("server", lines=20)
                raise RuntimeError(
                    f"Server process terminated unexpectedly with exit code {self.server_process.returncode}:\n{tail}"
                )

            if self.server_process and check_port_available(self.port, self.connect_host):
                time.sleep(0.05)
                continue

            try:
                req = urllib.request.Request(health_url, headers={"User-Agent": "FedLCCF-Orchestrator"})
                with urllib.request.urlopen(req, timeout=0.5) as resp:
                    if resp.status == 200:
                        payload = json.loads(resp.read().decode("utf-8"))
                        if payload.get("status") == "healthy":
                            self._log_orchestrator(
                                f"Server healthy (phase={payload.get('phase', 1)}, uptime={payload.get('uptime_seconds', 0.0):.1f}s)"
                            )
                            return payload
            except Exception:
                time.sleep(0.05)

        raise TimeoutError(f"Server on {health_url} failed to become healthy within {effective_timeout}s.")

    def start_clients(self) -> Dict[int, subprocess.Popen]:
        """Launch all federated client worker processes concurrently."""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(self.workspace_root)
        env["PYTHONUNBUFFERED"] = "1"

        for cid in range(1, self.clients + 1):
            db_path = self.data_dir / f"client_{cid}.db"
            client_log_path = self.log_dir / f"client_{cid}.log"
            telemetry_path = self.log_dir / f"client_{cid}_telemetry.json"
            self.log_files[f"client_{cid}"] = open(client_log_path, "w", encoding="utf-8")

            cmd = [
                sys.executable,
                str(self.client_script_path),
                "--client_id", str(cid),
                "--db_path", str(db_path),
                "--server_url", self.effective_server_url,
                "--rounds", str(self.rounds),
                "--epochs_per_round", str(self.epochs),
                "--lr", str(self.lr),
                "--lr_decay", str(self.lr_decay),
                "--latent_dim", str(self.latent_dim),
                "--init_scale", str(self.init_scale),
                "--lambda_anchor", str(self.lambda_anchor),
                "--fedprox_mu", str(self.fedprox_mu),
                "--telemetry_out", str(telemetry_path),
                "--seed", str(self.seed + cid),
                "--poll_interval", str(self.poll_interval),
                "--poll_timeout", str(self.poll_timeout),
                "--use_biases" if self.use_biases else "--no_biases",
            ]
            if self.reg_bu is not None:
                cmd.extend(["--reg_bu", str(self.reg_bu)])
            if self.reg_bi is not None:
                cmd.extend(["--reg_bi", str(self.reg_bi)])
            if not self.enable_user_community_bias:
                cmd.append("--no_user_community_bias")
            if self.sparse_upload:
                cmd.append("--sparse_upload")
            if self.dp_sigma > 0.0:
                cmd.extend(["--dp_sigma", str(self.dp_sigma)])
            if self.dp_clip_norm is not None:
                cmd.extend(["--dp_clip_norm", str(self.dp_clip_norm)])
            if self.dp_count_sigma > 0.0:
                cmd.extend(["--dp_count_sigma", str(self.dp_count_sigma)])

            proc = subprocess.Popen(
                cmd,
                stdout=self.log_files[f"client_{cid}"],
                stderr=subprocess.STDOUT,
                cwd=str(self.workspace_root),
                env=env,
            )
            self.client_processes[cid] = proc

        self._log_orchestrator(
            f"Launched {self.clients} client workers (PIDs: "
            f"{ {cid: p.pid for cid, p in self.client_processes.items()} })"
        )
        return self.client_processes

    def monitor_simulation(self) -> bool:
        """Poll round status, stream progress to stdout, and detect client failures."""
        status_url = f"{self.effective_server_url}/api/v1/fl/round_status"
        last_reported_round = 0
        last_round_start = time.time()
        self.round_timings = {}

        phase_names = {1: "Vanilla FedAvg", 2: "Leiden Clustering", 3: "Community Shrinkage"}

        while True:
            if self.manage_server and self.server_process and self.server_process.poll() is not None:
                tail = self._tail_log("server", lines=25)
                self._log_orchestrator(
                    f"Server process terminated unexpectedly with exit code {self.server_process.returncode}:\n{tail}"
                )
                return False

            for cid, proc in self.client_processes.items():
                if proc.poll() is not None and proc.returncode != 0:
                    tail = self._tail_log(f"client_{cid}", lines=25)
                    self._log_orchestrator(
                        f"Client {cid} crashed with exit code {proc.returncode}:\n{tail}"
                    )
                    return False

            if all(proc.poll() is not None for proc in self.client_processes.values()):
                break

            try:
                req = urllib.request.Request(status_url, headers={"User-Agent": "FedLCCF-Orchestrator"})
                with urllib.request.urlopen(req, timeout=2.0) as resp:
                    if resp.status == 200:
                        st = json.loads(resp.read().decode("utf-8"))
                        active_round = st.get("round", 1)
                        phase = st.get("phase", 1)

                        if active_round != last_reported_round and st.get("round_completed"):
                            round_dur = time.time() - last_round_start
                            self.round_timings[int(active_round)] = round(round_dur, 4)
                            p_name = phase_names.get(phase, f"Phase {phase}")
                            self._log_orchestrator(
                                f"Round {active_round:02d}/{self.rounds:02d} Complete | "
                                f"Phase {phase} ({p_name}) | Duration: {round_dur:.2f}s"
                            )
                            if active_round == 5:
                                self._log_orchestrator(
                                    "*** Completed Round 5: Transitioning to Phase 2 (Leiden Clustering) ***"
                                )
                            elif active_round == 6:
                                self._log_orchestrator(
                                    f"*** Phase 3 Active: Community Shrinkage (gamma={self.gamma}) ***"
                                )
                            last_reported_round = active_round
                            last_round_start = time.time()
            except Exception:
                pass

            time.sleep(min(self.poll_interval, 0.5))

        all_ok = all(proc.returncode == 0 for proc in self.client_processes.values())
        return all_ok

    def aggregate_telemetry(self) -> Optional[Dict[str, Any]]:
        """
        Aggregate per-client telemetry JSONs and server round timing into
        log_dir/simulation_metrics.json strictly WITHOUT opening test.db.
        """
        client_payloads: Dict[int, Dict[str, Any]] = {}
        for cid in range(1, self.clients + 1):
            tel_path = self.log_dir / f"client_{cid}_telemetry.json"
            if tel_path.exists():
                with open(tel_path, "r", encoding="utf-8") as f:
                    client_payloads[cid] = json.load(f)

        if not client_payloads:
            return None

        per_round_summary: List[Dict[str, Any]] = []
        total_upload_bytes = 0
        total_download_bytes = 0

        for r in range(1, self.rounds + 1):
            weighted_sq_err = 0.0
            weighted_abs_err = 0.0
            total_n = 0
            r_up_bytes = 0
            r_down_bytes = 0
            per_client_round: Dict[str, Any] = {}

            for cid, payload in sorted(client_payloads.items()):
                r_entry = next(
                    (item for item in payload.get("rounds", []) if int(item.get("round", -1)) == r),
                    None,
                )
                if r_entry is None:
                    continue
                n_k = int(r_entry.get("test_count") or 0)
                rmse_k = r_entry.get("test_rmse")
                mae_k = r_entry.get("test_mae")
                up_b = int(r_entry.get("upload_bytes") or 0)
                down_b = int(r_entry.get("download_bytes") or 0)
                r_up_bytes += up_b
                r_down_bytes += down_b

                if n_k > 0 and rmse_k is not None and mae_k is not None:
                    weighted_sq_err += n_k * (float(rmse_k) ** 2)
                    weighted_abs_err += n_k * float(mae_k)
                    total_n += n_k

                per_client_round[f"client_{cid}"] = {
                    "train_loss": r_entry.get("train_loss"),
                    "test_rmse": rmse_k,
                    "test_mae": mae_k,
                    "cold_rmse": r_entry.get("cold_rmse"),
                    "test_count": n_k,
                    "upload_bytes": up_b,
                    "download_bytes": down_b,
                    "train_duration_s": r_entry.get("train_duration_s"),
                    "total_duration_s": r_entry.get("total_duration_s"),
                }

            total_upload_bytes += r_up_bytes
            total_download_bytes += r_down_bytes

            g_rmse = math.sqrt(weighted_sq_err / total_n) if total_n > 0 else None
            g_mae = (weighted_abs_err / total_n) if total_n > 0 else None

            round_rec = {
                "round": r,
                "global_rmse": round(g_rmse, 6) if g_rmse is not None else None,
                "global_mae": round(g_mae, 6) if g_mae is not None else None,
                "total_test_count": total_n,
                "upload_bytes": r_up_bytes,
                "download_bytes": r_down_bytes,
                "server_round_duration_s": self.round_timings.get(r),
                "clients": per_client_round,
            }
            per_round_summary.append(round_rec)
            if g_rmse is not None and g_mae is not None:
                c4_rmse = per_client_round.get("client_4", {}).get("test_rmse")
                c4_str = f" | C4 RMSE={c4_rmse:.4f}" if c4_rmse is not None else ""
                self._log_orchestrator(
                    f"Telemetry [Round {r:02d}/{self.rounds:02d}] Global RMSE={g_rmse:.4f} | "
                    f"Global MAE={g_mae:.4f}{c4_str} | Up={r_up_bytes}B Down={r_down_bytes}B"
                )

        # Final summary strictly from client telemetry
        final_clients: Dict[str, Any] = {}
        final_sq_err = 0.0
        final_abs_err = 0.0
        final_n = 0
        for cid, payload in sorted(client_payloads.items()):
            fin = payload.get("final_evaluation")
            if fin is None and payload.get("rounds"):
                last_r = payload["rounds"][-1]
                fin = {
                    "rmse": last_r.get("test_rmse"),
                    "mae": last_r.get("test_mae"),
                    "cold_rmse": last_r.get("cold_rmse"),
                    "count": last_r.get("test_count", 0),
                }
            if fin is not None:
                n_k = int(fin.get("count") or 0)
                if n_k > 0 and fin.get("rmse") is not None and fin.get("mae") is not None:
                    final_sq_err += n_k * (float(fin["rmse"]) ** 2)
                    final_abs_err += n_k * float(fin["mae"])
                    final_n += n_k
                final_clients[f"client_{cid}"] = fin

        final_global_rmse = math.sqrt(final_sq_err / final_n) if final_n > 0 else None
        final_global_mae = (final_abs_err / final_n) if final_n > 0 else None

        metrics_doc: Dict[str, Any] = {
            "config": {
                "rounds": self.rounds,
                "clients": self.clients,
                "epochs": self.epochs,
                "lr": self.lr,
                "lr_decay": self.lr_decay,
                "latent_dim": self.latent_dim,
                "init_scale": self.init_scale,
                "gamma": self.gamma,
                "gamma_decay": self.gamma_decay,
                "bias_gamma": self.bias_gamma,
                "use_biases": self.use_biases,
                "lambda_anchor": self.lambda_anchor,
                "enable_user_community_bias": self.enable_user_community_bias,
                "fedprox_mu": self.fedprox_mu,
                "leiden_objective": self.leiden_objective,
                "leiden_resolution": self.leiden_resolution,
                "leiden_iterations": self.leiden_iterations,
                "recluster_interval": self.recluster_interval,
                "recluster_rounds": self.recluster_rounds,
                "server_optimizer": self.server_optimizer,
                "server_lr": self.server_lr,
                "server_momentum": self.server_momentum,
                "sparse_upload": self.sparse_upload,
                "dp_sigma": self.dp_sigma,
                "dp_clip_norm": self.dp_clip_norm,
                "seed": self.seed,
            },
            "final_metrics": {
                "global_rmse": round(final_global_rmse, 6) if final_global_rmse is not None else None,
                "global_mae": round(final_global_mae, 6) if final_global_mae is not None else None,
                "total_test_count": final_n,
                "total_upload_bytes": total_upload_bytes,
                "total_download_bytes": total_download_bytes,
                "clients": final_clients,
            },
            "rounds": per_round_summary,
        }

        out_path = self.log_dir / "simulation_metrics.json"
        tmp_path = out_path.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(metrics_doc, f, indent=2)
        tmp_path.replace(out_path)
        self.simulation_metrics = metrics_doc
        self._log_orchestrator(f"Saved aggregated simulation telemetry to {out_path}")
        return metrics_doc

    def run(self) -> int:
        """Execute the complete orchestrator lifecycle."""
        self.start_time = time.time()
        print("=" * 80)
        print(f"Fed-LCCF Local Simulation Orchestrator (Mode: {self.mode})")
        print(
            f"Rounds: {self.rounds} | Clients: {self.clients} | Port: {self.port} | "
            f"Gamma: {self.gamma} | Biases: {self.use_biases} | Leiden: {self.leiden_objective}"
        )
        print(f"Logs: {self.log_dir}")
        print("=" * 80)

        self._setup_signals()

        try:
            self.validate_preflight()

            if self.mode == "dry-run":
                self._log_orchestrator("[PASS] Dry-run validations passed successfully.")
                return 0

            if self.manage_server:
                self.start_server()
                self.wait_for_server_healthy()

            if self.mode == "server-only":
                self._log_orchestrator(f"Server running on {self.effective_server_url}. Press Ctrl+C to stop.")
                while True:
                    time.sleep(1.0)

            if self.manage_clients:
                self.start_clients()
                success = self.monitor_simulation()

                elapsed = time.time() - self.start_time
                if success:
                    self._log_orchestrator("All clients completed successfully.")
                    self.aggregate_telemetry()
                    print("=" * 80)
                    print(f"[PASS] {self.rounds}-Round Simulation Completed Successfully in {elapsed:.2f}s!")
                    print(f"All client and server logs saved to: {self.log_dir}")
                    print("=" * 80)
                    return 0
                else:
                    self._log_orchestrator(f"[FAIL] Simulation failed after {elapsed:.2f}s. Check logs in {self.log_dir}.")
                    return 1

            return 0

        except KeyboardInterrupt:
            print("\n[Orchestrator] Interrupted by user. Shutting down gracefully...")
            return 130
        finally:
            self.stop()

    def stop(self) -> None:
        """Gracefully terminate child processes, tree-kill lingering tasks, and close log handles."""
        if self._is_stopped:
            return
        self._is_stopped = True

        procs = list(self.client_processes.values())
        if self.server_process and self.manage_server:
            procs.append(self.server_process)

        for p in procs:
            if p and p.poll() is None:
                try:
                    p.terminate()
                except Exception:
                    pass

        time.sleep(0.5)

        for p in procs:
            if p and p.poll() is None:
                try:
                    _kill_process_tree(p.pid)
                except Exception:
                    pass

        if self.server_process and self.server_process.poll() is None:
            try:
                _kill_process_tree(self.server_process.pid)
            except Exception:
                pass

        for name, handle in list(self.log_files.items()):
            try:
                handle.flush()
                handle.close()
            except Exception:
                pass
        self.log_files.clear()

    def _setup_signals(self) -> None:
        """Configure POSIX and Windows signal handlers for graceful shutdown."""
        def _handler(signum, frame):
            self.stop()
            sys.exit(128 + signum)

        try:
            signal.signal(signal.SIGINT, _handler)
            if hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, _handler)
        except Exception:
            pass

    def _tail_log(self, name: str, lines: int = 20) -> str:
        """Read the last N lines of a log file."""
        if name in self.log_files:
            try:
                self.log_files[name].flush()
            except Exception:
                pass
        log_path = self.log_dir / f"{name}.log"
        if not log_path.exists():
            return "<log file missing>"
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                all_lines = f.readlines()
                return "".join(all_lines[-lines:])
        except Exception as e:
            return f"<failed to read log: {e}>"


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for run_simulation."""
    parser = argparse.ArgumentParser(
        prog="python -m orchestrator.run_simulation",
        description="Fed-LCCF Local Multi-Process Simulation Orchestrator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--rounds", type=int, default=20, help="Total federated rounds (1..20)")
    parser.add_argument("--clients", type=int, default=4, help="Number of client worker processes (1..4)")
    parser.add_argument(
        "--mode",
        choices=["full", "server-only", "clients-only", "dry-run"],
        default="full",
        help="Execution mode",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface to bind server")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind server")
    parser.add_argument("--server-url", type=str, default=None, help="Server URL for client connections")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory containing client SQLite databases")
    parser.add_argument("--log-dir", type=str, default=None, help="Directory for log output files")
    parser.add_argument("--clean-logs", action="store_true", help="Clean old logs before execution")
    parser.add_argument("--epochs", type=int, default=5, help="Local SGD epochs per round")
    parser.add_argument("--lr", type=float, default=0.01, help="SGD learning rate")
    parser.add_argument("--lr-decay", type=float, default=0.89, help="Exponential LR decay factor per round")
    parser.add_argument("--latent-dim", type=int, default=32, help="Latent factor dimension d")
    parser.add_argument("--init-scale", type=float, default=0.01, help="Factor initialization std dev")
    parser.add_argument("--gamma", type=float, default=10.0, help="Phase 3 shrinkage parameter gamma")
    parser.add_argument("--gamma-decay", type=float, default=0.88, help="Phase 3 shrinkage decay factor")
    parser.add_argument("--bias-gamma", type=float, default=4.0, help="Phase 3 item bias shrinkage gamma")
    parser.add_argument("--use-biases", dest="use_biases", action="store_true", default=True, help="Enable Biased MF")
    parser.add_argument("--no-biases", dest="use_biases", action="store_false", help="Disable Biased MF (Pure MF mode)")
    parser.add_argument("--reg-bu", type=float, default=None, help="User bias L2 regularization")
    parser.add_argument("--reg-bi", type=float, default=None, help="Item bias L2 regularization")
    parser.add_argument("--lambda-anchor", type=float, default=0.02, help="Phase 3 centroid anchoring penalty")
    parser.add_argument("--no-user-community-bias", dest="enable_user_community_bias", action="store_false", default=True, help="Disable private B_{u,c}")
    parser.add_argument("--fedprox-mu", type=float, default=0.02, help="Client-side FedProx proximal mu")
    parser.add_argument("--leiden-objective", choices=["modularity", "rb", "cpm"], default="rb", help="Leiden objective")
    parser.add_argument("--leiden-resolution", type=float, default=1.5, help="Leiden resolution parameter")
    parser.add_argument("--leiden-iterations", type=int, default=5, help="Leiden refinement iterations")
    parser.add_argument("--recluster-interval", type=int, default=5, help="Dynamic re-clustering interval (0 to disable)")
    parser.add_argument("--recluster-rounds", nargs="+", default=None, help="Explicit re-clustering rounds")
    parser.add_argument("--server-optimizer", choices=["fedavg", "fedavgm", "fedadam"], default="fedavgm", help="Server optimizer")
    parser.add_argument("--server-lr", type=float, default=None, help="Server optimizer learning rate")
    parser.add_argument("--server-momentum", type=float, default=0.25, help="Server momentum for fedavgm")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for client workers and server")
    parser.add_argument("--health-timeout", type=float, default=30.0, help="Max seconds to await server /health")
    parser.add_argument("--poll-interval", type=float, default=1.0, help="Polling interval in seconds")
    parser.add_argument("--poll-timeout", type=float, default=120.0, help="Client polling timeout in seconds")
    parser.add_argument("--sparse-upload", action="store_true", help="Enable sparse client uploads (observed items only)")
    parser.add_argument("--dp-sigma", type=float, default=0.0, help="Differential Privacy Gaussian noise sigma")
    parser.add_argument("--dp-count-sigma", type=float, default=0.0, help="DP Gaussian noise sigma (count units) for uploaded item counts")
    parser.add_argument("--dp-clip-norm", type=float, default=None, help="Differential Privacy L2 clipping norm")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose debug logging")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint for run_simulation."""
    args = parse_args(argv)
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=log_level, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    orc = LocalSimulationOrchestrator(
        rounds=args.rounds,
        clients=args.clients,
        host=args.host,
        port=args.port,
        server_url=args.server_url,
        data_dir=args.data_dir,
        log_dir=args.log_dir,
        mode=args.mode,
        epochs=args.epochs,
        lr=args.lr,
        lr_decay=args.lr_decay,
        latent_dim=args.latent_dim,
        init_scale=args.init_scale,
        gamma=args.gamma,
        gamma_decay=args.gamma_decay,
        bias_gamma=args.bias_gamma,
        use_biases=args.use_biases,
        reg_bu=args.reg_bu,
        reg_bi=args.reg_bi,
        lambda_anchor=args.lambda_anchor,
        enable_user_community_bias=args.enable_user_community_bias,
        fedprox_mu=args.fedprox_mu,
        leiden_objective=args.leiden_objective,
        leiden_resolution=args.leiden_resolution,
        leiden_iterations=args.leiden_iterations,
        recluster_interval=args.recluster_interval,
        recluster_rounds=args.recluster_rounds,
        server_optimizer=args.server_optimizer,
        server_lr=args.server_lr,
        server_momentum=args.server_momentum,
        seed=args.seed,
        health_timeout=args.health_timeout,
        poll_interval=args.poll_interval,
        poll_timeout=args.poll_timeout,
        clean_logs=args.clean_logs,
        verbose=args.verbose,
        sparse_upload=args.sparse_upload,
        dp_sigma=args.dp_sigma,
        dp_clip_norm=args.dp_clip_norm,
        dp_count_sigma=args.dp_count_sigma,
    )
    return orc.run()


if __name__ == "__main__":
    sys.exit(main())
