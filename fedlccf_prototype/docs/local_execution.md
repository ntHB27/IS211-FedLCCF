# Hướng Dẫn Vận Hành Fed-LCCF Cục Bộ (Local Execution Guide)

Tài liệu này cung cấp hướng dẫn toàn diện, từng bước để cài đặt, chuẩn bị dữ liệu (bao gồm các phân mảnh kiểm thử riêng cho từng client `client_{k}_test.db`), chạy mô phỏng học máy liên hiệp (Federated Learning) đa tiến trình, thu thập telemetry mạng và container hóa bằng Docker Desktop trên máy tính cá nhân (hỗ trợ Windows, Linux và macOS).

---

## Mục Lục
1. [Tổng Quan Kiến Trúc Cục Bộ](#1-tổng-quan-kiến-trúc-cục-bộ)
2. [Yêu Cầu Hệ Thống & Phần Mềm](#2-yêu-cầu-hệ-thống--phần-mềm)
3. [Thiết Lập Môi Trường Ảo Python (.venv)](#3-thiết-lập-môi-trường-ảo-python-venv)
4. [Bước 1: Tiền Xử Lý Dữ Liệu & Phân Hoạch SQLite](#4-bước-1-tiền-xử-lý-dữ-liệu--phân-hoạch-sqlite)
5. [Bước 2: Chạy Mô Phỏng Đa Tiến Trình Tự Động (Orchestrator)](#5-bước-2-chạy-mô-phỏng-đa-tiến-trình-tự-động-orchestrator)
6. [Bước 3: Chạy Mô Phỏng Bằng Docker Desktop & Docker Compose](#6-bước-3-chạy-mô-phỏng-bằng-docker-desktop--docker-compose)
7. [Kiểm Tra Logs, Telemetry & Giám Sát Trạng Thái Hệ Thống](#7-kiểm-tra-logs-telemetry--giám-sát-trạng-thái-hệ-thống)
8. [Khắc Phục Sự Cố Thường Gặp (Troubleshooting)](#8-khắc-phục-sự-cố-thường-gặp-troubleshooting)

---

## 1. Tổng Quan Kiến Trúc Cục Bộ

Hệ thống **Fed-LCCF (Federated Leiden Community Collaborative Filtering)** mô phỏng môi trường học liên hiệp gồm 5 nút logic chạy song song:
- **Central Aggregation Server (FastAPI)**: Điều phối rào cản đồng bộ (Round Barrier 4/4), tổng hợp trọng số với **FedAvgM** (`--server-optimizer fedavgm`, `--server-momentum 0.25`), thực thi phân cụm đồ thị **Leiden RBConfiguration** động (`--leiden-objective rb`, `--leiden-resolution 1.5`, tái phân cụm định kỳ mỗi 5 vòng tại Round 5, 10, 15), và áp dụng **Dual Community Shrinkage** lên cả đặc trưng vật phẩm $v_i$ ($\gamma=10.0$) lẫn thiên lệch vật phẩm $b_i$ ($\gamma_b=4.0$) với suy giảm `--gamma-decay 0.88`.
- **4 Federated Client Workers (Client Agents)**: Huấn luyện mô hình **Biased Matrix Factorization** ($\hat{r}_{ui} = \mu_k + b_u + b_i + u_u^T v_i + B_{u, C(i)}$) cục bộ bằng SGD kèm Adaptive L2 Regularization, **FedProx** (`--fedprox_mu 0.02`), suy giảm tốc độ học (`--lr_decay 0.89`), và tùy chọn **Sparse Upload** / **Differential Privacy**.
- **Bảo Vệ Quyền Riêng Tư & Cô Lập Dữ Liệu Kiểm Thử**:
  - Tham số cá nhân hóa ($\mu_k, b_u, U_k, B_{u,c}$) được giữ **100% cục bộ** tại Client, không bao giờ gửi qua mạng.
  - Client tách biệt vùng đệm suy luận (`global_factors`, `global_biases`) khỏi vùng đệm huấn luyện (`training_factors`, `training_biases`) và **chỉ đánh giá trên phân mảnh kiểm thử riêng `client_{k}_test.db`**, tuyệt đối không đọc `test.db` dùng chung hay DB của client khác.

```
                  +--------------------------------------------------+
                  |        FastAPI Central Server (:8000)            |
                  |  - Round Barrier Synchronizer (4/4)              |
                  |  - FedAvgM + Leiden RBConfiguration (R5/R10/R15) |
                  |  - Dual Community Shrinkage (v_i & b_i)          |
                  +------------------------+-------------------------+
                                           ^
      +------------------------------------+------------------------------------+
      | HTTP POST /api/v1/fl/upload_factors (Sparse: v_i, b_i, n_k)             |
      | HTTP GET  /api/v1/fl/get_global_factors/{round} (GZip)                  |
      v                                    v                                    v
+--------------------+           +--------------------+           +--------------------+
|     Client 1       |           |     Client 2..3    |           |     Client 4       |
|  45% (36k / 9,000) |           |  30% & 18% Splits  |           |  7% (5.6k / 1,401) |
| client_1.db        |           | client_{k}.db      |           | client_4.db        |
| client_1_test.db   |           | client_{k}_test.db |           | client_4_test.db   |
| Biased MF + FedProx|           | Biased MF + FedProx|           | Cold-Start (51.8%) |
+--------------------+           +--------------------+           +--------------------+
```

---

## 2. Yêu Cầu Hệ Thống & Phần Mềm

### 2.1. Cấu hình phần cứng tối thiểu
- **CPU**: Tối thiểu 2 nhân (Khuyến nghị 4 nhân thực trở lên để chạy đồng thời 5 tiến trình).
- **RAM**: Tối thiểu 4 GB (Khuyến nghị 8 GB trở lên).
- **Ổ cứng**: Còn trống tối thiểu 2 GB (dành cho Python packages, dataset MovieLens 100K và Docker images).

### 2.2. Phần mềm yêu cầu
- **Hệ điều hành**: Windows 10/11 (PowerShell 5.1+), Linux (Ubuntu 20.04/22.04 LTS, Debian 11/12), hoặc macOS 12+.
- **Python**: Python **3.12+** (đã kiểm thử với `.venv` Python 3.12–3.14).
- **Docker Desktop** (Tùy chọn): Hỗ trợ Docker Compose v2 để chạy mô phỏng 5 containers cô lập.

---

## 3. Thiết Lập Môi Trường Ảo Python (.venv)

### 3.1. Tạo và kích hoạt môi trường ảo

Mở terminal tại thư mục gốc của dự án (`D:\IS211-FedLCCF` hoặc đường dẫn clone dự án):

#### Trên Windows (PowerShell):
```powershell
cd D:\IS211-FedLCCF

# Tạo môi trường ảo .venv nếu chưa có
python -m venv .venv

# Nếu gặp lỗi ExecutionPolicy trên PowerShell:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# Kích hoạt môi trường ảo
.\.venv\Scripts\Activate.ps1
```

#### Trên Linux / macOS (Bash / Zsh):
```bash
cd /path/to/IS211-FedLCCF
python3 -m venv .venv
source .venv/bin/activate
```

### 3.2. Cài đặt các thư viện phụ thuộc

```bash
python -m pip install --upgrade pip
pip install -r fedlccf_prototype/requirements.txt
```

Các thư viện cốt lõi bao gồm:
- `fastapi`, `uvicorn[standard]`, `requests`: Máy chủ REST API và giao tiếp HTTP Keep-Alive/GZip.
- `numpy`, `scipy`: Đại số tuyến tính ma trận và phân hoạch dữ liệu MILP.
- `igraph`, `leidenalg`: Xây dựng đồ thị $k$-NN Cosine và thuật toán phân cụm Leiden (`Modularity`, `RBConfiguration`, `CPM`).
- `psutil`, `scikit-learn`, `matplotlib`, `Pillow`: Quản lý cây tiến trình, đánh giá RMSE/MAE và xuất biểu đồ 300 DPI.

---

## 4. Bước 1: Tiền Xử Lý Dữ Liệu & Phân Hoạch SQLite

Hệ thống sử dụng tập dữ liệu **MovieLens 100K** gồm 100,000 lượt đánh giá từ 943 người dùng cho 1,682 bộ phim.

### 4.1. Lệnh thực thi tiền xử lý
```bash
python fedlccf_prototype/data/preprocess_data.py
```

Hoặc chỉ định thư mục tùy chỉnh:
```bash
python fedlccf_prototype/data/preprocess_data.py --raw-data-dir ./ml-100k --output-dir ./fedlccf_prototype/data --seed 42
```

### 4.2. Cấu trúc các tệp SQLite được tạo ra
1. **0-Based Indexing & Stratified Split 80/20**: Ánh xạ `user_id` trong `[0, 942]`, `item_id` trong `[0, 1681]`, chia 80,000 train / 20,000 test phân tầng theo từng người dùng.
2. **4 phân mảnh huấn luyện Non-IID (User-Disjoint)**:
   - `client_1.db`: 36,000 ratings (45%)
   - `client_2.db`: 24,000 ratings (30%)
   - `client_3.db`: 14,400 ratings (18%)
   - `client_4.db`: 5,600 ratings (7% — thiếu 871/1,682 phim = 51.8% cold-start)
3. **4 phân mảnh kiểm thử cô lập theo từng Client**:
   - `client_1_test.db`: 9,000 ratings
   - `client_2_test.db`: 6,004 ratings
   - `client_3_test.db`: 3,595 ratings
   - `client_4_test.db`: 1,401 ratings
   - Tổng cộng chính xác 20,000 ratings (`9000 + 6004 + 3595 + 1401`), không giao thoa người dùng. Mỗi client khi chạy phân tán chỉ đọc `client_{k}.db` và `client_{k}_test.db` của riêng mình, **không bao giờ đọc `test.db`**.
4. **Tập kiểm thử hợp nhất cho Benchmark nội bộ**: `test.db` và `test.csv` (chỉ dùng cho `benchmark.py` và `evaluator.py` khi đánh giá tổng hợp 7 mô hình trên 1 máy).
5. **Tối ưu SQLite**: Toàn bộ DB bật chế độ `WAL` (Write-Ahead Logging) và 3 B-tree indexes (`idx_ratings_user_id`, `idx_ratings_item_id`, `idx_ratings_user_item`).

---

## 5. Bước 2: Chạy Mô Phỏng Đa Tiến Trình Tự Động (Orchestrator)

Bộ điều phối `run_simulation.py` tự động khởi chạy 1 FastAPI Server và 4 tiến trình `client_agent.py` song song, theo dõi barrier, tổng hợp telemetry từ `client_{1..4}_telemetry.json` thành `simulation_metrics.json` (không chạm vào `test.db`), và dọn dẹp tiến trình an toàn khi kết thúc.

### 5.1. Chạy thử nghiệm nhanh (Quick Smoke Test - 5 Rounds)
```powershell
.\.venv\Scripts\python.exe -m fedlccf_prototype.orchestrator.run_simulation --rounds 5 --port 8000 --clean-logs --sparse-upload
```

### 5.2. Chạy mô phỏng đầy đủ (Full 20 Rounds — Cấu hình chuẩn Fed-LCCF Optimized)
```powershell
.\.venv\Scripts\python.exe -m fedlccf_prototype.orchestrator.run_simulation --rounds 20 --port 8000 --clean-logs --sparse-upload
```

Kết quả mong đợi sau 20 vòng khớp chính xác với `benchmark.py`:
- **Global RMSE**: `0.9220` (`0.921975`) | **Global MAE**: `0.7189` (`0.718871`)
- **Client 4 (Cold-Start) RMSE**: `0.9273` | **MAE**: `0.7227`

### 5.3. Bảng tham số CLI của `run_simulation.py`

| Tham số | Giá trị mặc định | Mô tả chi tiết |
| :--- | :---: | :--- |
| `--rounds` | `20` | Tổng số vòng học liên hiệp (Rounds). |
| `--clients` | `4` | Số lượng client worker đồng thời (`1..4`). |
| `--mode` | `full` | `full` (Server + Clients), `server-only`, `clients-only`, hoặc `dry-run`. |
| `--host` | `127.0.0.1` | Địa chỉ IP máy chủ FastAPI lắng nghe. |
| `--port` | `8000` | Cổng TCP máy chủ FastAPI lắng nghe. |
| `--server-url` | `None` | URL máy chủ cho các client (mặc định ghép từ `--host` và `--port`). |
| `--epochs` | `5` | Số epoch SGD cục bộ mỗi vòng trên mỗi client. |
| `--lr` | `0.01` | Tốc độ học SGD ban đầu ($\eta_0$). |
| `--lr-decay` | `0.89` | Hệ số suy giảm tốc độ học theo mỗi vòng ($\eta_t = \eta_0 \cdot 0.89^{t-1}$). |
| `--latent-dim` | `32` | Số chiều ẩn ($d$) của ma trận đặc trưng. |
| `--init-scale` | `0.01` | Độ lệch chuẩn khởi tạo Gaussian $V^{(0)}$ và các ma trận ẩn. |
| `--gamma` | `10.0` | Tham số co rút cộng đồng Leiden cho $v_i$ ở Phase 3. |
| `--gamma-decay` | `0.88` | Hệ số suy giảm $\gamma$ qua từng vòng Phase 3. |
| `--bias-gamma` | `4.0` | Tham số co rút cộng đồng Leiden cho thiên lệch vật phẩm $b_i$. |
| `--use-biases` / `--no-biases` | `True` | Bật/tắt Biased MF ($\mu_k + b_u + b_i + u_u^T v_i$). |
| `--lambda-anchor` | `0.02` | Hệ số phạt neo giữ tâm cụm cộng đồng trong Phase 3. |
| `--no-user-community-bias` | `False` | Tắt tham số cục bộ $B_{u,c}$ (mặc định đang bật). |
| `--fedprox-mu` | `0.02` | Hệ số phạt gần kề FedProx ($\mu_{\text{prox}}$) chống Client Drift. |
| `--leiden-objective` | `rb` | Hàm mục tiêu Leiden: `modularity`, `rb` (`RBConfiguration`), hoặc `cpm`. |
| `--leiden-resolution` | `1.5` | Tham số phân giải cho Leiden `rb` / `cpm`. |
| `--leiden-iterations` | `5` | Số vòng lặp tinh chỉnh thuật toán Leiden. |
| `--recluster-interval` | `5` | Tái phân cụm động mỗi $N$ vòng sau Round 5 (VD: Round 5, 10, 15). Truyền `0` để tắt. |
| `--server-optimizer` | `fedavgm` | Bộ tối ưu phía Server: `fedavg`, `fedavgm`, hoặc `fedadam`. |
| `--server-momentum` | `0.25` | Động lượng cho `fedavgm`. |
| `--sparse-upload` | `False` | Chỉ tải lên server các hàng vật phẩm có quan sát ($n_{k,i} > 0$), giảm ~76% JSON payload cho Client 4. |
| `--dp-sigma` | `0.0` | Độ lệch chuẩn nhiễu Gaussian cho Differential Privacy (`0.0` = tắt DP). |
| `--dp-clip-norm` | `None` | Ngưỡng cắt chuẩn L2 (ví dụ `1.0`) khi bật Differential Privacy. |
| `--seed` | `42` | Seed ngẫu nhiên cho Server (Client $k$ tự nhận `seed + k`: `43, 44, 45, 46`). |
| `--clean-logs` | `False` | Xóa sạch log và telemetry JSON cũ trong `orchestrator/logs/` trước khi chạy. |

### 5.4. Chạy Benchmark 7 mô hình, Ablation & DP Sweep
```powershell
.\.venv\Scripts\python.exe -m fedlccf_prototype.orchestrator.benchmark
```
Lệnh này xuất ra:
- `fedlccf_prototype/benchmark_results.csv` (60 dòng tương thích chuẩn E2E)
- `fedlccf_prototype/benchmark_full_results.csv` (102 dòng đầy đủ 7 mô hình + Cold/Rare RMSE)
- `fedlccf_prototype/ablation_summary.json` (7 mô hình, Ablation 4 biến thể, DP Sweep, Leiden & Bandwidth)
- `fedlccf_prototype/convergence_plot.png` (biểu đồ hội tụ 300 DPI)

---

## 6. Bước 3: Chạy Mô Phỏng Bằng Docker Desktop & Docker Compose

### 6.1. Khởi động Docker Desktop
Đảm bảo Docker Engine đang ở trạng thái **Running**.

### 6.2. Khởi chạy toàn bộ mô phỏng 5 containers (Server + 4 Clients)
Tại thư mục `fedlccf_prototype/`:
```bash
cd fedlccf_prototype
docker compose --profile full up --build
```
Khi chạy lệnh này:
1. Container `fedlccf-server` khởi động với đầy đủ cấu hình tối ưu (`--leiden-objective rb --leiden-resolution 1.5 --recluster-interval 5 --server-optimizer fedavgm --server-momentum 0.25 --bias-gamma 4.0`).
2. Healthcheck kiểm tra `/health` đến khi `healthy`.
3. 4 containers `fedlccf-client-1` .. `fedlccf-client-4` tự động khởi chạy với seed riêng biệt (`43, 44, 45, 46`), sử dụng `--test_db_path /app/fedlccf_prototype/data/client_{k}_test.db`, `--sparse_upload`, và ghi telemetry ra `/app/fedlccf_prototype/orchestrator/logs/client_{k}_telemetry.json`.

### 6.3. Chạy riêng lẻ Server bằng Docker
```bash
docker compose up -d server
docker compose logs -f server
```
Sau đó chạy thủ công từng client trên máy chủ hoặc máy trạm khác:
```bash
python -m fedlccf_prototype.client_ml.client_agent \
  --client-id 1 \
  --db-path fedlccf_prototype/data/client_1.db \
  --test-db-path fedlccf_prototype/data/client_1_test.db \
  --telemetry-out fedlccf_prototype/orchestrator/logs/client_1_telemetry.json \
  --server-url http://127.0.0.1:8000 \
  --rounds 20 --epochs-per-round 5 --lr 0.01 --lr-decay 0.89 \
  --fedprox-mu 0.02 --sparse-upload --seed 43
```

### 6.4. Dừng và dọn dẹp Containers
```bash
docker compose --profile full down
```

---

## 7. Kiểm Tra Logs, Telemetry & Giám Sát Trạng Thái Hệ Thống

### 7.1. Cấu trúc thư mục Logs & Telemetry
Tất cả tệp nhật ký và chỉ số hội tụ được lưu tại `fedlccf_prototype/orchestrator/logs/`:
- `orchestrator.log`: Tiến trình điều phối, rào cản barrier và tóm tắt RMSE/MAE từng vòng.
- `server.log`: Yêu cầu HTTP, tổng hợp FedAvgM, các sự kiện Leiden Round 5 / Round 10 / Round 15 và Dual Shrinkage.
- `client_1.log` .. `client_4.log`: Quá trình huấn luyện cục bộ và kết quả đánh giá trên `client_{k}_test.db`.
- `client_1_telemetry.json` .. `client_4_telemetry.json`: JSON chứa `train_loss`, `test_rmse`, `test_mae`, `cold_rmse`, `upload_bytes`, `download_bytes`, thời gian train/network từng vòng.
- `simulation_metrics.json`: File tổng hợp toàn phiên (Global RMSE/MAE tính trực tiếp từ telemetry 4 client mà không mở `test.db`).

### 7.2. Thăm dò trực tiếp qua REST API
```bash
# 1. Health Probe
curl -s http://127.0.0.1:8000/health

# 2. Round Barrier Status
curl -s http://127.0.0.1:8000/api/v1/fl/round_status

# 3. Kiểm tra Global Factors Round 1
curl -s "http://127.0.0.1:8000/api/v1/fl/get_global_factors/1?poll=true" | head -c 200
```

---

## 8. Khắc Phục Sự Cố Thường Gặp (Troubleshooting)

### 8.1. Lỗi xung đột cổng 8000 (`Address already in use` / `WinError 10048`)
- Đổi cổng linh hoạt: `python -m fedlccf_prototype.orchestrator.run_simulation --rounds 20 --port 8080 --clean-logs --sparse-upload`
- Hoặc tắt tiến trình cũ trên Windows:
  ```powershell
  netstat -ano | findstr :8000
  taskkill /PID <PID> /F
  ```

### 8.2. Lỗi thiếu tệp SQLite (`client_1.db` hoặc `client_1_test.db`)
Chạy lại bước tiền xử lý dữ liệu để sinh đủ 4 DB huấn luyện và 4 DB kiểm thử:
```bash
python fedlccf_prototype/data/preprocess_data.py
```

### 8.3. Lỗi chạy nhầm thư mục gốc trên Windows
Luôn đảm bảo đang đứng tại `D:\IS211-FedLCCF` trước khi chạy `python -m fedlccf_prototype...` để `sys.path` trỏ đúng mã nguồn dự án.
