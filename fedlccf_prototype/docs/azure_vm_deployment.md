# Hướng Dẫn Triển Khai Fed-LCCF Trên Azure Virtual Machine (Ubuntu 22.04 LTS)

Tài liệu này cung cấp hướng dẫn chi tiết, từng bước từ thiết lập hạ tầng đám mây Microsoft Azure (mô hình 1 Server VM + 4 Client VMs phân tán thực tế), cấu hình máy chủ ảo Ubuntu Server 22.04 LTS, triển khai Central Aggregation Server chạy vĩnh viễn dưới dạng `systemd` service (hoặc Docker), cho đến việc phân phối dữ liệu cô lập (`client_{k}.db` & `client_{k}_test.db` — **tuyệt đối không cấp `test.db` chung cho Client VM**), kết nối các Client Agent từ xa qua mạng Internet với các chuẩn mực bảo mật cao cấp và thu thập telemetry.

---

## Mục Lục
1. [Tổng Quan Kiến Trúc Triển Khai Phân Tán 4-VM](#1-tổng-quan-kiến-trúc-triển-khai-phân-tán-4-vm)
2. [Bước 1: Khởi Tạo Azure Virtual Machine](#2-bước-1-khởi-tạo-azure-virtual-machine)
3. [Bước 2: Cấu Hình Network Security Group (NSG)](#3-bước-2-cấu-hình-network-security-group-nsg)
4. [Bước 3: Cài Đặt Môi Trường Máy Chủ (VM Provisioning)](#4-bước-3-cài-đặt-môi-trường-máy-chủ-vm-provisioning)
5. [Bước 4: Triển Khai Central Server Dưới Dạng Systemd Service](#5-bước-4-triển-khai-central-server-dưới-dạng-systemd-service)
6. [Bước 5: Phân Phối Dữ Liệu Cô Lập & Kết Nối 4 Client VMs Từ Xa](#6-bước-5-phân-phối-dữ-liệu-cô-lập--kết-nối-4-client-vms-từ-xa)
7. [Bước 6: Tùy Chọn Triển Khai Bằng Docker Compose Trên Azure VM](#7-bước-6-tùy-chọn-triển-khai-bằng-docker-compose-trên-azure-vm)
8. [Bước 7: Khuyến Nghị Bảo Mật Nâng Cao (UFW & Nginx SSL/TLS)](#8-bước-7-khuyến-nghị-bảo-mật-nâng-cao-ufw--nginx-ssltls)
9. [Tổng Kết & Checklist Sẵn Sàng 4-VM](#9-tổng-kết--checklist-sẵn-sàng-4-vm)

---

## 1. Tổng Quan Kiến Trúc Triển Khai Phân Tán 4-VM

Trong mô hình triển khai thực tế đa nút của **Fed-LCCF**:
- **Central Aggregation Server (Azure VM Trung Tâm)** chạy FastAPI trên cổng `8000` (hoặc sau Nginx HTTPS `443`), thực hiện:
  - Điều phối rào cản đồng bộ 4/4 Client mỗi vòng (`RoundBarrierManager`).
  - Tổng hợp trọng số vật phẩm bằng **FedAvgM** (`--server-optimizer fedavgm`, `--server-momentum 0.25`).
  - Chạy **Leiden RBConfiguration** động (`--leiden-objective rb`, `--leiden-resolution 1.5`, tái phân cụm mỗi 5 vòng tại Round 5, 10, 15).
  - Áp dụng **Dual Community Shrinkage** lên cả đặc trưng vật phẩm $v_i$ ($\gamma=10.0$) và thiên lệch vật phẩm $b_i$ ($\gamma_b=4.0$).
- **4 Client VMs / Máy Trạm Chi Nhánh Độc Lập**:
  - Mỗi nút Client $k \in \{1, 2, 3, 4\}$ chạy `client_agent.py` với phân mảnh riêng của mình (`client_{k}.db` để huấn luyện và `client_{k}_test.db` để tự đánh giá cục bộ).
  - **Không rò rỉ dữ liệu liên chi nhánh**: VM của Client $k$ **không lưu `test.db` dùng chung** và **không lưu `client_{j}.db` ($j \neq k$)**.
- **Nguyên Tắc Bảo Mật Quyền Riêng Tư (Strict Privacy Boundary)**:
  - $\mu_k$, $b_u$, $U_k \in \mathbb{R}^{943 \times 32}$ và $B_{u,c}$ nằm hoàn toàn trong bộ nhớ của từng Client VM.
  - Mạng truyền thông chỉ truyền `sparse_item_factors`, `sparse_item_biases`, `sparse_item_counts` (với tùy chọn Differential Privacy `--dp-sigma` & `--dp-clip-norm`), hoàn toàn không dùng side-features.

```
+-------------------------------------------------------------------------------+
|                     MICROSOFT AZURE CLOUD (Ubuntu 22.04)                      |
|                                                                               |
|   +-----------------------------------------------------------------------+   |
|   | Azure Network Security Group (NSG)                                    |   |
|   |  - Port 22: SSH (Chỉ IP Admin) | Port 8000/443: FastAPI / Nginx HTTPS |   |
|   +-----------------------------------+-----------------------------------+   |
|                                       |                                       |
|   +-----------------------------------v-----------------------------------+   |
|   | Central Server VM (systemd: fedlccf-server.service)                   |   |
|   |  - FedAvgM (momentum=0.25) + Leiden RBConfiguration (res=1.5, R5/10/15)|  |
|   |  - Dual Shrinkage (gamma=10.0, bias_gamma=4.0, gamma_decay=0.88)      |   |
|   +-----------------------------------------------------------------------+   |
+---------------------------------------^---------------------------------------+
                                        |
                   INTERNET (HTTP / HTTPS REST API + GZip)
                                        |
         +------------------------------+------------------------------+
         |                              |                              |
+--------v--------+            +--------v--------+            +--------v--------+
| Client VM 1     |            | Client VM 2..3  |            | Client VM 4     |
| client_1.db     |            | client_{k}.db   |            | client_4.db     |
| client_1_test.db|            | client_{k}_test |            | client_4_test.db|
| Biased MF + Prox|            | Biased MF + Prox|            | Cold-Start 51.8%|
+-----------------+            +-----------------+            +-----------------+
```

---

## 2. Bước 1: Khởi Tạo Azure Virtual Machine

### 2.1. Cấu hình khuyến nghị cho Server VM (và các Client VMs nếu chạy hoàn toàn trên Cloud)
- **Resource Group**: `rg-fedlccf`
- **Region**: `Southeast Asia` (Singapore) hoặc `East Asia` (Hong Kong) để giảm độ trễ từ Việt Nam.
- **OS Image**: `Ubuntu Server 22.04 LTS - x64 Gen2`.
- **VM Sizing**:
  - Server VM: `Standard_B2s` (2 vCPUs, 4 GiB RAM) hoặc `Standard_D2s_v5` (2 vCPUs, 8 GiB RAM) cho đồ thị Leiden nhanh hơn.
  - Client VMs (nếu triển khai 4 VM client trên Azure): `Standard_B2s` hoặc `Standard_B1ms` cho mỗi chi nhánh.
- **Authentication**: `SSH public key` (`azureuser`).

### 2.2. Tạo khóa SSH & Khởi tạo nhanh bằng Azure CLI (Tham khảo)
```bash
ssh-keygen -t rsa -b 4096 -f ~/.ssh/azure_fedlccf -C "fedlccf-admin"

az login
az group create --name rg-fedlccf --location southeastasia

az vm create \
  --resource-group rg-fedlccf \
  --name vm-fedlccf-server \
  --image Ubuntu2204 \
  --size Standard_B2s \
  --admin-username azureuser \
  --ssh-key-values ~/.ssh/azure_fedlccf.pub \
  --public-ip-sku Standard
```

---

## 3. Bước 2: Cấu Hình Network Security Group (NSG)

Mở cổng SSH (`22`) cho IP quản trị và cổng FastAPI (`8000`, hoặc `443` nếu bọc Nginx HTTPS) trên NSG của `vm-fedlccf-server`:

```bash
az network nsg rule create \
  --resource-group rg-fedlccf \
  --nsg-name vm-fedlccf-serverNSG \
  --name Allow-FedLCCF-FastAPI-8000 \
  --priority 310 \
  --destination-port-ranges 8000 \
  --protocol Tcp \
  --access Allow
```

> **Khuyến nghị sản xuất**: Trong phần `Source`, chỉ định danh sách Public IP tĩnh của 4 Client VMs thay vì `Any` để hạn chế bề mặt tấn công.

---

## 4. Bước 3: Cài Đặt Môi Trường Máy Chủ (VM Provisioning)

### 4.1. Kết nối SSH và cài đặt gói hệ thống
```bash
ssh -i ~/.ssh/azure_fedlccf azureuser@<AZURE_SERVER_PUBLIC_IP>
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3 python3-pip python3-venv git build-essential curl htop
```

### 4.2. Triển khai mã nguồn và môi trường ảo Python
```bash
cd /home/azureuser
git clone https://github.com/your-org/IS211-FedLCCF.git FedLCCF
cd FedLCCF

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r fedlccf_prototype/requirements.txt
```

*(Lưu ý: Central Server VM chỉ cần mã nguồn `fedlccf_prototype/` để chạy aggregation; không cần chứa dữ liệu đánh giá của các client trên Server VM).*

---

## 5. Bước 4: Triển Khai Central Server Dưới Dạng Systemd Service

### 5.1. Tạo tệp service `/etc/systemd/system/fedlccf-server.service`
```bash
sudo nano /etc/systemd/system/fedlccf-server.service
```

Nội dung chuẩn khớp cấu hình **Fed-LCCF (optimized)**:
```ini
[Unit]
Description=Fed-LCCF FastAPI Central Aggregation Server
After=network.target

[Service]
Type=simple
User=azureuser
Group=azureuser
WorkingDirectory=/home/azureuser/FedLCCF
Environment="PYTHONPATH=/home/azureuser/FedLCCF"
Environment="PYTHONUNBUFFERED=1"
Environment="HOST=0.0.0.0"
Environment="PORT=8000"
Environment="EXPECTED_CLIENTS=4"
Environment="TOTAL_ROUNDS=20"
Environment="SEED=42"
Environment="INIT_SCALE=0.01"
Environment="GAMMA=10.0"
Environment="GAMMA_DECAY=0.88"
Environment="BIAS_GAMMA=4.0"
Environment="LEIDEN_OBJECTIVE=rb"
Environment="LEIDEN_RESOLUTION=1.5"
Environment="LEIDEN_ITERATIONS=5"
Environment="RECLUSTER_INTERVAL=5"
Environment="SERVER_OPTIMIZER=fedavgm"
Environment="SERVER_MOMENTUM=0.25"
ExecStart=/home/azureuser/FedLCCF/.venv/bin/python -m fedlccf_prototype.cloud_server.server --host 0.0.0.0 --port 8000 --clients 4 --seed 42 --init-scale 0.01 --gamma 10.0 --gamma-decay 0.88 --bias-gamma 4.0 --leiden-objective rb --leiden-resolution 1.5 --leiden-iterations 5 --recluster-interval 5 --server-optimizer fedavgm --server-momentum 0.25 --total-rounds 20
Restart=on-failure
RestartSec=5s
LimitNOFILE=65536
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

### 5.2. Kích hoạt và kiểm tra dịch vụ
```bash
sudo systemctl daemon-reload
sudo systemctl enable fedlccf-server
sudo systemctl start fedlccf-server
sudo systemctl status fedlccf-server
journalctl -u fedlccf-server -f
```

Kiểm tra từ máy ngoài:
```bash
curl http://<AZURE_SERVER_PUBLIC_IP>:8000/health
```

---

## 6. Bước 5: Phân Phối Dữ Liệu Cô Lập & Kết Nối 4 Client VMs Từ Xa

### 6.1. Nguyên tắc phân phối dữ liệu cho từng Client VM
Tại máy chuẩn bị dữ liệu (trước khi tách sang 4 VM), chạy:
```bash
python fedlccf_prototype/data/preprocess_data.py
```

Sau đó sao chép **riêng từng cặp SQLite** sang đúng máy trạm / VM tương ứng qua `scp` (tuyệt đối **không sao chép `test.db`** hay cơ sở dữ liệu của client khác sang Client VM):
- **Client VM 1**: chỉ nhận `client_1.db` và `client_1_test.db`
- **Client VM 2**: chỉ nhận `client_2.db` và `client_2_test.db`
- **Client VM 3**: chỉ nhận `client_3.db` và `client_3_test.db`
- **Client VM 4**: chỉ nhận `client_4.db` và `client_4_test.db`

Ví dụ sao chép an toàn sang Client VM 4:
```bash
scp -i ~/.ssh/azure_fedlccf \
  fedlccf_prototype/data/client_4.db \
  fedlccf_prototype/data/client_4_test.db \
  azureuser@<CLIENT_4_VM_IP>:/home/azureuser/FedLCCF/fedlccf_prototype/data/
```

### 6.2. Lệnh khởi chạy từng Client Agent từ xa
Mỗi Client VM kích hoạt `.venv` và chạy lệnh tương ứng với `--seed` tách biệt (`43, 44, 45, 46`), `--sparse-upload`, và `--telemetry-out`:

#### Client 1 (45% — 36,000 train / 9,000 test):
```bash
python -m fedlccf_prototype.client_ml.client_agent \
  --client-id 1 \
  --db-path fedlccf_prototype/data/client_1.db \
  --test-db-path fedlccf_prototype/data/client_1_test.db \
  --telemetry-out fedlccf_prototype/orchestrator/logs/client_1_telemetry.json \
  --server-url http://<AZURE_SERVER_PUBLIC_IP>:8000 \
  --rounds 20 \
  --epochs-per-round 5 \
  --lr 0.01 \
  --lr-decay 0.89 \
  --latent-dim 32 \
  --init-scale 0.01 \
  --use-biases \
  --lambda-anchor 0.02 \
  --fedprox-mu 0.02 \
  --sparse-upload \
  --seed 43
```

#### Client 2 (30% — 24,000 train / 6,004 test):
```bash
python -m fedlccf_prototype.client_ml.client_agent \
  --client-id 2 \
  --db-path fedlccf_prototype/data/client_2.db \
  --test-db-path fedlccf_prototype/data/client_2_test.db \
  --telemetry-out fedlccf_prototype/orchestrator/logs/client_2_telemetry.json \
  --server-url http://<AZURE_SERVER_PUBLIC_IP>:8000 \
  --rounds 20 \
  --epochs-per-round 5 \
  --lr 0.01 \
  --lr-decay 0.89 \
  --latent-dim 32 \
  --init-scale 0.01 \
  --use-biases \
  --lambda-anchor 0.02 \
  --fedprox-mu 0.02 \
  --sparse-upload \
  --seed 44
```

#### Client 3 (18% — 14,400 train / 3,595 test):
```bash
python -m fedlccf_prototype.client_ml.client_agent \
  --client-id 3 \
  --db-path fedlccf_prototype/data/client_3.db \
  --test-db-path fedlccf_prototype/data/client_3_test.db \
  --telemetry-out fedlccf_prototype/orchestrator/logs/client_3_telemetry.json \
  --server-url http://<AZURE_SERVER_PUBLIC_IP>:8000 \
  --rounds 20 \
  --epochs-per-round 5 \
  --lr 0.01 \
  --lr-decay 0.89 \
  --latent-dim 32 \
  --init-scale 0.01 \
  --use-biases \
  --lambda-anchor 0.02 \
  --fedprox-mu 0.02 \
  --sparse-upload \
  --seed 45
```

#### Client 4 (7% Cold-Start — 5,600 train / 1,401 test):
```bash
python -m fedlccf_prototype.client_ml.client_agent \
  --client-id 4 \
  --db-path fedlccf_prototype/data/client_4.db \
  --test-db-path fedlccf_prototype/data/client_4_test.db \
  --telemetry-out fedlccf_prototype/orchestrator/logs/client_4_telemetry.json \
  --server-url http://<AZURE_SERVER_PUBLIC_IP>:8000 \
  --rounds 20 \
  --epochs-per-round 5 \
  --lr 0.01 \
  --lr-decay 0.89 \
  --latent-dim 32 \
  --init-scale 0.01 \
  --use-biases \
  --lambda-anchor 0.02 \
  --fedprox-mu 0.02 \
  --sparse-upload \
  --seed 46
```

*(Tùy chọn Differential Privacy: thêm `--dp-sigma 0.02 --dp-clip-norm 1.0` vào cả 4 Client nếu muốn bật bảo mật vi phân khi gửi $v_i$ và $b_i$ qua Internet).*

### 6.3. Kiểm thử 4 Clients đồng thời từ 1 máy bằng Orchestrator (Chế độ `clients-only`)
```bash
python -m fedlccf_prototype.orchestrator.run_simulation \
  --mode clients-only \
  --server-url http://<AZURE_SERVER_PUBLIC_IP>:8000 \
  --rounds 20 \
  --clients 4 \
  --sparse-upload \
  --clean-logs
```

Sau khi hoàn tất, `simulation_metrics.json` và `client_{1..4}_telemetry.json` sẽ ghi nhận đầy đủ độ chính xác và lượng byte truyền qua mạng của từng vòng.

---

## 7. Bước 6: Tùy Chọn Triển Khai Bằng Docker Compose Trên Azure VM

```bash
sudo apt update
sudo apt install -y docker.io docker-compose-v2
sudo usermod -aG docker $USER
# Đăng xuất SSH và đăng nhập lại

cd /home/azureuser/FedLCCF/fedlccf_prototype
docker compose up -d server
docker compose ps
docker compose logs -f server
```

Container `fedlccf-server` đã được cấu hình sẵn toàn bộ cờ tối ưu (`--leiden-objective rb`, `--leiden-resolution 1.5`, `--recluster-interval 5`, `--server-optimizer fedavgm`, `--bias-gamma 4.0`) và tự động khởi động lại qua `restart: unless-stopped`.

---

## 8. Bước 7: Khuyến Nghị Bảo Mật Nâng Cao (UFW & Nginx SSL/TLS)

### 8.1. Tường lửa UFW trên Ubuntu VM
```bash
sudo ufw default deny incoming
sudo ufw default allow outgoing
sudo ufw allow 22/tcp
# Chỉ cho phép IP của 4 Client VMs truy cập cổng 8000:
sudo ufw allow from <CLIENT_1_IP> to any port 8000 proto tcp
sudo ufw allow from <CLIENT_2_IP> to any port 8000 proto tcp
sudo ufw allow from <CLIENT_3_IP> to any port 8000 proto tcp
sudo ufw allow from <CLIENT_4_IP> to any port 8000 proto tcp
sudo ufw enable
```

### 8.2. Nginx Reverse Proxy + Let's Encrypt HTTPS
```bash
sudo apt install -y nginx certbot python3-certbot-nginx
```
Cấu hình `/etc/nginx/sites-available/fedlccf` (tăng `client_max_body_size 50M;` để hỗ trợ cả dense lẫn sparse payload, timeout `300s`), kích hoạt virtual host và cấp chứng chỉ `sudo certbot --nginx -d your-domain.com`. Sau đó cập nhật `--server-url https://your-domain.com` ở các Client VM.

---

## 9. Tổng Kết & Checklist Sẵn Sàng 4-VM

- [x] Azure VM Server mở cổng `22` và `8000` (hoặc `443` qua Nginx TLS) trên Azure NSG & UFW.
- [x] Dịch vụ `fedlccf-server.service` chạy ổn định với đầy đủ cờ tối ưu (`rb`, `res=1.5`, `recluster-interval=5`, `fedavgm`, `gamma=10.0`, `bias-gamma=4.0`).
- [x] Lệnh `curl http://<AZURE_SERVER_PUBLIC_IP>:8000/health` trả về HTTP `200 OK`.
- [x] Mỗi Client VM $k$ chỉ chứa `client_{k}.db` và `client_{k}_test.db` (tuyệt đối không có `test.db` chung hay DB của chi nhánh khác).
- [x] Mỗi Client ghi telemetry ra `client_{k}_telemetry.json` và đạt hội tụ nhất quán (`Global RMSE ~0.9220`, `Client 4 RMSE ~0.9273`) sau 20 vòng.
