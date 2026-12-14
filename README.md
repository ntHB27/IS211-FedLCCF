# Fed-LCCF: Privacy-Preserving Federated Recommendation System with Leiden Community Clustering

> **Đồ án môn học**: Điện toán đám mây & Hệ thống phân tán (IS211 / DDBR1101)  
> **Thành viên**: Nguyễn Phú Toàn, Nguyễn Trần Hoài Bảo  
> **Tài liệu tham chiếu**: Tokala, Enduri, & Lakshmi, *Leveraging Leiden communities for enhanced collaborative filtering with matrix factorization techniques* (Scientific Reports, Nature Portfolio, 2026).

---

## 1. Giới Thiệu Đề Tài

Hệ thống **Fed-LCCF** mô phỏng bài toán gợi ý phim phân tán trên tập dữ liệu **MovieLens 100K** (80,000 train / 20,000 test, 943 người dùng không giao thoa qua 4 nút chi nhánh: **45% / 30% / 18% / 7%**). Thay vì tập trung dữ liệu đánh giá thô về máy chủ trung tâm, hệ thống kết hợp **Biased Matrix Factorization liên kết**, **phân cụm đồ thị Leiden động (RBConfiguration)**, **Dual Community Shrinkage**, và **tối ưu hóa chống Client Drift (FedProx + FedAvgM + LR Decay)** để giải quyết 4 thách thức:

1. **Bảo vệ quyền riêng tư tuyệt đối (Strict Rating-Only Privacy Boundary)**:
   - Chỉ sử dụng ma trận tương tác thưa `(user_id, item_id, rating)`, hoàn toàn không dùng thuộc tính phụ trợ (`item_mapping.json`, thể loại, tiêu đề, thông tin nhân khẩu học).
   - Các tham số cá nhân hóa gồm độ lệch toàn cục cục bộ ($\mu_k$), thiên lệch người dùng ($b_u$), ma trận ẩn người dùng ($U_k \in \mathbb{R}^{943 \times 32}$) và độ lệch tương thích cụm người dùng–cộng đồng ($B_{u,c}$) **được giữ bí mật 100% tại Client**, không bao giờ xuất hiện trong payload mạng hay bộ nhớ Server.
   - Chỉ đồng bộ ma trận đặc trưng vật phẩm ($V_k$), thiên lệch vật phẩm ($b_{i,k}$), và số lượt tương tác ($n_k$), hỗ trợ **Sparse Upload** và **Differential Privacy (L2 Clipping + Gaussian Noise)**.
2. **Dữ liệu phi đồng nhất (Non-IID) & Client Drift**:
   - Kết hợp **Adaptive L2 Regularization** ($\lambda_k \in \{0.01, 0.02, 0.05, 0.10\}$), **FedProx** ($\mu_{\text{prox}} = 0.02$), **Exponential LR Decay** (`0.89`), và **Server FedAvgM** (`momentum=0.25`).
3. **Khởi tạo lạnh & Thưa dữ liệu (Cold-Start & Sparsity)**:
   - Client 4 chỉ chiếm 7% dữ liệu (5,600 ratings) và thiếu **871/1,682 phim (51.8%)**. Cơ chế **Dual Empirical Bayes Community Shrinkage** trên cả $v_i$ ($\gamma=10.0$) và $b_i$ ($\gamma_b=4.0$) kéo đặc trưng các phim ít tương tác về tâm cụm cộng đồng Leiden ($\mu_c^V, \mu_c^b$).
4. **Tính nhất quán suy luận & Sẵn sàng phân tán 4-VM**:
   - Tách biệt hoàn toàn vùng đệm suy luận (`global_factors` / `global_biases`) và vùng đệm huấn luyện (`training_factors` / `training_biases`) để việc neo giữ centroid (`anchor_unobserved_items_to_centroids`) không bao giờ ghi đè trọng số đã học trong lúc đánh giá.
   - Mỗi Client tự đánh giá độc lập trên phân mảnh kiểm thử cục bộ (`client_{k}_test.db`) mà **không cần truy cập `test.db` dùng chung**, đồng thời ghi nhận đầy đủ telemetry băng thông và độ chính xác theo từng vòng.

---

## 2. Kiến Trúc Hệ Thống & Thuật Toán Tối Ưu

```
                  +--------------------------------------------------+
                  |        FastAPI Central Server (:8000)            |
                  |  - Async Round Barrier (4/4 Clients)             |
                  |  - Server Optimizer: FedAvgM (momentum=0.25)     |
                  |  - Leiden RBConfiguration (res=1.5, R5/R10/R15)  |
                  |  - Dual Community Shrinkage (v_i & b_i)          |
                  +------------------------+-------------------------+
                                           ^
      +------------------------------------+------------------------------------+
      | HTTP POST /api/v1/fl/upload_factors (Sparse: v_i, b_i, n_k; NO U_k, b_u)|
      | HTTP GET  /api/v1/fl/get_global_factors/{round} (GZip)                  |
      v                                    v                                    v
+--------------------+           +--------------------+           +--------------------+
|     Client 1       |           |     Client 2..3    |           |     Client 4       |
|  45% (36k / 9,000) |           |  30% & 18% Splits  |           |  7% (5.6k / 1,401) |
| client_1.db        |           | client_{k}.db      |           | client_4.db        |
| client_1_test.db   |           | client_{k}_test.db |           | client_4_test.db   |
| Local: mu_1,b_u,U_1|           | Local: mu_k,b_u,U_k|           | Cold-Start (51.8%) |
+--------------------+           +--------------------+           +--------------------+
```

### Mô hình dự đoán Biased MF + Private Community Offset
$$\hat{r}_{ui} = \text{clip}_{[1, 5]}\Big(\mu_k + b_u + b_i + u_u^T v_i + B_{u, C(i)}\Big)$$

### Chu trình 3 Giai Đoạn (20 Communication Rounds, 5 Epochs/Round)
* **Giai đoạn 1 — Warm-up Biased FL (Vòng 1 – 5)**: Server phát $V^{(0)} \sim \mathcal{N}(0, 0.01^2)$. Các Client huấn luyện Biased MF bằng SGD với FedProx ($\mu=0.02$) và LR decay (`0.89`). Server tổng hợp bằng FedAvgM (`momentum=0.25`).
* **Giai đoạn 2 & Tái phân cụm động — Leiden RBConfiguration (Vòng 5, 10, 15)**: Server dựng đồ thị $k$-NN ($k=20$) theo độ tương đồng Cosine đã chuẩn hóa tâm trên `raw_factors`, chạy `leidenalg.RBConfigurationVertexPartition` ($\text{resolution}=1.5, \text{n\_iterations}=5$). Tại Vòng 5 phát hiện 8 cộng đồng ($\text{Modularity}=0.5410$), Vòng 10 điều chỉnh thành 13 cộng đồng ($\text{Modularity}=0.5226$), và Vòng 15 đạt 16 cộng đồng ($\text{Modularity}=0.4699$). Khi phân cụm thay đổi, Client tự động ánh xạ bảo toàn ma trận $B_{u,c}$ theo tỷ lệ giao thoa item $P(c_{\text{old}} \mid c_{\text{new}})$.
* **Giai đoạn 3 — Dual Community Shrinkage (Vòng 6 – 20)**:
  $$v_i^{(t)} = \frac{N_i}{N_i + \gamma_t} v_{i,\text{raw}}^{(t)} + \frac{\gamma_t}{N_i + \gamma_t} \mu_{C(i)}^V, \qquad b_i^{(t)} = \frac{N_i}{N_i + \gamma_{b,t}} b_{i,\text{raw}}^{(t)} + \frac{\gamma_{b,t}}{N_i + \gamma_{b,t}} \mu_{C(i)}^b$$
  với $\gamma_0 = 10.0$, $\gamma_{b,0} = 4.0$ và suy giảm theo vòng $\gamma_t = \gamma_0 \cdot 0.88^{\max(0, t-6)}$.

---

## 3. Cấu Trúc Mã Nguồn

```
IS211-FedLCCF/
├── data/
│   ├── preprocess_data.py        # Chia 80/20, phân mảnh MILP Non-IID + client_{1..4}_test.db
│   ├── client_data_loader.py     # Đọc SQLite WAL & ma trận thưa CSR
│   └── movie_catalog.py          # Đọc danh mục phim từ item_mapping.json
├── client_ml/
│   ├── local_mf.py               # Biased MF, FedProx, LR decay, DP (V + counts), B_{u,c} remap, tách global/train buffers
│   ├── client_agent.py           # HTTP REST worker, sparse upload, đánh giá client_{k}_test.db & telemetry
│   └── store_api.py              # API gợi ý cá nhân hóa tại rạp (giữ U, b_u cục bộ)
├── cloud_server/
│   ├── server.py                 # FastAPI endpoints (/health, /upload_factors, /get_global_factors, /round_status, /web)
│   ├── barrier.py                # Async Round Barrier (4/4 clients)
│   ├── aggregator.py             # FedAvg/FedAvgM/FedAdam, Dual Shrinkage, Dynamic Re-clustering
│   ├── leiden_engine.py          # k-NN Cosine Graph & Leiden (Modularity / RBConfiguration / CPM)
│   └── recommend_api.py          # Public Recommendation API (/api/v1/model/*) cho CineFed
├── orchestrator/
│   ├── baselines.py              # Centralized LCCF (Base Paper) & Centralized Biased MF
│   ├── evaluator.py              # Đánh giá RMSE/MAE/Cold/Rare với [1.0, 5.0] clipping
│   ├── benchmark.py              # Benchmark 7 mô hình, Ablation 4 biến thể, DP sweep, vẽ biểu đồ 300 DPI
│   ├── dp_sweep.py               # Đo Privacy-Utility & Membership-Attack AUC (V + item counts)
│   └── run_simulation.py         # Điều phối đa tiến trình & tổng hợp simulation_metrics.json
├── web/                          # CineFed Web Demo (gợi ý phim công khai & cá nhân hóa tại rạp)
├── docs/
│   ├── local_execution.md        # Hướng dẫn chạy Python venv & Docker Compose
│   └── azure_vm_deployment.md    # Hướng dẫn triển khai phân tán 4-VM trên Azure
├── docker-compose.yml            # Container hóa 1 Server + 4 Clients (tách seed & client_{k}_test.db)
├── Dockerfile                    # Container base Python 3.12-slim
├── benchmark_results.csv         # Kết quả 3 kịch bản chuẩn (60 dòng)
├── benchmark_full_results.csv    # Kết quả đầy đủ 7 mô hình (102 dòng)
├── ablation_summary.json         # Số liệu tổng hợp Benchmark, Ablation, DP & Bandwidth
├── convergence_plot.png          # Biểu đồ hội tụ 300 DPI
└── README.md
```

---

## 4. Kết Quả Thực Nghiệm Tái Lập (Unified 80k/20k Split, Round 20)

Tất cả số liệu dưới đây được sinh trực tiếp từ `python -m orchestrator.benchmark` và khớp chính xác với `ablation_summary.json` và `benchmark_full_results.csv`.

### 4.1. So Sánh Toàn Diện 7 Mô Hình (`all_models_comparison`)

| Mô hình | Client 1 (45%)<br>RMSE (MAE) | Client 2 (30%)<br>RMSE (MAE) | Client 3 (18%)<br>RMSE (MAE) | Client 4 (7% Cold-Start)<br>RMSE (MAE) | Global Test Set<br>RMSE (MAE) | Cold-Item<br>RMSE | Rare-Item<br>RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Centralized LCCF (Base Paper)** | 0.8842 (0.6928) | 0.9252 (0.7236) | 0.9624 (0.7510) | 0.9214 (0.7177) | 0.9136 (0.7142) | 1.2543 | 1.1719 |
| **2. Centralized Biased MF** | 0.8909 (0.6987) | 0.9238 (0.7272) | 0.9607 (0.7519) | 0.9291 (0.7258) | 0.9164 (0.7187) | 1.1527 | 1.0869 |
| **3. Local Only (Pure MF)** | 1.0856 (0.8398) | 1.0472 (0.8172) | 1.0705 (0.8364) | 1.0445 (0.8144) | 1.0686 (0.8306) | 1.5595 | 1.3296 |
| **4. Vanilla FedAvg (Pure MF)** | 1.0063 (0.7733) | 1.0026 (0.7840) | 1.0127 (0.7890) | 0.9443 (0.7384) | 1.0021 (0.7769) | 1.2403 | 1.1558 |
| **5. Biased FedAvg** | 1.0095 (0.7820) | 0.9927 (0.7714) | 1.0116 (0.7839) | 0.9337 (0.7253) | 0.9997 (0.7752) | 1.1516 | 1.0849 |
| **6. Fed-LCCF (old)** | **0.8996** (**0.7000**) | 0.9272 (0.7299) | 0.9797 (0.7708) | 0.9456 (0.7422) | 0.9260 (0.7246) | 1.1577 | 1.1497 |
| **7. Fed-LCCF (optimized)** | 0.9030 (0.7039) | **0.9221** (**0.7214**) | **0.9657** (**0.7506**) | **0.9273** (**0.7227**) | **0.9220** (**0.7189**) | **1.1357** | **1.0684** |

> **Nhận xét chính**:
> - `Fed-LCCF (optimized)` vượt trội hoàn toàn mọi mô hình liên kết khác trên **Global RMSE (`0.9220`)**, **Global MAE (`0.7189`)**, **Client 4 RMSE (`0.9273`)**, **Cold-Item RMSE (`1.1357`)**, và **Rare-Item RMSE (`1.0684`)** — thậm chí tiệm cận sát `Centralized Biased MF` (`0.9164`) và vượt qua `Centralized Biased MF` trên Client 2 (`0.9221` vs `0.9238`), Client 4 (`0.9273` vs `0.9291`), Cold-Item (`1.1357` vs `1.1527`) và Rare-Item (`1.0684` vs `1.0869`) mà vẫn bảo toàn 100% quyền riêng tư dữ liệu người dùng.
> - So với `Fed-LCCF (old)`, phiên bản tối ưu giảm Global RMSE từ `0.9260` xuống `0.9220`, Client 4 RMSE từ `0.9456` xuống `0.9273` (-0.0183), Rare-Item RMSE từ `1.1497` xuống `1.0684` (-0.0813).

### 4.2. Nghiên Cứu Triệt Tiêu: Leiden Shrinkage vs. $B_{u,c}$ (`shrinkage_vs_buc_ablation`)

Đánh giá trên cùng nền tảng Biased MF + FedProx + FedAvgM + LR Decay + Leiden RBConfiguration:

| Biến thể Ablation | Client 1<br>RMSE (MAE) | Client 2<br>RMSE (MAE) | Client 3<br>RMSE (MAE) | Client 4 (Cold-Start)<br>RMSE (MAE) | Global<br>RMSE (MAE) | Cold / Rare<br>RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Backbone only** (No Shrinkage, No $B_{u,c}$) | 0.9014 (0.7022) | 0.9217 (0.7210) | 0.9619 (0.7472) | 0.9337 (0.7278) | 0.9209 (0.7177) | 1.1223 / 1.0620 |
| **2. Leiden Shrinkage only** ($\gamma=10, \gamma_b=4$) | **0.9000** (**0.7018**) | 0.9210 (0.7209) | **0.9615** (0.7473) | 0.9336 (0.7280) | **0.9200** (**0.7175**) | 1.1242 / **1.0596** |
| **3. $B_{u,c}$ only** (No Shrinkage) | 0.9039 (0.7043) | **0.9208** (**0.7198**) | 0.9648 (0.7496) | 0.9295 (0.7254) | 0.9219 (0.7186) | 1.1232 / 1.0673 |
| **4. Combined (Leiden Shrinkage + $B_{u,c}$)** | 0.9030 (0.7039) | 0.9221 (0.7214) | 0.9657 (0.7506) | **0.9273** (**0.7227**) | 0.9220 (0.7189) | 1.1357 / 1.0684 |

> **Phân tích đóng góp**: **Leiden Shrinkage** đơn lẻ giúp tối ưu Global RMSE tốt nhất (`0.9200`) và Rare-Item RMSE (`1.0596`), trong khi **$B_{u,c}$** cải thiện mạnh Client 4 thưa dữ liệu (`0.9295` đơn lẻ, và đạt mức tốt nhất **`0.9273`** khi kết hợp cùng Leiden Shrinkage).

### 4.3. Đánh Giá Differential Privacy (`differential_privacy_sweep`, Clip Norm $C = 1.0$)

| Nhiễu Gaussian ($\sigma_{\text{DP}}$) | Clip Norm | Client 1<br>RMSE (MAE) | Client 2<br>RMSE (MAE) | Client 3<br>RMSE (MAE) | Client 4<br>RMSE (MAE) | Global<br>RMSE (MAE) | Cold / Rare<br>RMSE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.00` (Không DP) | — | 0.9030 (0.7039) | 0.9221 (0.7214) | 0.9657 (0.7506) | 0.9273 (0.7227) | 0.9220 (0.7189) | 1.1357 / 1.0684 |
| `0.01` | `1.0` | 0.9003 (0.7025) | 0.9210 (0.7240) | 0.9624 (0.7483) | 0.9356 (0.7295) | 0.9204 (0.7191) | 1.1376 / 1.0612 |
| `0.02` | `1.0` | 0.9060 (0.7069) | 0.9288 (0.7292) | 0.9633 (0.7494) | 0.9287 (0.7260) | 0.9250 (0.7226) | 1.1115 / 1.0557 |
| `0.05` | `1.0` | 0.9299 (0.7242) | 0.9491 (0.7461) | 0.9761 (0.7603) | 0.9360 (0.7339) | 0.9446 (0.7380) | 1.1409 / 1.0881 |
| `0.10` | `1.0` | 0.9454 (0.7363) | 0.9668 (0.7598) | 0.9962 (0.7778) | 0.9480 (0.7445) | 0.9613 (0.7514) | 1.1370 / 1.0958 |

### 4.4. Xác Minh Thực Thi Phân Tán Đa Tiến Trình & Telemetry Mạng (`run_simulation.py`)

Khi chạy 1 Server + 4 tiến trình `client_agent.py` độc lập trong 20 vòng (`--sparse-upload`), mỗi client tự đánh giá trên `client_{k}_test.db` mà **không mở `test.db`**:

- **Tương đương hội tụ tuyệt đối (Parity với `benchmark.py`)**:
  - **Global Test (20,000 ratings)**: RMSE = `0.9220` (`0.921975`), MAE = `0.7189` (`0.718871`).
  - **Client 1 (9,000 ratings)**: RMSE = `0.9030`, MAE = `0.7039`.
  - **Client 2 (6,004 ratings)**: RMSE = `0.9221`, MAE = `0.7214`.
  - **Client 3 (3,595 ratings)**: RMSE = `0.9657`, MAE = `0.7506`.
  - **Client 4 (1,401 ratings)**: RMSE = `0.9273`, MAE = `0.7227`.
- **Hiệu quả băng thông (Client 4 Sparse Upload & Telemetry 20 vòng)**:
  - Client 4 Round-1 payload: `599,587 B` (Sparse JSON) so với `2,537,646 B` (Legacy Dense JSON) — **giảm 76.37%**; khi nén GZip còn `246,173 B` (**giảm 90.30%**).
  - Tổng lưu lượng 20 vòng (4 Clients): Upload `73,653,124 B` (~70.24 MB), Download `174,514,172 B` (~166.43 MB), thời gian chạy toàn phiên `28.12s`.

### 4.5. Thực Nghiệm Cụm Phân Tán Thực Tế Trên 5 Azure VMs (WAN Multi-Region)

Thay vì chỉ mô phỏng nhiều tiến trình trên 1 máy, hệ thống đã được triển khai cô lập hoàn toàn trên **5 Azure VMs tách biệt** (Server VM không chứa `client_{k}.db` hay `test.db`; mỗi Client VM chỉ giữ đúng `client_{k}.db` và `client_{k}_test.db` của riêng mình):

| Node | Azure VM & Region | Cấu hình | Public IP | HTTP RTT → Server (`japaneast`) |
| :--- | :--- | :--- | :--- | :---: |
| **Central Server** | `vm-is211-server` (`japaneast`) | `Standard_D2s_v4` (2 vCPU, 8 GB) | `20.46.160.184` | — |
| **Client 1 (45%)** | `vm-is211-client-1` (`eastasia`) | `Standard_B2ls_v2` (2 vCPU, 4 GB) | `20.205.61.113` | `48.55 ms` (48.44–48.78 ms) |
| **Client 2 (30%)** | `vm-is211-client-2` (`eastasia`) | `Standard_B2ls_v2` (2 vCPU, 4 GB) | `13.70.57.32` | `48.13 ms` (47.86–48.46 ms) |
| **Client 3 (18%)** | `vm-is211-client-3` (`koreacentral`) | `Standard_B2ls_v2` (2 vCPU, 4 GB) | `20.196.220.230` | `24.77 ms` (24.45–25.91 ms) |
| **Client 4 (7%)** | `vm-is211-client-4` (`koreacentral`) | `Standard_B2ls_v2` (2 vCPU, 4 GB) | `20.196.195.240` | `26.56 ms` (26.38–26.76 ms) |

Kết quả chạy thực tế 20 vòng trên WAN (lưu tại `orchestrator/logs/azure_5vm/azure_5vm_metrics.json` và `orchestrator/logs/azure_5vm_dp/azure_5vm_dp_metrics.json`):

| Cấu hình chạy thực tế trên 5 VMs | Client 1<br>RMSE (MAE) | Client 2<br>RMSE (MAE) | Client 3<br>RMSE (MAE) | Client 4 (7%)<br>RMSE (MAE) | Global Test<br>RMSE (MAE) | Client 4 Upload<br>(20 vòng) | Total Upload / Download<br>(20 vòng) | Thời gian<br>(max client) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fed-LCCF (Optimized, Sparse, No DP)** | 0.9034 (0.7048) | 0.9213 (0.7211) | 0.9666 (0.7515) | 0.9313 (0.7276) | **0.9224** (**0.7197**) | **11,918,944 B** | `73,654,028 B` / `174,509,304 B` | `42.34 s` |
| **Fed-LCCF + DP (Dense, $\sigma_V=0.05, C=1.0, \tau=5.0$)** | 0.9332 (0.7278) | 0.9569 (0.7473) | 0.9812 (0.7663) | 0.9534 (0.7451) | **0.9505** (**0.7418**) | 24,201,035 B | `96,640,379 B` / `171,833,544 B` | `42.42 s` |

> **Nhận xét triển khai WAN thực tế**:
> - Hội tụ trên 5 VM liên vùng khớp sát mô phỏng cục bộ (`0.9224` vs `0.9220` với bản không DP; `0.9505` vs `0.9494` ở DP Regime B `sigma=0.05, tau=5.0`).
> - Sparse Upload giảm băng thông upload 20 vòng của Client 4 xuống còn **50.7%** (`11,918,944 B` vs `24,201,035 B` dense) với tổng thời gian 20 vòng qua WAN chỉ `42.34s`.
> - Xác minh API CineFed `/api/v1/model/info` trên Server VM sau Round 20: trạng thái `source="live"`, `phase=3`, `15` communities (`modularity=0.4736`) ở cấu hình baseline và `23` communities (`modularity=0.5265`) ở cấu hình DP.

---

## 5. Hướng Dẫn Chạy Nhanh

### Cách 1: Chạy mô phỏng phân tán đa tiến trình bằng Python
```powershell
cd D:\IS211-FedLCCF

# 1. Tiền xử lý dữ liệu & sinh phân mảnh client_{1..4}.db + client_{1..4}_test.db
.\.venv\Scripts\python.exe data/preprocess_data.py

# 2. Chạy mô phỏng phân tán 20 rounds (Server + 4 Clients với Sparse Upload & Telemetry)
.\.venv\Scripts\python.exe -m orchestrator.run_simulation --rounds 20 --port 8000 --clean-logs --sparse-upload

# 3. Chạy toàn bộ Benchmark 7 mô hình, Ablation 4 biến thể, DP Sweep & vẽ biểu đồ
.\.venv\Scripts\python.exe -m orchestrator.benchmark

# 4. Chạy DP & Membership-Inference Sweep (V + item counts)
.\.venv\Scripts\python.exe -m orchestrator.dp_sweep --rounds 20 --epochs 5 --gamma 10.0
```

### Cách 2: Chạy bằng Docker Compose
```bash
docker compose --profile full up --build
```

### Cách 3: Tài liệu triển khai chi tiết
* Vận hành cục bộ & Docker: `docs/local_execution.md`
* Triển khai cụm phân tán trên Azure VMs: `docs/azure_vm_deployment.md`
* Triển khai phân tán đa máy ảo trên Microsoft Azure: `docs/azure_vm_deployment.md`
