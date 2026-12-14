# Cẩm Nang Project Lead: Làm Chủ & Điều Phối Dự Án Fed-LCCF

Tài liệu này được thiết kế riêng dựa trên kết quả bài test chẩn đoán của bạn, giúp bạn nắm vững bản chất kỹ thuật, tự tin review [Kế hoạch Triển khai Dự án Fed-LCCF (Chi tiết 4 Tuần).docx](file:///d:/FedLCCF/K%E1%BA%BF%20ho%E1%BA%A1ch%20Tri%E1%BB%83n%20khai%20D%E1%BB%B1%20%C3%A1n%20Fed-LCCF%20(Chi%20ti%E1%BA%BFt%204%20Tu%E1%BA%A7n).docx) và giao việc ngay cho các thành viên mà không cần phải tự viết code toán chuyên sâu.

---

## Phần 1: Kết Quả Chẩn Đoán & Bản Đồ Lấp Lỗ Hổng Kiến Thức

Từ 5 câu trả lời của bạn, đây là bức tranh chính xác về nền tảng hiện tại của bạn:

* **Điểm mạnh (Không cần tốn thời gian học lại):**
  * **Kiến trúc Hệ thống (Câu 1):** Bạn đã hiểu luồng dữ liệu, cơ sở dữ liệu (SQLite) và mô hình giao tiếp Client-Server qua HTTP API.
  * **Tư duy Federated Learning & Bảo mật (Câu 4):** Bạn đã nắm rất chuẩn lý do giữ ma trận người dùng $U$ tại Laptop (bảo mật thông tin cá nhân) và chỉ gửi ma trận phim $V$ lên Cloud Server để tính trung bình giúp các rạp học hỏi lẫn nhau.
* **3 Mảnh ghép duy nhất bạn cần bổ sung (Sẽ được giải quyết trọn vẹn trong Phần 2 ngay dưới đây):**
  1. **Mảnh ghép 1 (Từ Câu 2):** *"Đặc trưng ẩn (Latent Factors)"* trong Matrix Factorization thực chất là gì và máy tự học ra nó như thế nào?
  2. **Mảnh ghép 2 (Từ Câu 3):** *Loss, SGD và L2 Regularization* kết hợp với nhau ra sao khi viết code xây dựng model?
  3. **Mảnh ghép 3 (Từ Câu 5):** Tại sao bắt buộc phải có *5 vòng Warm-up* trước khi phân cụm *Leiden*, và cơ chế *"kéo phim ít người xem về tâm cụm" (Community Shrinkage)* hoạt động thế nào?

---

## Phần 2: Giải Mã 3 Vấn Đề Chuyên Sâu Bằng Ngôn Ngữ Trực Quan

### 1. Mảnh ghép 1: Matrix Factorization ($R \approx U \times V^T$) & "Đặc trưng ẩn" là gì?

Hãy tưởng tượng hệ thống có **943 khách hàng (Users)** và **1682 bộ phim (Items)**.
Bảng đánh giá sao $R$ (kích thước $943 \times 1682$) bị **trống tới 93.7%** vì mỗi khách chỉ mới xem vài chục bộ phim. Mục tiêu của chúng ta là **điền số sao dự đoán vào các ô trống** để biết khách thích phim nào nhất mà gợi ý.

#### "Đặc trưng ẩn (Latent Factors)" nghĩa là gì?
Giả sử mỗi bộ phim và mỗi sở thích của khách hàng đều có thể tóm gọn bằng $d = 2$ con số (trong thực tế Plan dùng $d = 32$ hoặc $64$ con số):
* Con số thứ 1 đại diện cho **Mức độ Hành động**.
* Con số thứ 2 đại diện cho **Mức độ Tình cảm**.

Khi đó, thay vì lưu một bảng lớn đầy ô trống, ta tách thành 2 bảng nhỏ đặc kín số:
* **Bảng $U$ (User Factors - Gu của khách):** Mỗi khách hàng $u$ là 1 dòng gồm 2 con số. Ví dụ: Khách A có $u_A = [2.0, \; 0.5]$ (rất mê hành động, ít thích tình cảm).
* **Bảng $V$ (Item Factors - Chất của phim):** Mỗi bộ phim $i$ cũng là 1 dòng gồm 2 con số. Ví dụ: Phim *Fast & Furious* có $v_{\text{Fast}} = [2.0, \; 0.2]$.

Khi lấy vector của Khách A nhân tích vô hướng (nhân từng cặp số rồi cộng lại) với vector của phim *Fast & Furious*:
$$\text{Điểm dự đoán } (\hat{r}) = (2.0 \times 2.0) + (0.5 \times 0.2) = 4.1 \text{ sao}$$

> [!NOTE]
> **Tại sao lại gọi là "Đặc trưng ẨN" (Latent)?**
> Vì trong thực tế, **không ai ngồi nhập tay** cho máy biết phim nào bao nhiêu điểm hành động hay tình cảm cả! Máy tính chỉ được phép nhìn vào các ô đã có sẵn số sao (ví dụ Khách A từng chấm *Fast & Furious* 4 sao) và **tự mò ra các con số** trong bảng $U$ và bảng $V$ sao cho khi nhân chúng lại với nhau thì ra kết quả gần bằng 4 sao nhất. Những con số do máy tự tìm ra đó chính là **Latent Factors**.

---

### 2. Mảnh ghép 2: Xây dựng Model trong Code thực tế (Loss + SGD + L2 Regularization)

Bạn thắc mắc: *"Khi Dev 2 code mô hình Matrix Factorization trong file `local_mf.py`, các khái niệm Loss, SGD, Regularization nằm ở đâu?"*. Thực chất toàn bộ quá trình "máy tự học" chỉ gói gọn trong một vòng lặp **4 bước** cực kỳ đơn giản sau:

```mermaid
flowchart LR
    A["1. Khởi tạo ngẫu nhiên<br/>Bảng U và Bảng V"] --> B["2. Đoán thử & Tính sai số<br/>e = Điểm thật - (U[u] * V[i])"]
    B --> C["3. Cập nhật SGD<br/>Chỉnh nhẹ U[u] và V[i] để giảm sai số e"]
    C --> D["4. Phạt L2 Regularization<br/>Kìm không cho số trong U, V phình quá to"]
    D -->|Lặp lại qua các lượt chấm điểm| B
```

Hãy nhìn vào **5 dòng code giả mã (pseudocode)** dưới đây — đây chính là toàn bộ trái tim thuật toán mà Dev 2 sẽ code ở Tuần 1 và Tuần 2:

```python
# Duyệt qua từng lượt chấm điểm (user u, phim i, số sao thật r) trong database của Rạp:
for u, i, r in local_ratings:
    # BƯỚC 1: Đoán thử số sao bằng cách nhân vector khách u và vector phim i
    r_pred = dot(U[u], V[i])
    
    # BƯỚC 2: Tính sai số (Error) giữa điểm thật và điểm đoán
    error = r - r_pred
    
    # BƯỚC 3 (SGD) & BƯỚC 4 (L2 Regularization): Chỉnh lại U[u] và V[i] một chút
    U[u] = U[u] + lr * (error * V[i] - lambda_reg * U[u])
    V[i] = V[i] + lr * (error * U[u] - lambda_reg * V[i])
```

**Giải thích từng thành phần trong đoạn code trên để bạn nắm thóp khi review:**
* **`error` & Hàm mất mát (Loss / RMSE):** `error` là độ lệch của 1 lần đoán. Khi lấy trung bình bình phương tất cả các `error` này lại rồi lấy căn bậc hai, ta được chỉ số **RMSE** (Root Mean Squared Error). RMSE càng nhỏ (ví dụ giảm từ `1.20` xuống `0.92` sao) nghĩa là mô hình đoán càng chuẩn.
* **`lr` (Learning Rate / Tốc độ học $\eta$) & SGD:** Nếu đoán thấp hơn điểm thật (`error > 0`), **SGD** sẽ cộng thêm một lượng nhỏ (`lr * error * V[i]`) vào `U[u]` để lần sau nhân ra số lớn hơn. `lr` (thường đặt `0.005` hoặc `0.01`) giữ cho mỗi bước chỉnh từ từ, không bị nhảy vọt quá đà.
* **`- lambda_reg * U[u]` (L2 Regularization chống học vẹt / Overfitting):**
  * **Vấn đề ở Client 4 (chỉ có 7% dữ liệu):** Giả sử ở Rạp 4, phim X chỉ có đúng 1 người xem và chấm 5 sao. Nếu không có kìm hãm, vòng lặp trên sẽ đẩy các con số trong `U[u]` và `V[i]` lên cực lớn để ép tích số bằng đúng 5.0 (học vẹt / Overfitting). Hậu quả là khi đem `V[i]` đó đi đoán cho người khác thì sai số vọt lên trời!
  * **Tác dụng của `lambda_reg` ($\lambda_k$):** Cụm `- lambda_reg * U[u]` hoạt động giống như **một chiếc lò xo luôn kéo các con số trong $U, V$ về gần 0**, không cho phép bất kỳ con số nào phình to bất thường.
  * **Tại sao Plan yêu cầu $\lambda_k$ thích ứng (Adaptive)?** Rạp 1 có nhiều dữ liệu (45%) thì ít sợ học vẹt nên chỉ cần lò xo nhẹ ($\lambda_1 = 0.01$). Ngược lại, **Rạp 4 quá ít dữ liệu (7%) nên bắt buộc phải gắn lò xo cứng hơn ($\lambda_4 = 0.1$)** để kìm chặt trọng số.

---

### 3. Mảnh ghép 3: Luồng 3 Giai Đoạn — Tại sao cần Warm-up 5 vòng, Leiden & Community Shrinkage?

Trong [Kế hoạch Triển khai Dự án Fed-LCCF (Chi tiết 4 Tuần).docx](file:///d:/FedLCCF/K%E1%BA%BF%20ho%E1%BA%A1ch%20Tri%E1%BB%83n%20khai%20D%E1%BB%B1%20%C3%A1n%20Fed-LCCF%20(Chi%20ti%E1%BA%BFt%204%20Tu%E1%BA%A7n).docx), hệ thống chạy tổng cộng **20 vòng giao tiếp (Rounds)** giữa 4 Clients và Azure Server, chia làm 3 giai đoạn:

```mermaid
flowchart TD
    subgraph P1["Giai đoạn 1: Warm-up (Vòng 1 -> 5)"]
        W1["Server phát bảng V(0) gốc cho 4 Clients"] --> W2["4 Clients tự train local & gửi V_k kèm số lượt xem n_k lên Server"]
        W2 --> W3["Server tính trung bình Vanilla FedAvg -> Đồng bộ tọa độ cho V"]
    end
    subgraph P2["Giai đoạn 2: Phân cụm Leiden (Chạy 1 lần cuối Vòng 5)"]
        L1["Từ bảng V(5) đã định hình, tính độ giống nhau (Cosine) giữa 1682 phim"] --> L2["Nối mỗi phim với 20 phim giống nhất (Đồ thị K-NN)"]
        L2 --> L3["Thuật toán Leiden cắt đồ thị thành các Cộng đồng phim (C1, C2...)"]
    end
    subgraph P3["Giai đoạn 3: Community Fed-LCCF (Vòng 6 -> 20)"]
        C1["Tại Client: Phim chưa có ai xem (Cold-start) được gán bằng Tâm cụm"] --> C2["Tại Server: Tổng hợp Community-FedAvg + Kéo phim ít lượt xem về Tâm cụm (Shrinkage)"]
    end
    P1 --> P2 --> P3
```

Dưới đây là lời giải cho 2 thắc mắc lớn nhất của bạn ở Câu 5:

#### Thắc mắc A: Tại sao KHÔNG chạy phân cụm Leiden ngay từ Vòng 1 mà phải đợi hết 5 vòng Warm-up?
Có **2 lý do sống còn**:
1. **Ở Vòng 0, bảng đặc trưng phim $V$ chỉ là những con số ngẫu nhiên (Random):** Lúc chưa học từ dữ liệu chấm sao của khách, vector của phim *Titanic* và phim *Iron Man* chỉ là các con số bốc thăm ngẫu nhiên. Nếu bạn đo độ giống nhau và gom cụm Leiden ngay lúc đầu, máy sẽ gom nhóm hoàn toàn vô nghĩa!
2. **Đồng bộ chung một "hệ quy chiếu" (Latent Space Alignment):** Khi Server phát cùng một bảng $V^{(0)}$ xuống 4 rạp và chạy **5 vòng Vanilla FedAvg đầu tiên**, bảng $V^{(5)}$ trên Server đã hấp thụ tri thức sơ bộ từ cả 4 rạp. Lúc này các bộ phim có cùng tệp người xem đã tự động dịch chuyển lại gần nhau trong không gian tọa độ. Nhờ đó, khi kết thúc Vòng 5, Server dựng đồ thị **K-NN** (nối mỗi phim với 20 phim có vector giống nó nhất) và chạy thuật toán **Leiden**, các cụm cộng đồng tìm được mới thực sự là các nhóm phim cùng gu!

#### Thắc mắc B: Cơ chế "Kéo phim ít người xem về tâm cụm" (Cold-start & Community Shrinkage) hoạt động thế nào?
Sau khi thuật toán Leiden chia 1682 bộ phim thành các cụm cộng đồng (ví dụ Cụm 1 gồm 150 phim Hành động, Cụm 2 gồm 120 phim Tình cảm...), mỗi cụm $c$ sẽ có một **Tâm cụm ($\mu_c$)** — chính là trung bình cộng các vector của tất cả những bộ phim nằm trong cụm đó.

Tâm cụm $\mu_c$ này giải quyết triệt để bài toán thiếu dữ liệu ở 2 nơi:
1. **Tại Client (Xử lý Cold-start items):**
   * Rạp 4 chỉ có 7% dữ liệu nên có hàng trăm bộ phim **chưa từng có bất kỳ khách nào tại Rạp 4 xem** ($n_{4,i} = 0$).
   * Thay vì để vector của những bộ phim đó bơ vơ hoặc gán bừa, Rạp 4 tra bảng phân cụm `community_map` xem phim đó thuộc cụm nào, rồi **lấy ngay Tâm cụm $\mu_c$ làm giá trị khởi tạo và neo cho phim đó**.
2. **Tại Cloud Server (Cơ chế Community Shrinkage khi tổng hợp Vòng 6–20):**
   * Khi Server gom vector của bộ phim $i$ từ các rạp về, công thức tổng hợp trong Plan là:
     $$\bar{v}_i = \underbrace{\frac{N_i}{N_i + \gamma} \cdot (\text{Trung bình từ các rạp})}_{\text{Đặc trưng riêng của phim } i} + \underbrace{\frac{\gamma}{N_i + \gamma} \cdot \mu_c}_{\text{Đặc trưng chung của cả cụm } c}$$
     *(Trong đó $N_i$ là tổng số lượt chấm điểm của phim $i$ trên cả 4 rạp, còn $\gamma$ là hằng số co kéo, ví dụ $\gamma = 10$).*
   * **Hãy xem sự kỳ diệu của công thức này qua 2 trường hợp:**
     * **Trường hợp 1 — Phim bom tấn nhiều người xem ($N_i = 990$ lượt chấm, $\gamma = 10$):**
       Tỷ trọng phần đầu là $\frac{990}{990+10} = \mathbf{99\%}$, phần tâm cụm chỉ chiếm $\mathbf{1\%}$. Nghĩa là phim đã có quá nhiều dữ liệu chuẩn rồi thì giữ nguyên bản sắc riêng của nó.
     * **Trường hợp 2 — Phim hiếm / ít người xem ($N_i = 1$ lượt chấm, $\gamma = 10$):**
       Chỉ có 1 người chấm nên vector riêng của phim này rất dễ bị nhiễu. Khi lắp vào công thức, tỷ trọng phần đầu chỉ còn $\frac{1}{1+10} = \mathbf{9\%}$, còn tới $\frac{10}{1+10} = \mathbf{91\%}$ được **kéo về Tâm cụm $\mu_c$**! Nhờ mượn sức mạnh của cả cộng đồng phim cùng nhóm, sai số dự đoán (RMSE) cho các phim hiếm và cho Rạp 4 giảm xuống rõ rệt.

---

## Phần 3: Đánh Giá & Review Bản Plan Hiện Tại (Dành Cho Lead)

Vì trước đó bạn chưa có kiến thức nền nên chưa thể tự kiểm định xem bản [Kế hoạch Triển khai Dự án Fed-LCCF (Chi tiết 4 Tuần).docx](file:///d:/FedLCCF/K%E1%BA%BF%20ho%E1%BA%A1ch%20Tri%E1%BB%83n%20khai%20D%E1%BB%B1%20%C3%A1n%20Fed-LCCF%20(Chi%20ti%E1%BA%BFt%204%20Tu%E1%BA%A7n).docx) đã hợp lý và khớp với đề bài của giảng viên hay chưa, bảng dưới đây giúp bạn đối chiếu nhanh:

| Yêu cầu trong Đề bài ([CloudComputing_requirement.pdf](file:///d:/FedLCCF/CloudComputing_requirement.pdf)) & [Proposal.docx](file:///d:/FedLCCF/Proposal.docx) | Đã được giải quyết ở đâu trong Bản Plan 4 Tuần? | Đánh giá độ khớp & Lưu ý cho Lead |
| :--- | :--- | :--- |
| **1. Tập dữ liệu & Chia Non-IID:** Chọn MovieLens 100K, mô phỏng các cửa hàng/chi nhánh. | **Phần 2 (Dev 1 - Tuần 1 & 2):** Chia MovieLens 100K thành 4 mảnh lệch Non-IID (45%, 30%, 18%, 7%) lưu vào 4 file SQLite (`client_1.db` .. `client_4.db`). | **Đạt 100%.** Rất sát thực tế hệ thống phân tán và làm nổi bật vai trò cứu rạp nhỏ (Client 4 - 7%). |
| **2. Bước 1 - Matrix Factorization (MF):** Tách ma trận $R$ thành $U$ (User) và $V$ (Item). | **Phần 3 (Dev 2 - Tuần 1):** Code class `MatrixFactorization` tại `local_mf.py`. | **Đạt 100%.** |
| **3. Bước 2 - Cơ chế Federated Learning:** Giữ $U$ tuyệt đối ở Local, chỉ gửi thông số của $V$ về Server để chạy FedAvg. | **Phần 3 (Dev 2) & Phần 4 (Dev 3):** Client chỉ đóng gói $V_k$ và mảng đếm $n_k$ gửi qua FastAPI lên Azure VM; tuyệt đối không gửi $U_k$. | **Đạt 100%.** *Lưu ý:* Đề bài ghi "gửi Gradient của $V$ hoặc thông số mô hình", việc gửi trực tiếp ma trận $V_k$ sau $E$ vòng lặp local về bản chất toán học tương đương với gửi tổng Gradient (Model Averaging trong FedAvg) và tiết kiệm băng thông mạng hơn nhiều. |
| **4. Bước 3 - Giải quyết Data Unbalance & Cold-start + Đóng góp từ bài báo LCCF:** Dùng Regularization và xử lý sản phẩm mới + Phân cụm Leiden. | **Phần 3 & Phần 4 (Tuần 2 & 3):** L2 Regularization thích ứng ($\lambda_k$), kết hợp đồ thị K-NN + phân cụm Leiden + Community Shrinkage ở Phase 2 & 3. | **Đạt 100% và giải quyết được điểm nghẽn khó nhất:** Bản Proposal ban đầu ghi "phân cụm người dùng", nhưng vì $U$ (người dùng) bị giữ bí mật ở dưới từng rạp nên Cloud Server không thể gom cụm người dùng trực tiếp được. Bản Plan 4 tuần đã chuyển sang **phân cụm trên không gian sản phẩm $V$ (Item-side Leiden Clustering)** — vừa bảo mật tuyệt đối $U$, vừa đúng yêu cầu của đề bài! |

> [!IMPORTANT]
> **3 "Điểm Chốt Giao Tiếp" (Interfaces) mà bạn — với tư cách Lead — cần bắt buộc 4 Dev thống nhất ngay từ đầu để ghép code không bị lỗi:**
> 1. **Quy ước đánh số ID (Giữa Dev 1 & Dev 2):** Toàn bộ `user_id` phải được chuẩn hóa về số nguyên từ `0` đến `942` (943 users), và `item_id` phải từ `0` đến `1681` (1682 items) thống nhất trên cả 4 file SQLite. Không dùng ID gốc bắt đầu từ 1 của MovieLens để tránh lệch dòng của ma trận $V$!
> 2. **Kích thước ma trận $V$ cố định (Giữa Dev 2 & Dev 3):** Mọi Client và Server phải dùng chung số chiều ẩn $d$ (ví dụ thống nhất `d = 32`), tức ma trận $V$ luôn có kích thước đúng `(1682, 32)` kiểu `float32`.
> 3. **Cấu trúc JSON/Binary gửi qua API (Giữa Dev 2, Dev 3 & Dev 4):** Thống nhất tên trường dữ liệu gửi lên `/api/v1/fl/upload_factors` ngay trong Tuần 1 để không ai phải sửa lại code của nhau ở Tuần 2.

---

## Phần 4: Bắt Đầu Từ Đâu & Hướng Dẫn Giao Task Tuần 1 Ngay Hôm Nay

Bạn **không cần chờ học xong hết mọi thứ** mới giao việc. Trong Tuần 1 (Sprint 1), các công việc của 4 Dev hoàn toàn độc lập với nhau (Setup môi trường, Chia dữ liệu, Code khung MF cơ bản, Dựng khung Server).

### Bước 1: Tạo khung thư mục Git chung (10 phút)
Bạn (hoặc nhờ Dev 4) tạo một GitHub Repository có cấu trúc thư mục rõ ràng để 4 Dev đẩy code vào không bị đụng hàng:
* `data/` *(Chỗ làm việc của Dev 1: chứa script chia dữ liệu và sinh 4 file SQLite)*
* `client_ml/` *(Chỗ làm việc của Dev 2: chứa `local_mf.py`)*
* `cloud_server/` *(Chỗ làm việc của Dev 3: chứa code FastAPI và Leiden trên Azure)*
* `orchestrator/` *(Chỗ làm việc của Dev 4: chứa script gọi mạng và đánh giá RMSE)*
* `docs/` *(Chỗ làm việc của Thành viên 5: chứa báo cáo và biểu đồ)*

### Bước 2: Bảng Giao Task Tuần 1 & Cách Kiểm Tra Nghiệm Thu (Không Cần Biết Sâu Code)

Khi họp nhóm giao việc Tuần 1, bạn chỉ cần giao đúng bảng dưới đây. Cuối Tuần 1, bạn dùng cột **"Cách Lead kiểm tra nghiệm thu"** để đánh giá xem thành viên đó đã làm xong hay chưa:

| Thành viên | Nhiệm vụ Tuần 1 cần giao | Cách Lead kiểm tra nghiệm thu cuối Tuần 1 (Chỉ nhìn kết quả) |
| :--- | :--- | :--- |
| **Dev 1**<br>*(Data & SQLite)* | 1. Đọc dữ liệu gốc trong thư mục `ml-100k/`, ánh xạ `user_id` về `0..942` và `item_id` về `0..1681`.<br>2. Tách 80% Train (80,000 dòng) và 20% Test (20,000 dòng).<br>3. Chia tập Train thành 4 phần lệch Non-IID theo tỷ lệ **45% - 30% - 18% - 7%** (ưu tiên lệch theo thể loại phim) và xuất ra 4 file `client_1.db` .. `client_4.db`. | Yêu cầu Dev 1 chạy 1 lệnh in ra màn hình:<br>- Tổng số dòng trong 4 file DB: xấp xỉ `36,000`, `24,000`, `14,400`, `5,600` dòng.<br>- Giá trị lớn nhất của `item_id` là `1681` và nhỏ nhất là `0`.<br>- Có file `item_mapping.json` lưu ánh xạ ID. |
| **Dev 2**<br>*(Local ML - Client)* | Xây dựng file `local_mf.py` chứa class `MatrixFactorization` cơ bản ($R \approx U \times V^T$) với số chiều ẩn $d = 32$, có hàm `fit()` (cập nhật bằng SGD) và hàm `predict()`, chưa cần nối mạng. | Yêu cầu Dev 2 chạy thử `local_mf.py` trên dữ liệu mẫu trong 10 epochs và in ra màn hình:<br>- Điểm Loss / RMSE qua từng epoch phải **giảm dần** (ví dụ Epoch 1: `RMSE = 1.35` $\rightarrow$ Epoch 10: `RMSE = 0.96`). Nếu giảm đều là code đúng! |
| **Dev 3**<br>*(Cloud & Leiden)* | 1. Tạo máy ảo Azure VM (Ubuntu), mở cổng `8000`.<br>2. Cài đặt thành công các thư viện `fastapi`, `uvicorn`, `igraph`, `leidenalg`.<br>3. Dựng khung FastAPI có sẵn cổng kiểm tra `/health`. | Bạn mở trình duyệt trên máy của bạn, truy cập vào `http://<IP_CỦA_AZURE>:8000/docs` hoặc `/health`:<br>- Nếu thấy giao diện Swagger UI của FastAPI hiện lên trên trình duyệt của bạn là Dev 3 hoàn thành 100%! |
| **Dev 4**<br>*(Mạng & Đánh giá)* | 1. Cùng Dev 3 kiểm tra kết nối mạng từ 2 Laptop lên IP của Azure VM (đo độ trễ Ping/RTT).<br>2. Viết sẵn hàm tính điểm đánh giá `eval_rmse()` và `eval_mae()` trong `evaluator.py` và khung `client_agent.py`. | Yêu cầu Dev 4 gửi file `network_latency_benchmark.txt` ghi kết quả Ping từ 2 Laptop tới Azure VM, và chạy thử hàm `eval_rmse()` trên 2 mảng số giả lập. |
| **Thành viên 5**<br>*(Báo cáo & Slide)* | Viết xong Chương 1 & Chương 2 của Báo cáo môn học: Tổng quan bài toán bảo mật trong Recommender System, tóm tắt bài báo gốc LCCF ([BasePaper_LCCF.pdf](file:///d:/FedLCCF/BasePaper_LCCF.pdf)) và kiến trúc đề xuất Fed-LCCF theo [Proposal.docx](file:///d:/FedLCCF/Proposal.docx). | Kiểm tra file Word báo cáo nháp của Thành viên 5 xem đã có sơ đồ kiến trúc tổng thể và giải thích rõ tại sao giữ $U$ ở Client, gửi $V$ lên Server chưa. |
