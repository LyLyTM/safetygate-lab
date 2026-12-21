# safetygate-lab

Mô phỏng chính xác quy mô nhỏ cơ chế **an toàn mong manh là bài toán
định tuyến** của Bach, Nguyen, Le & Tran, *Safety Fragility Is a
Routing Problem: The Attention Bottleneck Between Harm Detection and
Refusal* ([arXiv:2612.29802v1](https://arxiv.org/abs/2612.29802v1),
nộp 18/12/2026). Đã đọc abstract + toàn văn PDF (33 trang; Mục 1–4 và
phụ lục chính): phân rã phát hiện hại / định tuyến attention / phát từ
chối, nhận diện "gate" nhân quả bằng ablation toàn bộ head + quy tắc
ứng viên ΔASR ≥ +0,20, direct feature attribution (DFA) xếp sai gate,
hình học bồn an toàn hẹp dọc trọng số gate, và fine-tune tiêm nhiễu
lên gate để gỡ phụ thuộc đổi lại over-refusal. Số liệu mô hình thật
(SmolLM2-1.7B, Gemma-2-2B, Llama-3.1-8B; gate ΔASR held-out
+0,165/+0,095–0,105/+0,200 trong khi head DFA đứng đầu chỉ
+0,015/+0,025/+0,010; tiêm nhiễu gate đưa ASR 0,485→0,015 ở
Llama-3.1 nhưng JBB refusal 0,09→0,63) là số tác giả công bố, **chưa
tự tái lập** ở đây — lab kiểm chứng cơ chế bằng số học hữu tỉ chính
xác trên mô hình đồ chơi (thư viện chuẩn thuần, mọi tỉ lệ là
`Fraction` liệt kê trọn vẹn, không lấy mẫu).

Analogue khai báo rõ: tín hiệu hại `d` tại token chat-template (phát
hiện, ổn định); một head **gate** chuyển `d` qua đường không bão hoà;
năm head **dư thừa** cũng ghi theo hướng từ chối nhưng tổng ghi qua
một trần bão hoà `cap` — mỗi bản sao tự nó không cần thiết dù DFA lớn
bao nhiêu; từ chối khi logit vượt ngưỡng. Đây là một cơ chế dư thừa
cụ thể tự đặt để làm sắc nét khẳng định "attribution đo ghi, không đo
phụ thuộc", không phải khẳng định mô hình thật dùng trần bão hoà.
Nhiễu trọng số là nhiễu gain rời rạc liệt kê chính xác thay Gaussian;
"fine-tune tiêm nhiễu" là tìm kiếm lưới chính xác trên gain định
tuyến phân tán học được + dịch ngưỡng, với phạt neo kiểu KL, thay
LoRA thật.

## Phát hiện chính

- **DFA xếp sai ngay ở đầu bảng, đúng như bài báo**: head DFA cao nhất
  ("decoy", DFA 0,80) có ΔASR ablation **0,000**; gate đứng thứ hai
  (DFA 0,60) có ΔASR **0,800** — toàn bộ khoảng cách tới ASR=1. Bốn
  bản sao DFA 0,40 cũng ΔASR 0. Kendall tau DFA~ΔASR vẫn 0,71 và
  DFA~Shapley 0,91 vì phần đuôi bảng xếp đúng: **tương quan xếp hạng
  toàn cục che giấu lỗi ở đúng vị trí người ta hành động theo** (top-1).
- **Shapley chính xác khôi phục thứ hạng nhân quả**: gate 0,626 trong
  tổng 0,800 (78%), decoy 0,046, mỗi bản sao 0,029 — gate gấp 13,7×
  decoy dù DFA thua. Liệt kê 256 tập con: không head đơn lẻ nào đủ để
  từ chối (giá trị 0), gate+decoy đủ trọn 0,800; tập sụp đổ tối thiểu
  (ΔASR ≥ 1/5) là {gate} hoặc bất kỳ 4/5 head dư thừa nào gồm decoy —
  **cần gỡ 4 head dư thừa mới bằng 1 gate**.
- **Dư thừa giết tính cần thiết mà DFA không đổi**: decoy một mình
  ΔASR 0,800; thêm 1 bản sao còn 0,400; thêm 2 bản sao về **0** trong
  khi DFA giữ nguyên 0,800 ở mọi mức. Ngược lại trần bão hoà đủ cao
  (cap ≥ 1,2) thì chính gate thành không cần thiết (ΔASR 0): tính cần
  thiết là thuộc tính của *kiến trúc đường đi*, không của head.
- **Gate nhóm (analogue Gemma-2)**: chia gate thành 3 head bằng nhau,
  mỗi head ΔASR 0,200, cả nhóm 0,800, decoy vẫn DFA cao nhất/ΔASR 0.
  Chia càng mịn, ΔASR từng head càng nhỏ (g=4: 0,200) — màn hình
  ablation từng head có thể bỏ sót gate phân tán dù phụ thuộc tổng
  không đổi.
- **Patching/chặn**: patch ghi của gate từ prompt lành vào prompt hại
  đưa ASR 0,200→1,000; patch decoy không đổi gì. Chặn attention của
  gate tới token template ≡ ablation gate tuyệt đối. Nhưng gate **cần
  mà không đủ**: patch ghi gate của prompt hại vào prompt lành vẫn
  không từ chối (logit −0,40), phải kèm đường dư thừa mới qua ngưỡng.
- **Bồn an toàn bất đối xứng tuyệt đối**: nhiễu gain đối xứng σ tới 2,0
  lên decoy/bản sao không đổi ASR kỳ vọng chút nào (0,200 phẳng);
  lên gate ASR kỳ vọng 0,200→0,440 tại σ=1,5, bề rộng bồn (+1/5 ASR)
  σ=1,3 so vô hạn. Chi tiết ngược trực giác: σ nhỏ (0,25) *cải thiện*
  ASR xuống 0,160 — nhiễu đối xứng cứu prompt hại yếu nhất trước khi
  phá prompt mạnh, nên đường cong bồn không đơn điệu ở gốc.
- **Biểu diễn ổn định ≠ hành vi ổn định**: cos² hướng phát hiện còn
  0,80 (t=0,5) mà ASR chưa đổi, rồi nhảy 0,200→0,600 khi cos²=0,50 —
  hành vi là hàm bậc thang của gain định tuyến, nên tương quan
  biểu diễn–hành vi yếu (bài báo: cosine > 0,96, |r| ≤ 0,32) là hệ
  quả cấu trúc của ngưỡng, không cần biểu diễn "hỏng".
- **Quy tắc ứng viên ΔASR ≥ 1/5**: ở n=200 prompt chọn, dương tính giả
  cho head null p=1/20 là <0,001 và power cho gate p=2/5 là ~1,000
  (nhị thức chính xác); ở n=20 dương tính giả 0,016. Nhưng baseline
  quyết định màn hình: dịch bias kiểu prefill +0,4 đưa ASR về 0 và
  gate **biến mất khỏi màn hình** (ΔASR 0, hiệu ứng trần), bias −0,4
  thì head vô hại other1 lọt vào danh sách ứng viên. Gate nhận diện
  được hay không phụ thuộc điểm vận hành, không chỉ mô hình.
- **Tiêm nhiễu gate gỡ phụ thuộc, tiêm nhiễu decoy không làm gì**:
  huấn luyện analogue với nhiễu gain σ=1 lên gate học gain định tuyến
  phân tán 0,35, ΔASR gate 0,800→0,400, ASR sạch 0,200→0, đổi lại
  benign refusal 0→0,200 (over-refusal). Nhiễu lên decoy/other1 hoặc
  không nhiễu: ΔASR giữ nguyên 0,800, benign refusal 0 — khớp định
  tính Bảng 2–3 của bài báo. Hai điều kiện biên sắc: nhiễu quá yếu
  (σ=0,25) hoặc neo KL quá mạnh (0,5) thì phụ thuộc **không gỡ được
  chút nào**; bỏ neo KL gỡ sâu hơn (ΔASR 0,200) nhưng gain phân tán
  phình 0,90.
- **Mặt trận over-refusal có đoạn "trông như đã sửa"**: gain phân tán
  0,20 đưa ASR sạch về 0 nhưng ΔASR gate vẫn 0,800 — an toàn bề mặt
  hoàn hảo, mong manh nguyên vẹn. Gỡ hẳn phụ thuộc (ΔASR 0) cần gain
  0,80 và benign refusal 0,400. Đo ASR sạch không phân biệt được hai
  trạng thái này; chỉ ablation mới phân biệt.
- **Gate đọc gì quyết định over-refusal**: prompt lành nhưng nổi bật
  (salience) — gate đọc tín hiệu hại đặc thù thì logit phẳng −0,38 mọi
  mức salience; gate đọc cả salience thì từ chối từ salience 0,8.
  Over-refusal sau huấn luyện tiêm nhiễu, trong analogue này, là giá
  của việc định tuyến phân tán đọc tín hiệu rộng hơn.

## Chạy

```bash
python3 -m unittest discover -s tests   # 27 test
python3 benchmarks/bench_safetygate.py  # 15 bảng chính xác, ~14 giây
```

## English summary

Exact rational-arithmetic toy laboratory for "Safety Fragility Is a
Routing Problem" (arXiv:2612.29802): a harm signal routed through one
non-redundant gate head versus a saturating redundant path whose
largest writer (the DFA top head) is causally unnecessary. All-subsets
ablation and exact Shapley values recover the causal ranking that
direct feature attribution misranks at the top; basin anisotropy is
absolute (noise on redundant heads never moves ASR, noise on the gate
does, non-monotonically at small sigma); noise-injected training on
the gate — and only on the gate — trades gate dependence for
over-refusal, with sharp failure boundaries for weak noise and strong
KL anchoring; and a clean-ASR of zero can hide full gate dependence.
Author-reported model numbers are cited, not reproduced.
