# prefira-lab

Mô phỏng đồ chơi của **PreFira: Historical Prescaling for Subspace
Optimization** ([arXiv:2612.27732](https://arxiv.org/abs/2612.27732), nộp
17/12/2026). Fira (mở rộng GaLore) giữ trạng thái Adam trong không gian con
hạng thấp `P` rồi cộng lại gradient residual bị bỏ `E = (I − PPᵀ)G`, nhân
theo cột với hệ số `q_j = ‖N_:,j‖/(‖R_:,j‖ + ε)` (`R = PᵀG`, `N` là hướng
Adam đã chiếu). Bài báo đưa hai phản ví dụ Fira không hội tụ và sửa bằng
PreFira: **prescaling lịch sử** (hệ số lấy từ EMA của các tỉ lệ quá khứ,
cố định trước khi thấy mẫu hiện tại) + **clip dưới** `max(α, b_j)` +
transport momentum khi đổi cơ sở. Tác giả báo PreFira thắng Fira khi
pretrain LLaMA-60M/130M (PPL tốt nhất mọi cấu hình, lớn nhất 31,591 →
31,438 ở rank 64) và fine-tune RoBERTa-base (86,15 so 85,75 điểm GLUE
trung bình); số liệu đó là của tác giả, repo này kiểm chứng cơ chế bằng
mô hình tổng hợp có ground truth và phép liệt kê chính xác.

## Mô hình

- Họ optimizer cài đúng §2.2 + Algorithm 1 của bài báo (AMSGrad `Ṽ = max`,
  hiệu chỉnh `c_t = √(1−β₂^{t+1})/(1−β₁^{t+1})`): GaLore, Fira, Fira+clip
  dưới, prescale trễ 1 bước (ρ=0), EMA không clip, PreFira đầy đủ, hệ số
  từ mẫu độc lập, scaling mức ma trận, residual không scale (SGD), Adam đầy
  đủ. Python thuần, SVD top-r bằng Jacobi eig trên `GGᵀ`.
- **Bẫy q = 0**: đúng construction Eq. 10–11 của bài báo
  (`f(W) = (L/2)‖e₁ᵀW‖²`, nhiễu Rademacher `ξ·σ̃·diag(0,1,√2,…,√(n−1))`,
  tham số phụ lục D.1: n=10, r=1, L=1, λ=0,5, σ̃=1, η=0,05).
- **Coupling cùng mẫu**: oracle hai điểm lấy số của Hình 2 bài báo
  (residual thuận 5 bị nén còn 25/9, residual nghịch −3 bị khuếch đại
  thành −6), liệt kê chính xác kỳ vọng; cộng một oracle ma trận 2×1 trong
  đó coupling âm tự sinh từ chính công thức q (`P = e₁` cố định,
  β₁=β₂=ε=0 nên `N = sign(R)`, `q = 1/|R|`; hai trạng thái
  `G = (1,8; 5)` và `(0,2; −3)`, gradient thật `g = (1,1)`).
- **Quadratic lành**: 12×6, độ cong hàng log-spaced [0,1; 10], nhiễu
  Gaussian, rank/τ/ρ/α/η quét quanh mặc định; báo median theo seed vì
  vụ nổ q-spike làm mean vô nghĩa, worst case báo riêng.

## Phát hiện chính (benchmark 15 bảng, ~72 giây)

- **Bẫy q = 0 là tuyệt đối và prescaling không cứu được.** GaLore, Fira,
  prescale trễ và EMA đều kẹt `‖∇f‖ = 0,500000` sau 5.000 bước (`q₁ = 0`
  mọi bước — subspace chỉ bắt nhiễu, gradient thật nằm trọn trong residual
  nhưng bị nhân với 0). Chỉ clip dưới cứu: Fira+clip và PreFira (α=0,1)
  về ~0. Scaling mức ma trận cũng thoát được một phần (hệ số vô hướng
  0,063 từ các cột nhiễu rò sang cột tín hiệu) — bẫy là đặc sản của
  scaling theo cột. α càng lớn thoát càng nhanh theo đúng hệ số hình học
  `(1 − ηα)^t` (α=0,01/0,03/0,1/0,3 → ‖∇f‖ sau 500 bước
  0,389/0,236/0,041/0,0003).
- **Ngưỡng thoát bẫy phụ thuộc rank, và thoát được chưa chắc sống.**
  Fira kẹt ở mọi λ ≤ 0,9 với mọi rank 1/4/9 (như định lý); λ=1,5–2 chỉ
  rank 9 mới đưa tín hiệu vào subspace — rồi **nổ** `‖∇f‖ ~ 10⁶²` ở
  ε=10⁻⁸: khi tín hiệu tắt dần, `‖R_:,1‖ → 0` trong khi momentum giữ
  `‖N_:,1‖` sống, nên `q₁ ~ ‖N‖/(‖R‖+ε)` phình không chặn và residual bị
  khuếch đại overshoot ngày càng mạnh. ε=10⁻³ hoặc clip trên q ≤ 2 cứu
  được (‖∇f‖ ~ 10⁻⁵); EMA không clip nổ 10⁷², PreFira đầy đủ sống
  (4×10⁻⁷) nhờ quỹ đạo khác. Bài báo chỉ clip dưới — **clip trên là mảnh
  còn thiếu** trong đồ chơi này.
- **Coupling cùng mẫu đảo dấu kỳ vọng đúng như Eq. 13.**
  `E[q]E[a] = 1,278` nhưng `Cov(q,a) = −2,889` nên `E[qa] = −1,611`, tổng
  alignment tươi −25/18 ≈ −1,389 (khớp Hình 2), lịch sử +1,500. Clip dưới
  α=0,1 không đổi gì (−1,389); clip trên 0,8 lật dấu thành +0,411. Động
  lực z (vùng tuyến tính, z₀=10): Fira phân kỳ lên 14,14 (100% seed),
  norm-growth limiter γ=1,01 chỉ làm chậm (10,08, 66% seed vẫn lên) chứ
  không sửa dấu; prescale/EMA/PreFira/mẫu độc lập đều xuống ~5,5.
- **Coupling cần đủ mạnh mới giết được, và batch pha loãng nó.** Nội suy
  độ mạnh coupling s: dấu lật tại s* ≈ 0,519. Trung bình q trên batch B
  mẫu (kể cả mẫu hiện tại) chia coupling cho B: B=1 → −1,389, B=2 đã
  +0,056, B=8 → +1,139. Đây là lý do thực tế Fira vẫn chạy được ở batch
  lớn — phản ví dụ sống ở batch nhỏ/một mẫu.
- **Coupling tự sinh từ công thức q, và momentum là chất xúc tác.**
  Oracle ma trận liệt kê chính xác: alignment tươi −46/9 ≈ −5,111, lịch
  sử +34/9 ≈ +3,778. Mô phỏng 4.000 bước (β₂=0,999): β₁=0 thì tươi còn
  dương (+1,50, AMSGrad làm N hết là sign thuần nên coupling yếu),
  β₁=0,5/0,9/0,99 tươi âm −1,29/−3,52/−4,01 trong khi lịch sử luôn dương
  2,18/2,73/2,81. Momentum càng dài, q càng phụ thuộc trạng thái quá khứ
  tương quan với mẫu hiện tại theo cách bất lợi.
- **Ở quadratic lành, PreFira thắng Fira nhưng residual không scale thắng
  cả hai.** Median loss 6 seed: GaLore 8,47, Fira 1,91, EMA 1,90,
  PreFira 1,53, mẫu độc lập 1,69, scaling ma trận 2,75, residual đơn vị
  (SGD) 0,39, Adam đầy đủ 0,04. q trung bình chỉ ~0,33 — tỉ lệ norm
  *under-scale* residual so với SGD trong đồ chơi này, nên α lớn (tiến về
  residual đơn vị) cải thiện đơn điệu ở nhiễu 0,1 (α=3: 0,035) nhưng sụp
  ở nhiễu 1,0 (3,34). Fira/PreFira chỉ thắng residual đơn vị khi η lớn
  và nhiễu lớn (η=0,1, nhiễu 1,0: 1,25/0,98 so 2,24).
- **Rank 1 là vùng nổ, và EMA kéo dài vụ nổ tệ hơn Fira tươi.** q vọt
  64–157 khi một cột có `‖R‖` gần 0; EMA ρ=0,8 giữ s ≈ 15–32 nhiều bước
  liền, `η·s·h_max ≫ 2` nên dao động nổ: PreFira rank 1 nổ 2/4 seed
  (loss cuối 10⁸ và 10²¹, max dọc quỹ đạo tới 10⁹–10²¹ ở cả 4 seed),
  Fira tươi nổ 1/4 seed (8,8×10³). Clip trên q ≤ 2 cứu mọi seed cả hai
  (loss 0,38–2,19); ε=10⁻³ cứu Fira nhưng **không** cứu PreFira (vẫn
  3,7×10⁸ — EMA của q bị chặn ở ~900 vẫn quá lớn), ε=10⁻² mới cứu được.
  Prescaling đổi rủi ro coupling lấy rủi ro trí nhớ spike.
- **ρ, τ, transport đều là hiệu ứng bậc hai.** ρ=0,8 tốt nhất ở benign
  (1,52) và shift nhiễu ×10 (1,61 so Fira 2,37), ρ=0 tốt nhất khi optimum
  trôi (2,11 so ρ=0,99: 2,56). τ dài tốt hơn τ ngắn (τ=250: PreFira 1,05
  so τ=5: 1,76 — refresh thường xuyên đưa nhiễu vào cơ sở). Transport
  momentum đúng hình học (cosine với momentum thật luôn ≥ giữ nguyên tọa
  độ, chênh rõ khi cơ sở xoay mạnh: 0,476 so 0,105 ở nhiễu 85°) nhưng
  trên quadratic hiệu ứng lẫn trong nhiễu seed (thắng ở τ=5/125, thua ở
  τ=25).
- **Chi phí trạng thái của PreFira đúng là không đáng kể.** Ma trận
  1024×1024, rank 64: Adam đầy đủ 3.145.728 float, GaLore/Fira 262.144,
  PreFira 263.168 (+1.024 = đúng O(n)), error feedback đầy đủ cộng thêm
  1.048.576. Bảo chứng hội tụ không cần buffer full-rank là điểm bán hàng
  thật của bài báo.

## Giới hạn

Đồ chơi tổng hợp: không tái lập pretraining/fine-tuning của bài báo, không
dựng đúng oracle phân kỳ phụ lục C.2 (oracle hai điểm ở đây lấy số Hình 2
và tự kiểm chứng bằng liệt kê + oracle ma trận), quadratic lành có độ cong
theo hàng và nhiễu đẳng hướng nên kết luận "residual đơn vị thắng" phụ
thuộc thang η/độ cong của đồ chơi. Vụ nổ q-spike xảy ra ở η cố định không
decay và ε=10⁻⁸; chứng minh của bài báo cho phép η ≤ c/L với hằng số phụ
thuộc ε/α nên không mâu thuẫn định lý — nó chỉ ra hằng số đó phải nhỏ thế
nào và clip trên rẻ ra sao.

## Chạy

```bash
python3 -m unittest discover -s tests   # 28 test
python3 benchmarks/bench_prefira.py     # 15 bảng, ~72 giây
```

## English summary

Toy simulation of PreFira (arXiv:2612.27732). Reproduces Fira's two
failure mechanisms exactly: zero column scaling traps the iterate forever
(grad norm pinned at 0.5 for 5,000 steps; only lower clipping rescues,
historical prescaling alone does not), and same-sample coupling flips the
expected alignment from +1.5 (historical) to −25/18 (fresh), with sign
flip at coupling strength ≈0.519 and batch averaging diluting the
covariance as 1/B. A 2×1 matrix oracle shows the adverse coupling arising
from the q formula itself (−46/9 fresh vs +34/9 historical), amplified by
momentum β₁. Beyond the paper: q is unbounded above — when a column's
projected gradient vanishes under live momentum, q spikes to 10²–10⁸ and
the EMA prolongs the spike, exploding rank-1 runs (2/4 seeds) worse than
fresh Fira (1/4); an upper clip on q rescues every seed while ε=1e-3 does
not rescue PreFira. On a benign quadratic PreFira beats Fira (median loss
1.53 vs 1.91) but an unscaled SGD residual beats both (0.39) because the
norm ratio under-scales (mean q ≈ 0.33).
