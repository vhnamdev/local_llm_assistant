# NIMO V5 — Tổng hợp bốn bước

Cập nhật: 2026-12-06 KST. Bước 1–3 đã chạy; bước 4 đã chuẩn bị và cố định mô hình, **chưa đánh giá độc lập vì thiếu dữ liệu human/ASR**.

Các điểm dưới đây là exact match toàn bộ action; bảng chính dùng constrained decoding. Các tập cũ và synthetic v1 đều là dữ liệu phát triển, không phải final test độc lập.

| Bước | Công việc | Kết quả và giới hạn |
|---|---|---|
| 1 | Chọn epoch theo hệ SLM + Decision Model | 44 epoch, 353 ứng viên validation; chọn epoch27/skill/alpha1. Regression 95,60%, hơn matched control 94,70% nhưng dưới SLM 97,20%. Cả hai selector cùng 99,15% validation. |
| 2 | Cố định development mới | 40 nhóm tác giả định nghĩa, 162 câu, 324 dòng hai trạng thái tay; selection và diagnostic mỗi phần 81 câu. Đã kiểm tra trùng với 30 file cũ. AI-authored, chưa được người kiểm duyệt; tách skeleton không chứng minh độc lập ngữ nghĩa. |
| 3 | Đối chứng loss smoothing 0 và 0,05 | 6 run, 3 seed mỗi nhánh, 30 epoch/run, 193 ứng viên selection. Chọn smoothing0,05/seed42/epoch10/category/alpha1. Regression tăng lên97,50%, diagnostic vẫn90,12%. |
| 4 | Human-authored và ASR độc lập | Đã cố định checkpoint/hash, quy trình và tiêu chí so sánh. Chưa tìm thấy dữ liệu phù hợp; không có điểm final test hay ASR thực tế. Không đánh dấu hoàn tất. |

## So sánh trên cùng tập cũ

| Tập | SLM baseline | Hybrid bước 1 | Hybrid bước 3 |
|---|---:|---:|---:|
| Validation cũ | 684/702 (97.44%) | 696/702 (99.15%) | 694/702 (98.86%) |
| Dev cũ | 94/98 (95.92%) | 94/98 (95.92%) | 94/98 (95.92%) |
| Regression | 1944/2000 (97.20%) | 1912/2000 (95.60%) | 1950/2000 (97.50%) |

| Regression | SLM | Hybrid bước 1 | Hybrid bước 3 |
|---|---:|---:|---:|
| Missed stop | 8/40 | 6/40 | 8/40 |
| Cả hai trạng thái đúng | 968/1000 | 941/1000 | 971/1000 |
| Fixed / Regressed so với SLM | — | 8 / 40 | 9 / 3 |

Bước 1 và bước 3 có lịch training, tiêu chí và tập chọn khác nhau; bảng này so sánh kết quả, không phải ablation chỉ thay một biến. Bước 3 có đối chứng loss riêng trên cùng ngân sách; ba seed chưa chứng minh lợi ích tổng quát của smoothing.

## Development mới

| Tập | SLM | Hybrid bước 3 | Family exact SLM → hybrid |
|---|---:|---:|---:|
| selection | 150/162 (92.59%) | 157/162 (96.91%) | 90.10% → 94.17% |
| diagnostic | 146/162 (90.12%) | 146/162 (90.12%) | 90.00% → 90.00% |

Diagnostic: sửa2 dòng trạng thái của câu hỏi hoạt động, làm sai2 dòng lời khen thành follow; tổng exact không tăng. Các checkpoint bước1 chưa được đo trên tập mới, nên không điền điểm suy đoán cho chúng. Các tập này đã được quan sát và vẫn chỉ là development.

## Cấu hình cố định cho bước 4

- SLM: `/home/ansl/hoang_nam_workplace/local_llm_assistant/brain/checkpoints/nimo_v43_js00/best.pt`; SHA256 `63b7e9754f16e54eb87104d7128217112e6940cb59a0a2df8f14d5e797717881`.
- Decision: `/home/ansl/hoang_nam_workplace/local_llm_assistant/brain/checkpoints/nimo_v5_step3_smooth_seed42/epoch_010.pt`; SHA256 `79e4db598ca51e6b012db856833d119d47058512d2c9fb859094d5ed5503831c`.
- Guidance: category, alpha1, uniform floor mix0,02; SLM vẫn sinh skill, arguments và EOS.
- SLM 4.881.920 tham số; Decision 77.736; tổng 4.959.656, dưới5 triệu. ASR/vision/controller không nằm trong con số này.
- Không chọn lại checkpoint/alpha/seed bằng final test. Giữ SLM làm baseline chính; hybrid là ứng viên thí nghiệm.

Chưa có file câu lệnh mới do người viết/kiểm duyệt và audio/ASR thực tế. Cần đường dẫn dữ liệu và thông tin nguồn; kiểm duyệt lại synthetic v1 không biến nó thành final test độc lập. Quy trình nhập dữ liệu và đánh giá ở `brain/NIMO_V5_STEP4_README.md`.

## Kết luận hiện tại

Chưa đạt mục tiêu99–100% độc lập. Bước3 tăng regression0,30 điểm phần trăm nhưng không tăng diagnostic; missed stop và lỗi lời khen→follow vẫn còn. Không đưa hybrid lên robot dựa trên kết quả này. Không có số liệu Pi, ASR, physical task success hay final-test accuracy.

10 unit test của bước3 đã đạt. Bước4 mới kiểm tra hash và chuẩn bị giao thức; chưa chạy bài kiểm thử human/ASR. Batch CUDA2000 dòng bước3: SLM1,531s, hybrid1,576s, một lượt không warmup; không phải latency mỗi yêu cầu hoặc trên Pi.

Bằng chứng: `brain/evaluation_reports/nimo_v5_hybrid_checkpoint_selection/`, `brain/data/nimo_v5_development_v1/`, `brain/evaluation_reports/nimo_v5_step3/`, `brain/evaluation_reports/nimo_v5_step4/`.
