# Ghi chú báo cáo: Text-to-Triples (WebNLG)

Cập nhật 18/12/2026. Số liệu lấy từ file log, file metric và file dự đoán trong gói này. Mục chưa có ghi "chưa có".

## 1. Dữ liệu
Nguồn `GEM/web_nlg`, nhánh `refs/convert/parquet`, chỉ thư mục `en/` (bản mặc định có cả tiếng Nga).

| Tập | Số dòng |
|---|---|
| Train | 35.426 |
| Validation | 1.667 |
| Test | 1.779 |

Xử lý (`common.py`): đảo chiều (văn bản là đầu vào, bộ ba là nhãn); đổi `_` thành khoảng trắng, bỏ ngoặc kép bao quanh; loại trùng, sắp alphabet, nối bằng ` ## `. Khi chấm: so khớp cả bộ ba, không phân biệt hoa thường, không xét thứ tự. Validation/test dùng một văn bản mỗi dòng. Chưa chuẩn hóa ngày tháng và số.

## 2. Mô hình 1: Transformer tự cài (`transformer.py`, `train_transformer.py`)
- 6 encoder + 6 decoder, d_model 512, 8 heads, d_ff 2048, dropout 0,1, post-norm, chia sẻ ma trận embedding.
- Tham số: 48.234.496. Tokenizer BPE byte-level, từ vựng 8.000, chỉ học trên train.
- Max length 256; batch 64; Adam (β 0,9/0,98), lịch Noam warmup 4.000; label smoothing 0,1; fp16; seed 42; greedy.
- Tối đa 40 epoch, dừng sớm sau 6 epoch không cải thiện.
- Thực tế: dừng ở epoch 26, tốt nhất epoch 20 (val loss 0,1564).
- Thời gian train: 2.392 giây (khoảng 40 phút), Tesla T4 (Kaggle). Bộ nhớ GPU đỉnh: chưa có.

## 3. Mô hình 2: Qwen2.5-1.5B-Instruct + LoRA (`train_llm.py`, `config_llm.json`)
- Tổng tham số 1.548.072.448; huấn luyện 4.358.144 (0,2815%).
- LoRA r=16, alpha=32, dropout 0,05 trên q/k/v/o_proj; loss chỉ trên phần trả lời.
- Max length 512; max new tokens 256; greedy; 2 epoch; batch 4 x tích lũy 4; lr 2e-4; warmup 100; cosine; fp16; seed 42.
- Train: 4.430 bước, 8.805 giây (khoảng 2 giờ 27 phút), Tesla T4 (Colab), bộ nhớ GPU đỉnh 5,63 GB.
- Eval loss: 0,0869 (bước 500) xuống 0,0288 (bước cuối).
- Thư viện (ghi ở phiên Colab): datasets 5.0.1, peft 0.22.0, transformers 5.24.1. Phiên bản torch trên GPU: chưa có.

## 4. Cải tiến phương pháp
Không cài đặt, không đánh giá. Báo cáo có mục "Proposed Improvements (Not Implemented)" nêu ý tưởng: copy mechanism cho Transformer tự cài, beam search, danh sách quan hệ trong prompt cho Qwen, chuẩn hóa giá trị, chọn mô hình bằng domain giữ lại, tinh chỉnh theo phần thưởng F1, lọc cạnh đồ thị theo support. Chưa có số liệu cho các ý này. Batch 16 từng tràn bộ nhớ, đã giảm xuống 4 kèm tích lũy gradient và gradient checkpointing; đây là chỉnh kỹ thuật, không tính là cải tiến.

## 5. Metric trên test (1.779 dòng)

| Mô hình | Micro P | Micro R | Micro F1 | Macro F1 | Exact-set | Không parse được |
|---|---|---|---|---|---|---|
| Transformer tự cài | 0,243 | 0,254 | 0,248 | 0,209 | 0,049 | 1,5% |
| Qwen2.5-1.5B LoRA | 0,416 | 0,463 | 0,438 | 0,439 | 0,250 | 3,3% |

Validation (1.667 dòng): Transformer tự cài F1 0,812, exact-set 0,467; Qwen F1 0,910, exact-set 0,758.

Theo số bộ ba (test, micro F1 Qwen / tự cài): 1 bộ ba 0,342 / 0,026; 2 bộ ba 0,451 / 0,200; ≥3 bộ ba 0,444 / 0,277. Theo domain: xem `logs/*_metrics.json`, `logs_scratch/*_metrics.json` và Bảng V của báo cáo.

## 6. Phân tích lỗi
- Domain chỉ có ở test: Film, MusicalWork, Scientist (813/1.779 dòng), trùng với mô tả chính thức của WebNLG+ 2020. F1 Qwen 0,189 / 0,044 / 0,268; tự cài 0,000 / 0,000 / 0,008.
- CelestialBody và City có trong validation nhưng test F1 rất thấp (Qwen 0,012 và 0,267; tự cài 0,000 và 0,000).
- Recall theo quan hệ, lấy quan hệ trong validation làm đại diện cho quan hệ lúc train: Qwen 0,568 (có) và 0,088 (không); tự cài 0,324 và 0,004.
- Mức bám sát văn bản: tỷ lệ chủ thể dự đoán có từ trùng văn bản đầu vào. Test: tự cài 37,3%, Qwen 98,0%, nhãn chuẩn 99,9%. Validation: tự cài 98,5%. Tức là tự cài thường viết về thực thể không có trong văn bản (ví dụ "Alex Tyus" cho đoạn về Ciudad Ayala).
- Chủ thể và quan hệ đúng nhưng sai đối tượng: Qwen 454/5.639 bộ ba chuẩn, tự cài 64/5.639.
- Qwen thêm đơn vị vào giá trị (ví dụ "(kilometres)"), đổi tên thực thể ("Stavropol'" thay "Stavropolis"), thêm bộ ba không có trong văn bản. Nguyên nhân là giả thuyết, chưa kiểm chứng.

## 7. Knowledge Graph hợp nhất trên test (`build_kg.py`)

| | Qwen | Tự cài | Chuẩn |
|---|---|---|---|
| Bộ ba dự đoán | 6.283 | 5.905 | 5.639 |
| Cạnh duy nhất | 2.833 | 1.942 | 770 |
| Nút | 1.567 | 1.638 | 718 |
| Quan hệ | 538 | 236 | 220 |
| Cạnh đúng | 478 | 248 | -- |
| Precision / Recall cạnh | 0,169 / 0,621 | 0,128 / 0,322 | -- |

## 8. Phần còn thiếu
- Cải tiến thực nghiệm (chỉ có mục nêu ý tưởng).
- Tên thành viên, lớp, trường và link GitHub trong báo cáo (đang ghi [TBD] màu đỏ).
- Bộ nhớ GPU đỉnh của Transformer tự cài.

## 9. File kèm theo
`logs/`, `predictions/` (Qwen); `logs_scratch/`, `predictions_scratch/` (tự cài); `predictions_kg_edges.csv`, `predictions_scratch_kg_edges.csv`; `report/` (main.tex và hình); `analyze.py`, `analyze_grounding.py`, `build_kg.py`. Không kèm checkpoint (`best.pt`, `last.pt`) và adapter Qwen (ở Google Drive, `kg_llm/best_adapter`).
