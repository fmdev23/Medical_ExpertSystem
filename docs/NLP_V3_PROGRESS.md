# Tiến độ Y-AI Giai đoạn 2

Lần làm việc ngày 05/12/2026 tại `D:\NCTU\AI\medical_expert_system`. Baseline `b6b45451d9a87fa5c60c02c2d0f3d6e0dc952adf`. Nhánh `codex/yai-nlp-v3`. Biên bản ghi riêng dưới `artifacts/nlp_v3/phase2-20261205-v1/`.

| Mốc | Tình trạng | Bằng chứng |
|---|---|---|
| M0 · Tái lập baseline | Đã kiểm kê Git, Python, dữ liệu và checkpoint. 44/44 unittest, 329/329 và 21/21 lượt, 56/56 ca nguồn mẫu và 4.832/4.832 hàng nguồn mở rộng trong Chrome. Tái lập 20/20 bộ challenge cũ. | [Kiểm toán](NLP_V2_TO_V3_AUDIT.md) |
| M1 · Hiểu tiếng Việt | Đã sửa phạm vi phủ định, nguồn dẫn, nói giả định, thời gian, chuyển chủ thể, cách viết tắt và từ đồng âm sau bỏ dấu. Thử trên ca đơn, tiếng miền Tây, lỗi gõ, nhiều dấu hiệu và câu có nhiều chủ thể. | [Parser](../nlp.py) · [Luồng xử lý](NLP_V3_ARCHITECTURE.md) |
| M2 · Dữ liệu | Đã khóa dataset kỹ thuật theo phiên bản, giữ development riêng. Đã lấy PhoNER ở revision ghim, kiểm split, schema, nguồn, giấy phép, SHA-256 và lặp sau chuẩn hóa. | [Data card và hướng dẫn gán nhãn](NLP_V3_DATA_CARD.md) |
| M3 · Nhận diện triệu chứng | Đã fit và so word/char TF-IDF, LR, LinearSVC và so retrieval E5. Dùng xếp hạng cục bộ để hỏi xác nhận. Kết quả mô hình tên triệu chứng giữ ở thực nghiệm. | [Fit](../artifacts/nlp_v3/phase2-20261205-v1/classical/results.json) · [Điểm truy xuất](../artifacts/nlp_v3/phase2-20261205-v1/development/retrieval.json) |
| M4 · Medical NER | Đã chạy lookup, luật, LinearSVC và pretrained E5 với đầu BIO trên cùng tập PhoNER gán nhãn công bố. Thêm thực thể số đo cho demo bằng luật. | [Validation](../artifacts/nlp_v3/phase2-20261205-v1/phoner/validation.json) · [Kết quả test](../artifacts/nlp_v3/phase2-20261205-v1/phoner/test-v3.json) |
| M5 · Trạng thái, thời gian và chủ thể | Đã kiểm cue ngữ pháp, bảo toàn span nguyên văn nhiều người, thử bốn fit assertion và đối chứng luật. Giữ LR đã có guard. | [Tập khóa 3.0.0](../artifacts/nlp_v3/phase2-20261205-v1/release/locked-v3.json) |
| M6 · Hội thoại, an toàn và SQLite | Đã kiểm cập nhật hết và tái phát, tham chiếu ngắn, isolation, khôi phục phiên, xóa qua nút hội thoại mới, sidebar và tóm tắt. Đóng khóa riêng 3.0.1, 3.0.2 và 3.0.3 khi xử lý lỗi mới. | [Phiên 32 lượt](../artifacts/nlp_v3/phase2-release-20261205-v303/long-chrome/sylhet-303.json) · [Chrome 3.0.3](../artifacts/nlp_v3/phase2-release-20261205-v303/chrome-locked/locked.json) |
| M7 · Embedding và provider | Đã đo E5 ONNX và Qwen thật, kiểm mất kết nối và JSON lỗi qua Chrome. Giữ mô hình nặng ngoài demo mặc định. | [Chrome LM Studio](../artifacts/nlp_v3/phase2-20261205-v1/lmstudio/live-chrome.json) · [Kiểm lỗi provider](../artifacts/nlp_v3/phase2-release-20261205-v303/chrome-provider/fallback.json) |
| Tích hợp và phát hành local | NLP 3.0.3 chạy demo cổng 10017, 52/52 unit, 329/329 và 21/21 lượt hồi quy cũ, 45/45 lượt development, 14/14 lượt bộ khóa mới trong Chrome. Lượt bulk khớp 4.832/4.832 hàng nguồn. Đã kiểm 15 hash baseline. | [Đánh giá](NLP_V3_EVALUATION.md) · [Vận hành](NLP_V3_USAGE.md) · [Danh mục file](NLP_V3_CHANGELOG.md) |

Đã lưu biên bản 3.0.0 dù gặp một ca bỏ sót cảnh báo. Hai vòng sửa đầu lần lượt còn bỏ sót chủ ngữ sở hữu bộ phận và còn gộp nhầm người trong một ca. 3.0.3 khóa tập mới trước khi chạy. Tập đánh giá hội thoại tiếng Việt gán nhãn độc lập và đại diện bệnh nhân vẫn là giới hạn. Thử nghiệm PhoNER có nguồn nhãn bên ngoài cho tác vụ span ở miền tin tức.

Khi tiếp tục, đọc `git status` và freeze trước khi chạy lại. Kết quả viết vào thư mục có tag mới. Nhánh hiện tại có thay đổi local chưa commit. Demo 10017 có SQLite riêng.
