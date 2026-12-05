# Thay đổi NLP v2

- Bảo toàn `.env`, dữ liệu gốc, DDXPlus, hai UCI và checkpoint trạng thái. Làm việc trực tiếp trên branch `main` của workspace.
- Sửa xung đột dấu ở “hông lưng”, “có đau”, “cũng có” và “hô”. Giữ offset, chủ thể và hiện trạng sau lời kể quá khứ.
- Ghi riêng loại thực thể được nhắc. Dùng TF-IDF để hỏi khi chưa xác định được từ vựng. Ưu tiên câu hỏi cục bộ đã có căn cứ trước LM Studio.
- Bổ sung kịch bản Chrome và test Python. Harness dùng cookie mới giữa các hàng nguồn, đồng thời vẫn thử nút reset thật ở ca hai lượt.
- Lưu các mô hình nghiên cứu dưới `artifacts/nlp_v2/`. [Đánh giá](NLP_V2_EVALUATION.md)

## Danh mục file

| Nhóm | Tạo | Chỉnh sửa |
|---|---|---|
| Runtime | `nlp_text.py`, `medical_entities.py`, `symptom_ranking.py` | `app.py`, `assertion_model.py`, `chatbot.py`, `conversation.py`, `nlp.py` |
| Dữ liệu kỹ thuật | `data/nlp_v2_cases.json`, `data/nlp_v2_dialogues.json` | |
| Huấn luyện và kiểm thử | `scripts/train_nlp_v2.py`, `scripts/benchmark_nlp_v2.py`, `scripts/evaluate_nlp_v2_embedding.py`, `scripts/evaluate_nlp_v2_local.py` | `test_app.py`, `scripts/check_chrome.mjs`, `scripts/chrome_source_cases.py`, `scripts/evaluate_dialogue.py` |
| Hồ sơ | Tám tài liệu `docs/NLP_V2_*.md` | |

Artifact cục bộ nằm dưới `artifacts/nlp_v2/`. Phiên thử riêng trong `.runtime/`. Các đường dẫn dẫn chứng theo từng mốc nằm trong [tiến độ](NLP_V2_PROGRESS.md).
