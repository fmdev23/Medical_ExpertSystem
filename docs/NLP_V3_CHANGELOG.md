# Thay đổi trong NLP v3

## 3.0.0

- Tách đoạn báo cáo theo người và ánh xạ span về câu nguyên văn. JSON/SSE có thêm ứng viên và thực thể. Bổ sung đọc nhiệt độ, huyết áp và đường huyết theo đơn vị rõ.
- Xử lý phủ định gõ tắt, phủ định kép, lời dẫn, mệnh đề giả định, quá khứ và sự quay lại hiện tại.
- Gắn câu đáp “hết rồi” vào một triệu chứng đủ rõ. Giữ riêng dữ kiện của gia đình. Cảnh báo cùng lượt ưu tiên trước phần đối chiếu bệnh.
- Chạy thêm phép fit và benchmark PhoNER theo nguồn. Từ điển học từ train dùng như đối chứng.

## 3.0.1, 3.0.2 và 3.0.3

- 3.0.1 bảo toàn khác biệt của “vã” và “và” khi bỏ dấu. Các lời kể “hong” mơ hồ đi vào luồng xem xét và làm rõ.
- 3.0.2 điều chỉnh cú pháp tên bộ phận đi trước người sở hữu, gồm “ngực tui đau” và phủ định tương ứng.
- 3.0.3 mở rộng cue nhận lại chủ thể trong lời kể về nhiều người. Thêm `nlp_version` của bản cuối tại `/api/status`.

## Danh mục file

| Nhóm | File |
|---|---|
| Runtime chỉnh sửa | `app.py`, `nlp.py`, `nlp_text.py`, `medical_entities.py`, `conversation.py`, `chatbot.py`, `symptom_ranking.py` |
| Test và harness cũ chỉnh sửa | `test_app.py`, `scripts/check_chrome.mjs`, `scripts/chrome_source_cases.py`, `scripts/evaluate_dialogue.py`, `scripts/evaluate_nlp_v2_embedding.py` |
| Script mới | `scripts/evaluate_nlp_v3.py`, `scripts/freeze_nlp_v3.py`, `scripts/report_nlp_v3_symptoms.py`, `scripts/train_nlp_v3_ner.py`, `scripts/check_nlp_v3_provider.mjs`, `scripts/nlp_v3_provider_fixture.py`, `scripts/check_nlp_v3_patch.mjs` |
| Dữ liệu kỹ thuật mới | `data/nlp_v3_manifest.json`, `data/nlp_v3_devel.json`, `data/nlp_v3_locked.json`, `data/nlp_v3_patch_locked.json`, `data/nlp_v3_302_locked.json`, `data/nlp_v3_303_locked.json` |
| Hồ sơ mới | `docs/NLP_V2_TO_V3_AUDIT.md` và sáu tài liệu `docs/NLP_V3_*.md` |

Nhánh local `codex/yai-nlp-v3`, HEAD `b6b45451d9a87fa5c60c02c2d0f3d6e0dc952adf`. Các thay đổi chưa commit. Dữ liệu PhoNER, checkpoint thử nghiệm và log benchmark nằm trong thư mục ignore. Phiên Flask demo có SQLite riêng trong `.runtime/`. [Nhật ký tiến độ](NLP_V3_PROGRESS.md) · [Kiểm 15 SHA-256 baseline](../artifacts/nlp_v3/phase2-release-20261205-v303/integrity-recheck.json)
