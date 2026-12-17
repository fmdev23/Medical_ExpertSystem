# Y-AI · Cấu trúc dự án và quy ước làm việc

Tài liệu này mô tả cấu trúc đang chạy tại thư mục gốc. [README](../../README.md) trình bày thiết lập và các lựa chọn cấu hình. [Bàn giao 5.3.4](../phases/phase_5_3_4/01_BAO_CAO_PHASE_5_3_4.md) ghi các quyết định và giới hạn của lần thay đổi cấu trúc này.

## Chạy trên Windows

Dùng PowerShell ở thư mục chứa `app.py`. Nếu đã có môi trường thì dùng lại. Khi cần tạo mới, chạy `py -m venv .venv` và `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`. Kiểm tra và khởi động bằng các lệnh sau.

```powershell
$p = '.\.venv\Scripts\python.exe'
& $p -B train.py --check-setup
& $p app.py
```

Khi kích hoạt môi trường, `python app.py` là lệnh tương đương. Có thể dùng `start.cmd` hoặc `start.ps1`. Để thử offline, đặt `$env:CHAT_PROVIDER='disabled'` và `$env:ALLOW_CLOUD_CHAT='false'` trước khi chạy. Để tránh ghi vào phiên thật, đặt `$env:YAI_STORE_PATH` trỏ đến một tệp SQLite mới trong thư mục thử nghiệm riêng. Không đưa `.env` hay dữ liệu người dùng vào Git.

## Bản đồ trách nhiệm

| Vị trí | Trách nhiệm |
|---|---|
| `app.py`, `environment.py`, `storage.py` | Flask, cấu hình môi trường, phiên và SQLite. `templates/` chứa HTML và `static/` chứa CSS, JS. `static/app.js` xử lý hiển thị, SSE, JSON và phiên theo tab. |
| `nlp_text.py`, `nlp.py`, `medical_entities.py`, `symptom_ranking.py`, `assertion_model.py` | Chuẩn hóa, ánh xạ ký tự, thực thể, xếp hạng và trạng thái đề cập. |
| `conversation.py`, `chatbot.py`, `intent_router.py`, `symptom_slots.py`, `turn_semantics.py`, `response_plan.py` | Facts, thông tin bổ sung, câu hỏi, ý định, ngữ cảnh cảm xúc và phản hồi. |
| `safety.py`, `knowledge_base.py`, `knowledge_base/`, `diagnosis.py` | Cảnh báo, quy tắc có nguồn và khả năng đối chiếu ML có điều kiện. `engine.py`, `rules_vie.py` còn phục vụ đường suy luận cũ và nghiên cứu. |
| `providers.py`, `semantic_cloud.py`, `semantic_reconciliation.py`, `cloud_api.py`, `shadow_mode.py` | Provider tùy cấu hình, gọi dịch vụ, kiểm tra đề xuất và đối chiếu. Khóa giữ ở môi trường cục bộ. |
| `train.py`, `diagnosis_data.py`, `diagnosis_training.py`, `extension_training.py` | Nạp dữ liệu, huấn luyện, chọn và đánh giá mô hình theo từng nhiệm vụ. |
| `scripts/` | Chương trình huấn luyện NLP, benchmark, đánh giá hồi quy, kiểm tra tiến trình và trình duyệt. Dùng `python -m scripts.<tên_module>` từ gốc cho các module Python. |
| `test_app.py`, `tests/`, `tests/fixtures/` | Test API nền và hàm dùng chung, test theo giai đoạn, kịch bản hội thoại và kiểm tra Chrome. `.github/workflows/` chứa lệnh CI. |
| `data/` và `data/raw/` | Manifest, schema, tập đối chiếu phiên bản hóa và dữ liệu nguồn cục bộ. Tôn trọng điều kiện sử dụng từng nguồn. |
| `artifacts/` | Checkpoint, cấu hình, lịch sử huấn luyện, báo cáo máy đọc và bằng chứng trình duyệt. Nhiều tài sản chỉ tồn tại cục bộ. |
| `docs/`, `context_y-ai/`, `Y_AI_PROJECT_CONTEXT.md`, `Y_AI_PHASE3_AUDIT_AND_ROADMAP.md` | Hướng dẫn chính thức, bằng chứng, quyết định cũ và ngữ cảnh lịch sử. |
| `.runtime/`, `.run-tmp/`, `.codex/work/` | Dữ liệu ứng dụng, tệp tạm của runner và điều tra cục bộ. `.codex/config.toml` là cấu hình riêng, ngoài thư mục làm việc tạm. |

## Tái lập mà vẫn bảo toàn bằng chứng

- Kiểm thử bằng `python -B -m unittest discover -v`, hoặc `python -B -m unittest tests.test_orchestration -v`. Khi gọi một bộ đã chuyển, dùng dạng `tests.test_phase5_3_3`. Các lệnh và yêu cầu chạy Chrome có tại [kết quả kiểm thử](../phases/phase_5_3_4/02_KET_QUA_KIEM_THU.md).
- Các điểm vào nghiên cứu gồm `python train.py --train-diagnosis --output-dir artifacts/diagnosis-research/<mã-lần-chạy>`, `python -m scripts.train_nlp_v2 --help` và `python -m scripts.train_nlp_v3_ner --help`. Thay phần trong ngoặc nhọn bằng thư mục mới. Kiểm tra dữ liệu, seed và tùy chọn trước khi huấn luyện. Không ghi vào các checkpoint đang dùng.
- Đánh giá bằng các module `scripts.evaluate_dialogue`, `scripts.evaluate_nlp_v3`, `scripts.evaluate_phase3`, `scripts.benchmark_phase4` và `scripts.evaluate_phase5_3_3`. Xem `--help` để chọn split, manifest và đường dẫn mới. Lưu phiên bản nguồn và hash đi kèm kết quả.
- Khi chuẩn bị bảo vệ, đối chiếu `data/datasets.json`, `data/ddxplus_model_manifest.json`, `artifacts/experiments.csv`, `artifacts/experiments.json`, các thư mục `artifacts/nlp_v2/`, `artifacts/nlp_v3/`, `artifacts/bao-ve*/`, `docs/evidence/` và bằng chứng từng phase. Không suy ra có bản sao từ xa chỉ vì tệp tồn tại trên máy.

## Đặt tệp và chuyển thư mục

Đặt test mới trong `tests/`, fixture đi kèm trong `tests/fixtures/`. Dữ liệu đánh giá có schema, manifest và nhiều runner dùng chung tiếp tục thuộc `data/`. Đặt kết quả có giá trị tái lập trong `artifacts/<phase>/<lần-chạy>/`, điều tra tạm trong `.codex/work/<phase>/`, tài liệu chính thức trong `docs/phases/<phase>/`. Dùng `docs/architecture/` cho hướng dẫn dùng chung. Không tạo báo cáo trùng ở thư mục gốc.

Giữ `test_app.py` ở gốc vì evaluator còn import `unpack`, `web` và kiểm tra danh sách module nền. Chưa chuyển runtime vào `src/` vì import trực tiếp, đường dẫn theo `__file__`, tệp tĩnh Flask, khả năng nạp joblib và lệnh khởi động cần được kiểm chứng cùng nhau. Tách `scripts/` sau khi lập bản đồ lệnh CI, subprocess và các manifest. Giữ tài liệu cũ tại chỗ để bảo toàn liên kết. Không tạo module chuyển tiếp trùng mã. Mọi lần chuyển tiếp theo cần so sánh discovery, hash tài sản, khởi động, khôi phục phiên và hồi quy giao diện.
