# Danh mục bảo toàn và kế hoạch dọn dự án

Phạm vi là phân loại để bàn giao. Không xóa, nén lại hay di chuyển kho dữ liệu trong đợt này. Đường dẫn tính từ gốc dự án. Ký hiệu `*` chỉ nhóm tệp có cùng trách nhiệm. Một tệp có thể có nhiều giá trị, bảng ghi mục đích ưu tiên.

## Tài sản đang sử dụng

| Nhóm | Đường dẫn | Phụ thuộc, khả năng tái lập và lý do giữ |
|---|---|---|
| KEEP_RUNTIME | `app.py`, `start.cmd`, `start.ps1`, `requirements.txt`, `environment.py`, `.env.example` | Đường khởi động Windows, cấu hình và gói Python. Giữ nguyên khi tổ chức lại mã. |
| KEEP_RUNTIME | `conversation.py`, `chatbot.py`, `intent_router.py`, `turn_semantics.py`, `response_plan.py`, `storage.py` | Điều phối, hồ sơ và khôi phục phiên. Giữ cùng hợp đồng API và các kiểm tra hội thoại. |
| KEEP_RUNTIME | `nlp.py`, `nlp_text.py`, `assertion_model.py`, `medical_entities.py`, `symptom_*.py`, `safety.py` | Xử lý tiếng Việt, nhận biết bằng chứng và ưu tiên an toàn. Cần cho bản offline. |
| KEEP_RUNTIME | `diagnosis.py`, `knowledge_base.py`, `knowledge_base/patient_guidance.json`, `knowledge_base/rule_sources.json`, `templates/`, `static/` | Quy tắc, nguồn, bộ nạp mô hình và giao diện. Phải kiểm thử đường dẫn khi đổi gốc Flask. |
| KEEP_RUNTIME | `providers.py`, `semantic_cloud.py`, `semantic_reconciliation.py`, `cloud_api.py`, `shadow_mode.py` | Tùy cấu hình, có import ở luồng ứng dụng và bộ thử provider. Bản offline vẫn cần import thành công. |
| KEEP_RUNTIME | `.runtime/`, `.env` | Dữ liệu người dùng và cấu hình riêng, không thể tái tạo an toàn. Không đưa vào gói bảo vệ, không đọc nội dung phiên thật cho QA. |
| KEEP_RESEARCH | `data/raw/`, `data/datasets.json`, `data/ddxplus_model_manifest.json`, `data/*.jsonl`, `data/*schema*.json` | Nguồn, khóa phiên bản, split và nhãn. Giữ cả dữ liệu bị ignore, không mặc định tải lại được. |
| KEEP_RESEARCH | `train.py`, `diagnosis_data.py`, `diagnosis_training.py`, `extension_training.py`, `engine.py`, `rules_vie.py`, `scripts/` | Tái lập xử lý dữ liệu, ma trận thí nghiệm, baseline và đánh giá. Các runner còn phụ thuộc đường dẫn tương đối và module gốc. |
| KEEP_RESEARCH | `artifacts/*_best.joblib`, `artifacts/assertion_*.joblib`, `artifacts/nlp_v2/`, `artifacts/nlp_v3/`, `artifacts/extensions/` | Checkpoint và kết quả gốc. Một số còn được runtime dò tìm. Huấn luyện lại có thể khác byte, không thay thế bằng bản tái huấn luyện. |
| KEEP_RESEARCH | `tests/`, `test_app.py`, `.github/workflows/`, `artifacts/phase5_2/browser-driver/` | Discovery, Chrome, fixture khóa và CI. Node/Playwright cục bộ được dùng lại qua `YAI_PLAYWRIGHT_PATH`. Không xóa vì thấy tên `node_modules`. |
| KEEP_DEFENSE | `artifacts/experiments.csv`, `artifacts/experiments.json`, `artifacts/train.log`, `artifacts/diagnosis_sparse_matrix.json`, `artifacts/diagnosis_dialogue_study.json` | 21 tổ hợp, tham số, lịch sử và chênh lệch giữa dữ kiện đầy đủ với hội thoại. Bằng chứng gốc có giá trị ngay cả khi chạy lại được. |
| KEEP_DEFENSE | `artifacts/bao-ve/`, `artifacts/bao-ve-20261204/`, `artifacts/doi-chieu-mo-hinh-20261205/`, `docs/evidence/phase5_1/` | Giữ hình, bảng so sánh, ma trận nhầm lẫn, slide hoặc tài liệu thuyết minh đang có. Cần kiểm quyền phân phối trước khi chia sẻ. |
| KEEP_DEFENSE | `artifacts/phase5_3_4/`, `docs/phases/phase_5_3_4/`, `docs/architecture/PROJECT_STRUCTURE.md` | Trước/sau, log lỗi và đối chứng, live, SQLite tổng hợp, ảnh Chrome và chỉ dẫn tái lập. Chỉ chia sẻ phần đã kiểm tra. |
| KEEP_HISTORY | `artifacts/phase1*/` đến `artifacts/phase5_3_3/`, `artifacts/dialogue-*.json`, `docs/*.md` | Kết quả từng mốc, bao gồm các lần thất bại. Có tập dữ liệu cũ được runner khác dùng lại. |
| KEEP_HISTORY | `Y_AI_PROJECT_CONTEXT.md`, `Y_AI_PHASE3_AUDIT_AND_ROADMAP.md`, `context_y-ai/MASTER_PROMPT_READ_ONLY_YAI_AUDIT.md` | Đối chiếu yêu cầu với thiết kế và bằng chứng thực tế. Giữ lịch sử tại đường dẫn đang được tham chiếu. |

## Tệp sinh ra và ứng viên cần kiểm tra riêng

| Nhóm, đường dẫn | Mục đích và tham chiếu | Tái lập, giá trị bảo vệ | Đề xuất và độ tin cậy |
|---|---|---|---|
| GENERATED · `.venv/` | Môi trường dùng bởi ứng dụng, lệnh khởi động và test | Có thể dựng từ requirements nếu còn bộ cài tương thích. Cần giữ thông tin phiên bản | Giữ trên máy. Không đóng gói môi trường theo mã nguồn. Tin cậy cao. |
| GENERATED · `.codex/work/phase_5_3_4/` | Công cụ kiểm kê, đối chiếu và chạy nhiều suite. `regress.py`, `chromefinal.py` và `finalmeasure.py` còn hữu ích để truy vết | Tái lập một phần, phụ thuộc artifact lịch sử. Các phép đo có giá trị học thuật nằm trong `artifacts/` | Giữ đến sau bàn giao. Trước khi dọn cần chuyển công cụ tái sử dụng vào runner bền vững nếu còn cần. Tin cậy cao. |
| CANDIDATE_ARCHIVE · `artifacts/Goi_bao_ve_Y_AI_2026-12-04.zip` | Gói trình bày cũ có thể liên quan hai thư mục `bao-ve*` | Chưa xác minh có thể tạo lại đúng bản. Giá trị bảo vệ cao | Lập danh sách thành viên, hash và phiên bản trước khi chuyển kho. Tin cậy trung bình về khả năng trùng. |
| CANDIDATE_ARCHIVE · `artifacts/baseline-20261108-200350.zip` | Ảnh chụp baseline cũ, chưa loại trừ có tệp độc nhất | Chưa chứng minh tái lập, quan trọng khi so sánh lịch sử | Chỉ chuyển nếu vẫn truy xuất được và có manifest. Tin cậy thấp về nội dung trùng. |
| CANDIDATE_DELETE · `__pycache__/`, `scripts/__pycache__/`, `tests/__pycache__/` nếu tồn tại | Bytecode theo phiên bản Python, được import tạo lại | Tái lập từ mã, không có giá trị thí nghiệm riêng | Kiểm tra tệp thực và tiến trình trước khi dọn. Tin cậy cao với bytecode có nguồn tương ứng. |
| CANDIDATE_DELETE · `.run-tmp/chrome-source-*/` | Bản làm việc trình duyệt từ các lần chạy cũ | Có thể tạo lại phần cache, chưa chắc có thể tạo lại tải xuống hoặc ảnh | Xác minh không có tiến trình sử dụng, hồ sơ riêng hay bằng chứng duy nhất. Tin cậy trung bình. |
| REVIEW_REQUIRED · `.run-tmp/browser-probe-hyarcdfy/` | Thư mục thăm dò trình duyệt có sẵn, chưa xác định chủ sở hữu | Chưa rõ khả năng tái lập, có thể chứa hồ sơ | Giữ nguyên, kiểm tra nguồn gốc trước khi phân loại. Tin cậy thấp. |
| REVIEW_REQUIRED · `.codex/config.toml`, `artifacts/deps/` | Thiết lập Codex và phụ thuộc cục bộ | Chưa chứng minh thay thế được hoàn toàn bằng cài mới | Giữ nguyên. Kiểm tra lệnh khởi động và phiên bản trước khi thay đổi. Tin cậy thấp về khả năng loại bỏ. |

## Điều kiện di chuyển

1. Lần này chỉ chuyển 16 `test_phase*.py` sang `tests/`. Đã đối chiếu nội dung, riêng `test_phase2_1_2_closure.py` dùng gốc dự án để tìm `data/`. Không thay nhãn kỳ vọng. Khi chưa stage, Git có thể hiện đường dẫn cũ đã xóa và `tests/` chưa theo dõi. Cần xem cả hai phía khi bàn giao.
2. Trì hoãn di chuyển `test_app.py`, module nghiệp vụ, script và báo cáo lịch sử. Kiểm tra import của evaluator, `BASE_MODULES` trong `scripts/evaluate_nlp_v3.py`, tải dữ liệu theo vị trí, tham chiếu joblib, lệnh gọi con, Windows, CI và liên kết tài liệu trước khi chuyển.
3. `inventory.json` ghi 153 tệp trọng tâm. `preservation.json` xác nhận 7/7 tài sản nền gồm gói DDXPlus, CSV Early Diabetes, hai tệp Acute Inflammations và ba checkpoint, cùng 7/7 nguồn mở rộng theo mốc đã lưu. Ma trận `experiments.csv` vẫn có 7 dòng mỗi bộ. Đây là mẫu kiểm kê có phạm vi, không phải checksum của mọi byte trong ổ đĩa.
4. Trước đợt dọn riêng, kiểm chứng bộ cài và lệnh tái lập, giữ seed, phiên bản, cấu hình, log lỗi, hash và dữ liệu được phép sử dụng. Tách bản trình bày khỏi thông tin xác thực và lịch sử cá nhân. Chưa có ứng viên nào trong bảng được phê duyệt xóa.
