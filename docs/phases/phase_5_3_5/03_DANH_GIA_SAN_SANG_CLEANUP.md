# Phase 5.3.5 · Danh mục bảo toàn và điều kiện dọn dẹp

**Đủ cơ sở lập danh mục, chưa đủ cơ sở xóa tự động.** Không xóa hoặc di chuyển dữ liệu trong đợt này. Không dùng trạng thái untracked hay ignored làm tiêu chí xóa.

## Những tài sản cần bảo toàn

| Nhóm | Vị trí | Quyết định |
|---|---|---|
| Runtime | `app.py`, `chatbot.py`, `conversation.py`, `intent_router.py`, NLP, assertion, Safety, `storage.py`, `knowledge_base.py`, `knowledge_base/`, `static/`, `templates/`, cấu hình khởi chạy và requirements | Giữ cùng phiên bản. Cần chạy cả JSON, SSE, reload và kiểm tra trạng thái sau restart khi thay cấu trúc. |
| Runtime có điều kiện | `diagnosis.py`, `diagnosis_data.py`, `providers.py`, `cloud_api.py`, `semantic_cloud.py`, `semantic_reconciliation.py`, `turn_semantics.py`, `response_plan.py`, `shadow_mode.py`, manifest và checkpoint | Không suy ra module thừa vì lần chạy offline không gọi. Tách quyền truy cập khóa và cơ sở dữ liệu người dùng khỏi tài liệu, fixture và log. |
| Huấn luyện và nghiên cứu | `train.py`, `diagnosis_training.py`, `extension_training.py`, `engine.py`, `rules_vie.py`, `data/raw/`, manifest, bộ assertion và báo cáo thí nghiệm | Giữ nguyên ba mục tiêu riêng. Cả 21 dòng trong `artifacts/experiments.csv` được bảo toàn. Không chạy lại huấn luyện. |
| Đánh giá | `test_app.py`, `tests/`, `scripts/`, fixture cũ và mới, `.github/workflows/`, bộ khóa hash, phiên bản và cấu hình môi trường | Giữ cả fixture gốc và revision. Không thay kết quả cũ bằng lần chạy mới. |
| Bảo vệ đồ án | `docs/`, `context_y-ai/`, tài liệu gốc, biểu đồ, ví dụ hội thoại, báo cáo huấn luyện, log và minh chứng Chrome | Tạo chỉ mục theo phiên bản. Chỉ chuyển bản đã lọc dữ liệu cá nhân vào tài liệu công khai. |
| Lịch sử | `artifacts/phase*/`, các lần chạy thăm dò, dữ liệu baseline, thử nghiệm lỗi và các tập đã mở | Giữ bản lần đầu. File lệnh lịch sử có thể trỏ tới đường dẫn cũ. |
| Có thể tái tạo một phần | `.venv/`, cache bytecode, fixture dẫn xuất đã có script, SQLite chỉ chứa phiên giả lập | Có thể dựng lại môi trường khi còn đủ gói và phiên bản. Thời gian đo và đầu ra provider không tái tạo được chính xác. |
| Cần phân loại tiếp | `.run-tmp/`, `.runtime/`, `.codex/work/` và thư mục thí nghiệm có tên gần nhau | Kiểm tra từng chủ sở hữu, tham chiếu, hash và vai trò của tệp. Có thể chứa trạng thái phiên, lệnh đo, kết quả tạm hoặc bằng chứng duy nhất. Giữ nguyên. |

## Kiểm tra toàn vẹn

`artifacts/phase5_3_5/preservation.json` chứa SHA-256 kỳ vọng và thực đo. Đối chiếu với `artifacts/phase5_3_4/preservation.json` và `inventory.json`. Khớp 21/21 tệp gồm 4 nguồn dữ liệu chẩn đoán, 3 checkpoint bệnh, 7 tài sản mở rộng, 5 tệp metadata/kết quả/fixture và 2 checkpoint assertion. Đây là số tệp kiểm hash, độc lập với số tổ hợp thuật toán.

| Tài sản | SHA-256 |
|---|---|
| DDXPlus · BernoulliNB | `325d6c144f92c565768afecc48f2a911d343c76b02c7209001bb036c4093310c` |
| Early Diabetes · ExtraTrees | `a161d8dad082c618cf4e0180fca89ee4d3fcd7f2c5d6c83f94320574b338a7a9` |
| Acute Inflammations · Logistic Regression | `e5e6453bc0fd76b238d5f2df597571aa48d9045bd1b88b18390fafb3c861efad` |

`git ls-files artifacts` không trả về tệp nào. Máy mới chỉ có nội dung Git sẽ thiếu các checkpoint, kết quả nghiên cứu, log thật và bộ điều khiển Playwright cục bộ đang dùng. Bản đồ mã đầu đợt ở `source.json`. Đối chiếu mã nguồn, tệp cấu hình mẫu, tình trạng thực tế của từng thư mục và chính sách cấp phép trước khi lập gói phục hồi.

## Thứ tự an toàn cho Phase 6

1. Chuẩn bị sao lưu riêng dữ liệu gốc, checkpoint, biểu đồ và minh chứng. Bảo vệ riêng SQLite thật và khóa truy cập. Không đưa chúng vào Git hay đính kèm trong báo cáo.
2. Kiểm chứng khả năng phục hồi từng nhóm bằng hash và một lượt thử offline có cảnh báo, một lượt tuổi mâu thuẫn, một lượt nhận định nhiều nhóm và một lượt tải lại.
3. Giữ lại sai lệch lịch sử có ID. Rà lại 65 trường hợp Catalogue, ưu tiên nhập nhằng cổ/cơ, cùng các ca Legacy có tuổi trước khi sửa kỳ vọng. Rà soát độc lập chất lượng tiếng Việt và các mẫu provider chưa đạt.
4. Chỉ quyết định dọn từng tài sản sau khi có bằng chứng phục hồi và thẩm quyền cụ thể. Phase này không thực hiện dọn dẹp.
