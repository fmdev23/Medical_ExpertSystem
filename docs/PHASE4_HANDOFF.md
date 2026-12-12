# Bàn giao Phase 4

Workspace gốc `D:\NCTU\AI\medical_expert_system`. Mốc tham chiếu người dùng cung cấp là `bb314fc8`. Bằng chứng mới đặt trong `artifacts/phase4/`.

## Baseline và sửa lỗi

`baseline-api/` có phép chạy trước thay đổi và `integrity.json` giữ bảy checksum dữ liệu và checkpoint. Tái hiện split rỗng từng trả 0/0 và mã 0. Sửa evaluator báo lỗi cấu hình mã 2. Đã đổi bước export mới trong `run_ddx()` để khóa nhãn và margin trên validation trong phạm vi ba nhãn của web. Kết quả test giữ vai trò đánh giá.

## Thực nghiệm và quyết định

Hoàn tất pilot 303 ca, phép đo chính 2.248 ca DDXPlus, kiểm soát ID/nhóm/vector và báo cáo cohort chung 318 ca. `release/selection.json` ghi lựa chọn trước khi mở tập kiểm tra. Logistic Regression thắng xếp hạng dữ kiện thưa, nhưng hiệu chỉnh đồng thuận trên validation không tìm được nhãn đạt mức hỗ trợ và độ đúng đã định. Giữ checkpoint NB. Thử cách hỏi theo hoàn tất quy tắc trên 2.122 ca, ghi nhận lợi ích và số câu hỏi tăng, giữ chiến lược hiện hành trong runtime. Pipeline đối chiếu 64 ca nguồn ở `pipeline.json`.

## Nghiệm thu

164 unit/API đạt. Chrome hồi quy 269/269, Follow-up 33/33, hai cấu hình Flask thật mỗi cấu hình 27/27. Đã đối chiếu SQLite độc lập và 66 phiên sau restart. Bảy hash nguồn/checkpoint khớp sau cùng. Các kết quả, giới hạn, lệnh tái lập và danh sách thay đổi nằm trong [báo cáo Phase 4](PHASE4_IMPLEMENTATION_REPORT.md) và [biên bản đối chiếu](../artifacts/phase4/verification.json).
