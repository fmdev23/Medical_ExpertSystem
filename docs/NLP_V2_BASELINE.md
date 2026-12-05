# Baseline NLP v2

Workspace Windows của dự án bắt đầu trên `main` ở `068f9de` (`upgrade-all`). Git không ghi nhận thay đổi theo dõi hoặc chưa theo dõi. Dữ liệu thô, artifacts, môi trường và phiên thử có các thư mục bị ignore. Manifest, ba checkpoint bệnh, mô hình trạng thái, CSV/JSON kết quả và cấu hình được ghi hash trước khi chỉnh sửa. [Trạng thái Git](../artifacts/nlp_v2/baseline/git-status.txt) · [SHA-256](../artifacts/nlp_v2/baseline/integrity.txt)

Baseline trực tiếp đạt 41/41 unittest và 329/329 lượt ở 138 kịch bản Flask test client. Cổng đối chiếu bệnh dùng BernoulliNB của DDXPlus, hai UCI đánh giá riêng. Đường chuẩn nhận `POST /api/chat` JSON có `message`, trả JSON hoặc SSE. `GET /api/case` phục hồi hồ sơ SQLite. [Kiểm thử](../artifacts/nlp_v2/baseline/unittest.log) · [Mã ứng dụng](../app.py)

Khảo sát ban đầu tái hiện việc mất mã `flank_pain` trong “đau hông lưng”, câu phủ định đau chung bị gán thành đau cổ, câu hết ho ở vế sau không cập nhật, và ví dụ đau ngực/khó thở bị ghi thành triệu chứng thật. Các điểm này được dùng thiết kế kiểm tra kỹ thuật.

Chrome cài trên máy chạy 138 kịch bản và 329 lượt ở baseline. Bộ challenge thống nhất trước và sau cho thấy baseline khớp 15/20 câu. Sau phát triển, xác minh lại SHA-256 của cả 10 file baseline đã ghi nhận. [Chrome baseline](../artifacts/nlp_v2/baseline/dialogue-browser.json) · [Đo thành phần baseline](../artifacts/nlp_v2/baseline/components.json) · [Kiểm tra hash cuối](../artifacts/nlp_v2/benchmarks/release-20261205/integrity-verified.txt)
