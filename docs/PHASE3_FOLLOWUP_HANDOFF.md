# Bàn giao Y-AI Phase 3 Follow-up

## Tiếp quản

Workspace dự án là `D:\NCTU\AI\medical_expert_system`. Chỉ thao tác trên file cục bộ. Bằng chứng của đợt này đặt trong `artifacts/phase3-followup/`.

Baseline tại `149ac4c`; đã đọc báo cáo Phase 3, schema, dữ liệu và luồng Flask, router, NLP, Safety, SQLite, browser và CI. Kết quả trước sửa lưu trong `artifacts/phase3-followup/before/`, gồm `api/runs.json` và `phase3-old.json`.

## Xác minh trạng thái

`before/pending.json` tái hiện “Có” sau khi phủ định khó nuốt hoặc kể đã hết vẫn bị gắn vào câu hỏi cũ về đầy bụng. Việc chấm bất kỳ lý do tạm dừng nào ngoài danh sách cố định làm mất chặn câu đáp ngắn. Câu thời gian và tiến triển còn có đường cập nhật riêng, lọt qua cổng này ngay cả sau khi hỏi kiến thức.

`before/swallowing-safety.json` tái hiện dấu hiệu hiện tại bị bỏ qua khi người dùng kể thêm tiền sử khó nuốt trong cùng lượt. Parser từng lấy mention cuối, dù đó là tiền sử. Lời kể về việc đã nuốt lại được được thử làm đối chứng.

Chrome chạy lại mã `149ac4c` trong hai phiên, sáu lượt, tại `before/chrome-149ac4c/`. Bản sửa phân biệt câu hỏi đang tạm dừng và câu mới được phát, đối chiếu chủ đề khi người dùng quay lại, và ẩn nút trả lời nhanh cho câu hỏi tạm dừng. API và `/api/case` xuất cùng `dialogue` để đối chiếu với SQLite.

## Evaluator và dữ liệu

`data/phase3_benchmark_lock.json` chốt SHA-256 riêng cho toàn bộ văn bản chuẩn hóa và holdout gốc. Tập gốc giữ nguyên. Evaluator kiểm hành động thực thi, thay đổi facts, pending, chủ thể, cờ Safety và persistence. `--criteria legacy` dùng tiêu chí cũ trên cùng dữ liệu. Test đối chứng chủ động chèn sai action, pending, chủ thể, fact và Safety vào các quan sát đã có để kiểm tra bộ chấm.

Đã khóa tập phát triển 33 lượt trong `data/phase3_followup_turns.jsonl`, gồm một phiên 19 lượt. `final/data-audit.json` ghi các trùng lặp phát hiện được và kiểm bảy hash nguồn/checkpoint. `dev-life-2` và `val-accent-1` trùng sau khi bỏ dấu, nên điểm validation chỉ được dùng cho hồi quy. Hai tập vẫn ở `needs_second_review`.

## Kiểm thử trình duyệt

`final/chrome-disabled/` và `final/chrome-auto/` có 33/33 lượt trên Google Chrome chế độ hiển thị, dùng `python app.py` và SQLite riêng. Chế độ `auto` quan sát được `ddxplus / bernoulli_nb` đối chiếu với luật trên lượt người lớn. Lần chạy hồi quy đầu tại `final/browser-regression/` tìm bốn phản hồi Phase 2.1.2 mất tham chiếu diễn tiến. Đã thêm điều kiện riêng để người dùng có thể chủ động kể diễn tiến của một triệu chứng tự thân rõ ràng mà vẫn giữ câu hỏi chuyên môn cũ ở trạng thái tạm dừng. Kết quả lần đầu được giữ để đối chiếu với lần kiểm sau sửa.

Kiểm tra hồ sơ SQLite đời trước còn phát hiện `/api/case` thiếu trạng thái tạm dừng khi chưa có metadata mới. Đã bổ sung cách đọc tương thích, kiểm tra không tự bật lại câu hỏi cùng chủ đề chưa rõ và thêm test dùng SQLite riêng. Lượt kiểm thử này không cần chỉnh hoặc di chuyển database người dùng.

Hồi quy Phase 1 và Phase 2.1.1 Development đã kiểm tra lại phạm vi áp dụng mốc thời gian sau một lượt xã giao, chia sẻ cảm xúc hoặc hỏi ngoài lề. Câu đáp thời gian rõ vẫn điền đúng câu hỏi khởi phát nếu chỉ có một triệu chứng gần đây và ngữ cảnh phù hợp. Ca còn mơ hồ hoặc nhiều lượt chuyển chủ đề cần xác nhận trước. Hai bản kiểm tra riêng đạt 96/96 và 15/15 tại `final/phase1-typed-onset.json` và `final/211-typed-onset.json`.

Tìm thêm trường hợp fallback làm câu “Có” gắn vào câu hỏi cũ, và trường hợp câu hỏi “Nuốt được?” được nhận nhầm thành lời xác nhận. Bản sửa mới nhất phân biệt lời kể tiền sử ngắn có chủ thể tự thân rõ với lượt chưa hiểu để giữ hồi quy “Hôm qua cũng bị” → “Nay hết rồi” của NLP v3. Bằng chứng nghiệm thu tổng hợp nằm ở `docs/PHASE3_FOLLOWUP_ACCEPTANCE_REPORT.md`.

## Trạng thái cuối

**ACCEPTED cục bộ.** Kết quả cuối gồm unit/API 160/160, Phase 3 gốc 39/39, Follow-up 33/33 và 269/269 lượt Chrome hồi quy. Hai chế độ Flask trên Chrome cùng đạt 33/33. SQLite khôi phục 73 phiên, gồm phép thử trả lời ngắn sau khởi động lại lúc pending đang tạm dừng. Bốn phiên Chrome bổ sung đạt 11/11 lượt. Các thư mục nghiệm thu là `final/api-release/`, `final/browser-release/`, `final/chrome-release-disabled/`, `final/chrome-release-auto/` và `final/chrome-edges/`. [Bằng chứng tổng](../artifacts/phase3-followup/final/verification.json)

HEAD xác nhận tại `149ac4c60e8caf46438984db31036aaef7ed7092`, nhánh `main`, index trống. Việc cần tiếp theo là đánh giá nhãn bởi người thứ hai và chuẩn bị holdout độc lập trước khi công bố kết luận về khả năng tổng quát hóa. [Báo cáo nghiệm thu](PHASE3_FOLLOWUP_ACCEPTANCE_REPORT.md)
