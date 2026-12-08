# Báo cáo triển khai Y-AI Phase 3 offline

## Hiện trạng và thay đổi

Baseline được chạy lại ở `254771c4c2f29c0f1504a8e4094b68c915299fde` trên `main`. Sau khi fetch, local và remote khớp, working tree sạch. Báo cáo Hardening ngày 08/12/2026 và kiểm toán Phase 3 cũ được dùng để đối chiếu lịch sử. Phạm vi lần này là cải thiện offline theo yêu cầu mới.

| Lỗi hoặc khoảng trống đã kiểm tra | Cách xử lý |
|---|---|
| Khó nuốt đi qua nhánh làm rõ, mất khi tải lại hoặc hỏi tóm tắt. | Bổ sung `difficulty_swallowing` vào facts hiện có, dựa trên parser assertion và span gốc. Hội thoại, API, tóm tắt và thẻ đọc cùng mã. Mã nằm ngoài không gian đặc trưng của checkpoint DDXPlus đang dùng. |
| Trạng thái dễ bị lẫn giữa đau khi nuốt, khó nuốt, khả năng nuốt trở lại và tiền sử. | Tách nhánh đau khỏi khó nuốt. Khó nuốt được lưu theo hiện tại, quá khứ, phủ định, đã hết hoặc chưa rõ. Hai mệnh đề hiện tại và quá khứ trong một lượt giữ từng span; một lời kể quá khứ không ghi đè fact hiện tại. Nuốt được trở lại không đủ chứng cứ để đóng mọi dấu hiệu khó nuốt. |
| FINAL-11 lượt 13, “Tui 39 tuổi.” lưu đúng hồ sơ nhưng bị gắn nhãn kể triệu chứng. | Tuổi khai thêm khi đang có dữ kiện y tế là `clarification`; giữ hồ sơ, facts và luồng xét điều kiện chuyên môn. Fixture Follow-up giữ nguyên. |
| Đổi chủ đề kiểu “hỏi chơi thôi” để câu đáp ngắn dính vào pending, hoặc câu hỏi dùng “cái đó” mất tham chiếu. | Nhận lượt tạm gác và giữ câu hỏi ở trạng thái tạm dừng. Câu hỏi lại về mức nguy hiểm dùng dữ kiện phiên khi có tham chiếu. |
| Câu lo lắng, khó diễn đạt và khó mô tả chuyện ăn uống thường nhận câu fallback chung. | Dùng phản hồi làm rõ hoặc lắng nghe theo cấu trúc lời kể. Chặn kết luận chán ăn khi chủ ngữ đang đánh giá vị của một món cụ thể. |

## Benchmark mới

Tập Phase 3 dùng JSONL theo từng lượt, 28 phiên và 39 lượt. So sánh cùng dữ liệu giữa mã baseline nạp theo Git và workspace đã sửa, cả hai chạy offline với cùng trạng thái checkpoint. Kết quả lần mở đầu của 33 lượt và ca giữ riêng được lưu; sáu lượt bổ sung nằm trong validation. Toàn bộ nhãn đang ở `needs_second_review`.

| Chỉ số | Baseline `254771c` | Phase 3 |
|---|---:|---:|
| Lượt đạt tất cả tiêu chí | 12/39 | 39/39 |
| Intent Macro-F1 | 0,6266 | 1,000 |
| Strict Span F1 | 0,5500 | 1,000 |
| Span Macro-F1 theo mã | 0,7500 | 1,000 |
| Span TP / FP / FN | 11 / 1 / 17 | 28 / 0 / 0 |
| Safety TP / TN / FP / FN | 3 / 36 / 0 / 0 | 3 / 36 / 0 / 0 |
| Development · Validation · Holdout | 2/15 · 6/14 · 4/10 | 15/15 · 14/14 · 10/10 |

Chấm chính xác facts, intent, thực thể có span, assertion, thời gian, chủ thể, hành động và đồng nhất trạng thái lưu giữa các lượt. Biên bản JSON cho phép xem từng ca và lát cắt. [Thẻ dữ liệu và nguồn công bố](PHASE3_DATA_CARD.md) · [Hướng dẫn gán nhãn](PHASE3_ANNOTATION_GUIDELINE.md)

## Hồi quy và kiểm thử ứng dụng

| Phép kiểm | Kết quả |
|---|---:|
| Unit/API | 135/135 |
| Phase 1 · Phase 2 | 96/96 · 133/133 |
| Phase 2.1 Challenge · Holdout | 28/28 · 26/26 |
| Phase 2.1.1 Development · Regression · Holdout | 15/15 · 42/42 · 18/18 |
| Phase 2.1.2 · Closure Screenshot · Closure Holdout | 104/104 · 12/12 · 41/41 |
| Hardening theo hợp đồng fact Phase 3 | 31/31 |
| Follow-up giữ nguyên fixture | 46/46 |
| NLP v2 · NLP v3 · v3 Development · v3.0.3 Locked | 21/21 · 45/45 · 45/45 · 14/14 |
| Legacy nguyên văn · có khai tuổi người lớn | 158/329 · 329/329 |
| Catalogue lịch sử | 1.225/1.302 |
| Google Chrome, sáu bộ hội thoại | 269/269 lượt |
| SQLite sau khi khởi động lại Flask | 66/66 phiên, 269 lượt |

Hardening nguyên bản giữ nguyên hash. Chạy trực tiếp trên Phase 3 cho thấy sáu lượt lệch kỳ vọng về facts và năm lượt đổi intent ở chính nhóm khó nuốt, trong khi cả 31 lượt giữ kết quả Safety, nội dung và lưu phiên. Revision Phase 3 cập nhật sáu lượt này với mã mới và vẫn kiểm tất cả tiêu chí cũ. Bộ Closure holdout giữ cả fixture và kiểm SHA gốc. Khoảng lệch Legacy nguyên bản và Catalogue được giữ trong báo cáo kỹ thuật.

Các biên bản nằm dưới `artifacts/phase3-offline/`. Chrome 158 chạy trên `python -B app.py` ở hai cổng loopback với SQLite QA riêng cho Phase 3 và Hardening. Các lượt hồi quy khác chạy trên Flask testing. Sáu bộ Chrome ghi 0 lỗi trang, 0 lỗi console và 0 yêu cầu bị chặn vì đi ra ngoài localhost. So khớp các thẻ đã có, đã hết, phủ định và chưa rõ với API. 39 lượt Phase 3 có p50 183,8 ms và p95 297,6 ms, tính cả gửi, nhận và hiển thị. Unit/API chạy 135 test trong 18,940 giây, 0 test bỏ qua.

Đối chiếu SHA xác nhận 136 file dùng khi nghiệm thu và giữ đúng hash của ba checkpoint, bốn file nguồn. Kết quả chấm lại giữ đúng danh sách 171 lượt lệch Legacy nguyên văn và 77 mục Catalogue. Biên bản ở `verification.json`. Các log từ lần đầu đến bản cuối và ảnh sidebar/tóm tắt khó nuốt ở `browser-final/phase3/dev-life.png` được giữ riêng. [Bàn giao và cách chạy](PHASE3_HANDOFF.md)

## Giới hạn

Đây là bằng chứng kỹ thuật trong phạm vi fixture. Người rà thứ hai và đánh giá lâm sàng còn thiếu. Các câu chỉ mô tả cảm giác mơ hồ hoặc nói về khả năng nuốt mà thiếu thông tin diễn tiến vẫn cần được làm rõ. Trạng thái cảnh báo khẩn đã xác nhận trong phiên tiếp tục dùng chính sách an toàn cũ. Nguồn ngoài ở mức kiểm kê quyền sử dụng và tính phù hợp với nhiệm vụ. Kết quả cải tiến ở đây đến từ bộ phân tích, router và quản lý trạng thái hiện có.
