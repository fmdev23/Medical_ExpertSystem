# Phase 5.3.6 · Kiểm tra hội thoại và tính nhất quán dữ kiện

**Kết luận đề xuất – Nghiệm thu có điều kiện.** Điểm cấu trúc gốc còn sai lệch, đặc biệt ở phiên S536-27. Kết quả trên ca tổng hợp không chứng minh an toàn hay hiệu quả lâm sàng.

## Mốc tiếp quản và quy trình

Workspace `D:\NCTU\AI\medical_expert_system`, nhánh `main`, HEAD `a23cdbb585a9f0c4b1f4d73072a12b239d8100d9`. Trạng thái làm việc lúc bắt đầu Phase được ghi ở baseline. Khi tiếp tục đã có sửa đổi ở runner và dữ liệu cục bộ. Không tạo nhánh, huấn luyện, đổi checkpoint, thay khóa, commit hoặc push.

Thư mục bằng chứng dưới đây tương đối với `artifacts/phase5_3_6/a23cdbb/`. Đây là thư mục local bị Git bỏ qua.

- `baseline/audit.json` kiểm kê mã và tài liệu. `baseline/preservation.json` và `preservation.json` lưu SHA-256 trước và sau của 21 tài sản. DDXPlus có hash `325d6c144f92c565768afecc48f2a911d343c76b02c7209001bb036c4093310c`. Không nhầm 21 tệp với 21 tổ hợp huấn luyện hay 21 lượt thử ngữ nghĩa.
- `baseline/` là kết quả trước sửa. `chrome/before/` có ảnh và transcript gốc. `regression/`, `release/`, `verified/`, `acceptance/` và `rc/` là các vòng kiểm tra. Một lần kiểm tra khóa NLP dừng vì mã đang sửa khác hash. Đã khóa lại ứng viên riêng và chạy lại, giữ nguyên dữ liệu kiểm định.
- `candidate/freeze.json` định danh bản chốt bằng hash mã, workflow và fixture trước khi mở tập cuối. `candidate/` chứa kết quả nghiệm thu. `candidate/history/runs.json` lưu từng lệnh, tham số, thời gian và exit code. `candidate/history-ui/runs.json` lưu các lệnh Chrome lịch sử.
- `sessions.csv`, `turns.csv`, `issues.json` là bảng tra phiên, lượt và sai lệch. `final/` lưu so sánh ID và kết quả tổng hợp. `provider/` tách Groq thô, replay và UI. `performance/` lưu số đo. Không đưa tệp bí mật hay phiên thật vào tài liệu.

## Dòng dữ kiện và phạm vi sửa

1. `app.py` tiếp nhận lượt và trạng thái SQLite. `nlp_text.py` giữ vị trí gốc. `nlp.py` tách người kể, câu thực, phạm vi khẳng định và thời điểm. `conversation.understand_turn` áp dụng ngữ cảnh của câu hỏi và tách trả lời ngắn khỏi đề cập chủ đề.
2. `intent_router.py` và `turn_semantics.py` phân biệt yêu cầu, lời kể và cảm xúc. Safety cục bộ có quyền ưu tiên trước gọi ngoài. `semantic_reconciliation.py` chỉ nhận đề xuất có căn cứ, lưu lại bằng chứng quá khứ, không nâng thành triệu chứng hiện tại.
3. `conversation.merge_facts` cập nhật theo mã. `chatbot.update_profile` xử lý tuổi và thời điểm. `symptom_slots.py` lưu nguồn. Ngưỡng tuổi và cảnh báo vẫn nằm trong backend. Chỉ đánh giá trong phạm vi tri thức được phép. Không thêm bệnh hay dùng điểm ML làm xác suất.
4. `app.py` chọn hành động, quản lý câu hỏi, tổng hợp câu trả lời cùng `chatbot.py` và `response_plan.py`. `storage.py` ghi phiên. `static/app.js` nhận SSE hoặc JSON và dựng giao diện. Kiểm tra lại qua API, DOM, ảnh và SQLite. Máy local báo `DIAGNOSIS_MODEL=auto` với trạng thái `research_only`. Không suy ra mọi lượt đều chạy dự đoán.
5. `templates/index.html` khai báo favicon rỗng để Chrome không tự yêu cầu tài nguyên 404. Không đổi bố cục.

## Thay đổi đã kiểm chứng

- Tuổi. Trước đây câu bác bỏ hoặc mâu thuẫn có thể giữ tuổi người lớn. Đối chiếu mệnh đề cùng chủ thể và khoảng qua ngưỡng, không lấy tuổi bị bác bỏ. Tách tuổi chưa chắc với từ chối. Không suy ra tuổi của người thân.
- Trí nhớ. “Không nhớ từ hồi nào” nói về khởi phát. “Không nhớ có … không” nói về sự hiện diện. Một dấu hiệu có thể hỏi lại đúng đích. Nhiều dấu hiệu chưa rõ cần nêu rõ dấu hiệu, không dùng một câu “Có” cho cả nhóm.
- Câu hỏi. Khi đang xác minh một fact chưa rõ, đổi chủ đề làm tạm dừng. Quay lại chỉ kích hoạt câu hỏi cũ. Câu trả lời thực mới có metadata xác nhận. Thu hẹp quy tắc sau khi kiểm thử phát hiện hồi quy với câu hỏi thường về sốt.
- Thời gian. Hai cụm cùng mệnh đề chỉ nhận mốc riêng khi đủ bằng chứng. `trend_time` tách mốc đỡ hoặc nặng hơn. Đổi chiều diễn tiến không mang theo mốc cũ. Không biến mốc quá khứ đơn thuần thành hiện tại.
- Giấc ngủ. Tách nguyên nhân liên quan người thân, lưu khó ngủ trước đó và kết thúc khi người dùng nói rõ đã ngủ ngon lại. Đồng bộ bằng chứng và ảnh hưởng sinh hoạt. Không dùng “trằn trọc” trong lời tâm sự làm bằng chứng duy nhất để chuyển luồng.
- Hiểu câu hỏi đánh giá, yêu cầu giải thích, tóm tắt không có từ “triệu chứng”, lời kể số viên chưa biết thuốc và mệt cả thể chất lẫn tinh thần. Cho phép kéo dài có giới hạn nguyên âm cuối ở một số cụm nhiều từ có trong từ điển. Giữ nguyên vị trí bằng chứng và kiểm tra đối chứng “Bạn ơiii”.
- Không thay đổi `safety.py`, quy tắc đánh giá bệnh, dữ liệu nguồn hoặc provider. Các thay đổi ở tầng hiểu lời kể có thể tác động gián tiếp đến Safety nên chấm riêng ca cảnh báo.

## Tệp kiểm thử và tài liệu

Ngoài các tệp runtime đã nêu, đã sửa `tests/evaluate_continuity.py` để gắn phép chấm và đo từng bước, `scripts/check_phase5_3_chrome.mjs` để ghi DOM, loading và thời gian, `.github/workflows/yai-offline-tests.yml` để lỗi pipeline truyền đúng và kiểm tra ID Catalogue. Thêm `tests/evaluate_stress.py`, `tests/test_stress.py`, `tests/fixtures/phase_5_3_6/` và bốn tài liệu tại đây.

Xem [số liệu và lệnh chạy](02_KET_QUA_KIEM_THU_VA_LOI.md), [đánh giá hội thoại](03_DANH_GIA_CHAT_LUONG_HOI_THOAI.md) và [danh mục bảo vệ](04_KE_HOACH_PHASE_6.md).
