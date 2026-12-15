# Báo cáo triển khai Y-AI Phase 5.3.3

## Hợp nhất bằng chứng của từng triệu chứng

`semantic_reconciliation.py` xử lý từng mục trong `facts` trước khi chọn tuyến hội thoại. Đề xuất phải có mã trong ontology, trích đoạn chỉ xuất hiện một lần ở lời kể của chính người dùng và có phạm vi trần thuật phù hợp. Đề xuất trùng mã có literal và trạng thái khớp được ghi là đồng thuận. Đề xuất mâu thuẫn dùng trạng thái do trình phân tích cục bộ xác định. Một đề xuất được bổ sung vào hồ sơ khi cấu trúc ngôn ngữ có dạng kiểm chứng được và chủ thể, assertion, thời điểm đều khớp. Bộ kiểm định này tái sử dụng các nhánh phủ định, tiền sử và đã hết trong `nlp.py`.

Gợi ý yếu như cảm giác ở yết hầu có thể được giữ để hỏi xác nhận. Mỗi mục giữ mã, bằng chứng và trạng thái kiểm định. Đo mốc thời gian hoặc tần suất theo mệnh đề của dấu hiệu tương ứng. Khi câu đáp có cả thông tin mới, ID câu hỏi và kiểu dữ liệu vẫn quyết định nơi ghi. Trường khởi phát cũ giữ giá trị điểm bắt đầu. Toàn bộ cụm như “Từ hôm qua tới giờ” được lưu cùng bằng chứng.

## Cảm xúc, chủ thể và lưu trữ

`turn_semantics.py` hợp nhất `affect` khi trích đoạn tương ứng với lời kể của người dùng. Quan sát giữ loại cảm xúc, chứng cứ, thời điểm, mức độ nếu có và nguồn `local`, `local+groq` hoặc `groq`. Những cách diễn đạt kiểu “trong lòng chẳng yên” có thể bổ sung cảm xúc sau đối chiếu. Trường `verified_cloud_intents` chỉ ghi các nhãn được xác nhận bởi dữ kiện, câu hỏi hoặc quan sát thực sự của lượt.

Cảm xúc được lưu trong `affect_context` và biến đổi trong `affect_events`. Câu kể lại cùng cảm xúc giữ mạch đã có. Xác nhận đã hết loại mục đó khỏi ngữ cảnh. Sau bốn lượt không có chứng cứ mới, mục được ghi hết hiệu lực khi xử lý lượt kế tiếp. Nhật ký `historical_mentions` lưu bằng chứng tiền sử kể cả khi mã đó đang có trong hồ sơ hiện tại. Các trường bổ sung nằm trong JSON của phiên SQLite. Phiên cũ được đọc với giá trị mặc định của trường vắng mặt.

Safety đánh giá lời kể trước khi gọi cloud và đánh giá lại trước khi hiển thị nhận định. Với một dấu hiệu hiện tại người dùng còn nghi ngờ, `safety_case` tạo bản dữ kiện tạm từ bằng chứng cục bộ cho quyết định phòng ngừa. Hồ sơ và vector suy luận vẫn nhận trạng thái theo câu người dùng nói. Câu kể về một khả năng tương lai hoặc người khác được kiểm tra theo phạm vi riêng. [Đối chứng Safety và phạm vi nguồn](PHASE_5_3_3_KIEM_TOAN_KIEN_TRUC.md)

## Kế hoạch phản hồi và tích hợp

`response_plan.py` giữ phần nội dung chuyên môn và câu hỏi đã chốt. Lời dẫn được ghép từ cảm xúc kiểm chứng và dấu hiệu đang có. Bộ dựng lời đáp chỉ chấp nhận lời dẫn nằm trong tập kết xuất hợp lệ của kế hoạch. Kết quả thử sinh thêm một lượt Groq được giữ ở công cụ đo. Luồng ứng dụng dùng một lần gọi ngữ nghĩa, với ngân sách đầu ra 512 token cho lượt ngắn và 768 cho lượt từ 65 ký tự. Cấu hình timeout và đường xử lý cục bộ tiếp tục áp dụng. [Đo câu dẫn](../artifacts/phase5_3_3/wording.json)

| Nhóm | Tệp và trách nhiệm |
|---|---|
| Điều phối và hiểu lời kể | `app.py`, `intent_router.py`, `nlp.py`, `semantic_cloud.py`, `semantic_reconciliation.py` |
| Hồ sơ và trả lời | `turn_semantics.py`, `symptom_slots.py`, `chatbot.py`, `safety.py`, `response_plan.py` |
| Hồi quy tự động | `test_phase5_3_3.py`, `data/phase5_3_3_dialogues.jsonl`, `scripts/evaluate_phase5_3_3.py`, `.github/workflows/yai-offline-tests.yml` |
| Kiểm thử ứng dụng | `scripts/check_phase5_3_3_live.py`, `scripts/check_phase5_3_chrome.mjs`, `scripts/compare_phase5_3_3_response.py` |

Giữ hợp đồng provider `intents`, `affect`, `facts`, `slots`, `style`, `answer`, kể cả envelope cũ. Sidebar và giao diện tải tóm tắt dùng cùng API hiện hữu. Tests kiểm DOM, SSE/JSON, thao tác tải tóm tắt và SQLite. Tập và checkpoint của các phép đo cũ được kiểm minh bạch theo checksum. [Kiểm thử hội thoại](PHASE_5_3_3_KIEM_THU_HOI_THOAI.md)
