# Phase 5.3.4 · Điều phối hội thoại và tính liên tục của nhận định

**Trạng thái ngày 18/12/2026 — Đạt các tiêu chí kỹ thuật đã kiểm tra của Phase 5.3.4.** Có thể chuyển sang đợt rà soát và dọn cấu trúc có kiểm soát. Chưa có thẩm định lâm sàng hoặc cơ sở để vận hành tự động trên người bệnh.

Mốc đối chiếu là `a9930d9c479160859d3b1385f35ce3051cd4b103` trên `main`. Workspace ban đầu sạch. Công việc thực hiện trực tiếp ở `D:\NCTU\AI\medical_expert_system`. Không tạo nhánh, stage, commit, push hoặc chạy workflow từ xa. Số liệu và lệnh nằm trong [kết quả kiểm thử](02_KET_QUA_KIEM_THU.md). [Danh mục bảo toàn](03_DANH_MUC_FILE_VA_KE_HOACH_CLEANUP.md) giải thích các quyết định di chuyển và lưu trữ.

## Từ giao diện đến kết quả

1. `static/app.js` gửi lượt theo tab đến `/api/chat`. `app.py` đọc phiên, phân tách chủ thể, xử lý lời kể và câu hỏi. `conversation.understand_turn` dùng kết quả chuẩn hóa, đề cập và assertion. `nlp_text.py` giữ liên hệ với văn bản gốc.
2. Hệ thống kiểm tra nguy cơ trước khi cho phép gọi provider. Nếu được bật, đề xuất ngữ nghĩa qua `providers.py` và `semantic_cloud.py` phải qua kiểm tra của backend. `intent_router.route_turn` phối hợp dữ kiện, cảm xúc, mục đích và câu hỏi hiện hành. `turn_semantics.py` giữ ngữ cảnh cảm xúc tách biệt.
3. `chatbot.update_profile` và `conversation.merge_facts` cập nhật hồ sơ cùng tập facts. Các trạng thái hiện có, phủ định, đã hết và chưa rõ được phân biệt. Thông tin chưa hỏi không làm phát sinh phủ định. Ưu tiên Safety trước nhận định và trước các phản hồi thông thường.
4. `chatbot.contextual_assessment` xét điều kiện đối tượng và 14 quy tắc trong `knowledge_base/patient_guidance.json`. Khi có căn cứ, quy tắc xếp hạng theo ưu tiên, mức phù hợp và số bằng chứng. Hệ thống có thể giữ thêm nhóm khác có căn cứ. `next_question`, `compose_reply` và `response_plan.py` chọn câu hỏi và cách trình bày. `engine.run_inference` thuộc luồng khác với đường nhận định đang dùng trong chat.
5. `finish_processing` đồng bộ câu hỏi, `storage.py` lưu phiên SQLite. Trình duyệt nhận SSE hoặc JSON và đọc lại `/api/case`. So sánh facts, chip, câu hỏi, kết quả, hồ sơ và câu trả lời với trạng thái đã lưu. `/api/reset` chỉ tác động phiên được chọn.

## Những lỗi đã tái hiện và cách sửa

| Tình huống | Nguyên nhân và thay đổi | Bằng chứng |
|---|---|---|
| Nổi mẩn và ngứa, hỏi mình bị gì rồi trả lời tuổi | Một luật chỉ khớp một phần có thể dẫn sang hỏi hắt hơi trong lúc luật phù hợp hơn đang thiếu điều kiện tuổi. `chatbot.py` bỏ câu hỏi phụ này khi `needs_age`. Khi mới kể bệnh vẫn có thể hỏi thời điểm. | D01, D04–D06, Chrome D01 |
| Đã hỏi nhận định, sau khi trả lời lại chỉ được ghi nhận triệu chứng | Lượt mới bị xử lý như một hành động riêng. `app.py` gắn `purpose` vào `question_context` đang mở và dùng lại khi có câu trả lời phù hợp. Giữ ưu tiên cho nguy cơ, xung đột, chủ thể, bỏ qua và đổi chủ đề. | 20 phiên có kiểm tra tiếp tục, D02 và D03 gồm cả dữ kiện ngoài tuổi |
| Tuổi viết bằng chữ, nhóm tuổi, khoảng tuổi, đính chính | `conversation.py` đọc số trong ngữ cảnh tuổi, phân biệt `age`, `age_group`, `age_range` và `age_unavailable`. Khoảng nằm trọn một phía của mốc 18 chỉ cho biết nhóm. Khoảng cắt qua mốc không đủ xác nhận người lớn. `chatbot.py` loại giá trị cũ không tương thích. | F01–F15 và `BoundaryTests` |
| Kết quả người lớn vẫn còn sau khi sửa tuổi | Đường trả lời ngắn có thể giữ kết quả cũ. `app.py` yêu cầu đánh giá lại khi mất điều kiện. Thử đổi từ người lớn sang chưa đủ tuổi cho thấy kết quả cũ được rút, facts còn nguyên. | D01 lượt 4 trên Chrome và test chặn gọi mô hình |
| Tuổi ước lượng hoặc câu trả lời cụt | Giá trị chưa rõ từng làm tạm dừng nhầm câu hỏi. `intent_router.py` yêu cầu làm rõ nhóm tuổi, không coi “Dạ” là xác nhận người lớn. Khi người dùng chuyển sang nói số viên đã uống, câu hỏi tuổi tạm dừng. | F12 và F14 cùng kết thúc bằng “22” ở lần kiểm tra UI mở rộng |
| Nói mệt, khó ngủ và lo trong một câu | Nhóm từ về giấc ngủ dễ bị tuyến cảm xúc giữ lại. `intent_router.py` nhận diện lời kể về ngủ, `turn_semantics.py` nhận tín hiệu lo, `chatbot.py` nhận câu hỏi ở cuối. `nlp.py` hạn chế nhầm “mệt lòng” thành mệt thể chất. | D08, D13, F16–F22 |
| “Không nhớ bị đau đầu từ khi nào” | Phủ định trí nhớ từng lan sang triệu chứng và làm mất tuổi cùng lượt. `nlp.py` thu hẹp phạm vi trên văn bản có ánh xạ vị trí. Giữ triệu chứng, để trống khởi phát. | Đối chứng ho, đau đầu và chưa biết có sốt trong test bổ sung |
| “Lúc có lúc không”, “tuần trước”, “cỡ ba bữa rồi” | Tách tần suất khỏi thời lượng. Gắn thuộc tính vào triệu chứng có tham chiếu, giữ câu hỏi khởi phát nếu còn phù hợp. | `final.json`, tiêu chí `frequency` và `time` |
| Hai phiên Chrome có cùng số lượt, cùng câu cuối | Trình đối chiếu SQLite tìm theo số lượt và một tin nhắn, nên nhận hai bản ghi. `scripts/check_phase5_3_1_live.py` đối chiếu chuỗi tin người dùng theo thứ tự còn lưu và kiểm hồ sơ sau khi chọn phiên. Nếu vẫn trùng, báo lỗi. | `age-interruption/verified.json`, `chrome-context/result.json` |

Ví dụ D08, người dùng nói “Em mệt dữ lắm, mấy bữa nay ngủ không được, em lo không biết mình bị gì nữa.” Y-AI ghi nhận mệt và khó ngủ, phản hồi sự lo lắng rồi hỏi điều kiện tuổi. Sau “Em hai mươi hai tuổi”, hệ thống tiếp tục với hai triệu chứng và giải thích chưa đủ căn cứ. Câu trả lời không tự gán nguyên nhân tâm lý. Trong L4, trình duyệt hiển thị đồng thời hai khả năng có căn cứ từ hai nhóm dấu hiệu.

## Ranh giới suy luận và Safety

- Khi câu hỏi được thay hoặc đóng, mục đích đi theo câu hỏi hiện tại. Từ chối, không nhớ và chưa có số đo được phản hồi theo ngữ cảnh. Trong quá trình sửa có hai hồi quy nội dung về việc bỏ qua tuổi và chưa có số đo. Đã khôi phục lời xác nhận trước khi tiếp tục, kiểm tra lại `R211-10` và `C212-H2` bằng tiêu chí cũ.
- Đề xuất cloud được đối chiếu với nguồn lời kể. Không có cuộc gọi bắt buộc lần hai để viết lại câu. Trong 6 lượt Chrome với Groq, hai câu trả lời tuổi do bộ xử lý cục bộ xác định, một lượt nguy cơ bỏ qua cloud. Không có bằng chứng Groq thêm một triệu chứng mới hợp lệ trong mẫu nhỏ này.
- Không suy ra tuổi, độc tính hay liều an toàn từ số viên. Khi người dùng chỉ nêu số viên, phản hồi hỏi thêm loại, hàm lượng và thời điểm, kèm lưu ý có điều kiện khi nghi quá liều theo [NHS về ngộ độc](https://www.nhs.uk/conditions/poisoning/). Không thêm ngưỡng phân loại, phác đồ hoặc số điện thoại. Chưa có bộ đánh giá độc chất học. Phạm vi xử lý là lời kể ngắn, rõ chủ thể.
- Cấu hình `DIAGNOSIS_MODEL=auto` nhận diện DDXPlus BernoulliNB với trạng thái `research_only`. `diagnosis.assess_with_model` chỉ có thể tham gia đối chiếu với ứng viên tri thức thuộc phạm vi cho phép khi đủ tuổi và không có ưu tiên khác. Muốn bổ sung nguồn ML còn cần chính sách cho phép và sự đồng thuận cùng nhãn. Giữ nguyên trạng thái nghiên cứu. ExtraTrees của Early Diabetes và Logistic Regression của Acute Inflammations phục vụ nghiên cứu riêng. Không bật thêm mô hình, không đổi checkpoint, không diễn giải điểm xếp hạng thành xác suất mắc bệnh.

## Cấu trúc và giới hạn

Đã chuyển 16 module `test_phase*.py` vào `tests/`, sửa đường dẫn dữ liệu ở test Closure. Thêm `tests/__init__.py`, `tests/test_orchestration.py`, `tests/check_orchestration.py` và `tests/fixtures/orchestration.jsonl`. Runner `scripts/check_phase5_3_chrome.mjs` kiểm tra thêm hồ sơ, hành động, số kết quả và khôi phục. `README.md` cập nhật lệnh và liên kết, `.gitignore` thêm riêng `.codex/work/`. [Hướng dẫn cấu trúc](../../architecture/PROJECT_STRUCTURE.md) ghi điểm vào, nơi lưu bằng chứng và đường dẫn hoãn chuyển.

Qua cùng tiêu chí, toàn phiên đạt từ 18/46 lên 46/46, toàn lượt từ 123/160 lên 160/160. Kết quả chịu ảnh hưởng của tiêu chí hành động có cấu trúc. Tập do Codex soạn, nhiều ca dùng chung lời mở đầu. Chưa kiểm định độc lập. Các sai lệch Legacy, Catalogue, Hardening gốc và ba lượt offline 5.3.3 vẫn cần theo dõi. Cloud thô chỉ đạt đủ tiêu chí ở 7/21 lần gọi. Không dùng cloud làm nguồn quyết định y khoa.

Ưu tiên tiếp theo là rà nhãn bằng người thứ hai, bổ sung hội thoại chưa dùng khi phát triển, kiểm tra thêm trường hợp tuổi/đơn vị mơ hồ và phân loại các ca cũ trước khi đổi tiêu chí. Chỉ dọn tệp sau khi xác minh có thể khôi phục tài sản học thuật và chạy lại các lệnh từ môi trường sạch.
