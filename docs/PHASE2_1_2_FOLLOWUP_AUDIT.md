# Kiểm toán Y-AI Phase 2.1.2 Follow-up

Kiểm toán ngày 08/12/2026 trên workspace gốc. Local và remote cùng ở `0b605861cd07230ff4fb045bf8158626024c172d` trên `main`. Working tree sạch trước khi bắt đầu.

Luồng kiểm tra đi từ `static/app.js` qua `app.chat`, `nlp`, `intent_router`, `conversation`, `safety`, `chatbot.assess_case`, Knowledge Base và checkpoint DDXPlus, rồi đối chiếu với SSE/JSON, sidebar và SQLite qua `storage.Store`. Dữ liệu nguồn và checkpoint hiện có thuộc các đợt thực nghiệm được ghi trong báo cáo Phase 2.1.2.

Baseline local chạy 99 unit/API đạt, 0 fail và 0 skip. `test_trained_diagnosis_updates_after_symptom_correction` đạt với checkpoint local hiện có. Trên bản checkout thiếu checkpoint, điều kiện `ARTIFACT.is_file()` mới dẫn đến skip.

Chạy lại Chrome 158 có cửa sổ trên baseline, bộ Phase 2.1.2 đạt **104/104**, Phase 2.1.1 đạt **42/42** và SQLite khôi phục **16/16 phiên** sau restart. Đối chiếu tính toàn vẹn khớp 5/5 hash nguồn trong hiện vật Chrome cũ. Mốc 4.832/4.832 là kết quả chiếu dữ kiện ở lần trước, gồm 4.192 DDXPlus, 520 Early Diabetes và 120 Acute Inflammations. Không chạy lại xử lý hay huấn luyện dataset. Chi tiết nằm trong `artifacts/phase2.1.2-followup/acceptance/source-integrity.json`.

Bộ cũ nguyên văn đạt 158/329 và phép đối chứng có người trưởng thành khai tuổi trước đạt 329/329. Truy vết cả 171 lượt lệch cho thấy tất cả có tuổi chưa biết ở luồng gốc và tuổi 30 trong luồng đối chứng. Số assertion không đạt có thể chồng nhau trên cùng lượt, gồm 167 kết quả, 103 nguồn, 38 câu hỏi, 4 cụm nội dung và 2 hành động. Ví dụ `e08:1` kỳ vọng kết quả GERD sau khi kể chua miệng và ho. Luồng gốc vẫn giữ facts và thiếu điều kiện tuổi để đối chiếu. `s02:3` còn bị lệch câu hỏi và cụm nội dung vì pending chuyển sang hỏi tuổi. Dữ kiện, tuổi, pending, kết quả, kỳ vọng và các lỗi theo từng lượt được lưu trong `acceptance/legacy-paired-trace.json`.

Bộ 104 lượt phát triển đạt 104/104 từng nhóm của evaluator. Số 75/104 thuộc lần đo baseline trước Phase 2.1.2 trên cùng bộ phát triển. Completeness áp dụng ở ba lượt có nhãn riêng, với kết quả cũ 0/3 → 3/3. Evaluator so facts chính xác và so các cụm ý theo ranh giới từ. Tiêu chí từ khóa có thể bỏ lọt một câu tự mâu thuẫn hoặc đánh trượt một cách diễn đạt đúng nghĩa. Output thực tế, kỳ vọng và verdict có trong JSON của từng lần chạy.

| Mức | Hiện tượng tái hiện | Vị trí cần xử lý |
| --- | --- | --- |
| P0 | “Nếu tui chỉ ho thì sao, nhưng giờ tui không thở nổi” mất mệnh đề hiện tại và không lên cờ | `nlp._factual_views` thiếu mốc “giờ” khi nối từ giả định sang báo cáo thực |
| P0 | “Lưỡi tui đột ngột sưng” không khớp dấu hiệu đường thở | Biểu thức Safety thiếu từ chỉ khởi phát giữa chủ thể và động từ |
| P0 | “Tui vừa uống nhầm thuốc trừ sâu” rơi vào fallback | Phạm vi Safety hiện có thiếu phơi nhiễm độc chất được mô tả rõ |
| P1 | “Mới nãy, đang xếp đồ thì thấy vậy” giữ nguyên pending và thiếu mốc thời gian | `duration_answer` chỉ nhận hậu tố hoàn cảnh dạng “lúc/khi” |
| P1 | Sau khi quay lại chủ đề, “Giờ đỡ hơn chút rồi” không cập nhật dấu hiệu duy nhất | `record_progress` tính tuổi của tham chiếu từ lượt trích xuất fact, bỏ qua thao tác quay lại có chủ đích |
| P1 | Ho, sau đó thêm sốt, rồi “Giờ hết rồi” tự suy diễn hết sốt | `understand_turn` tìm dấu hiệu ở lượt mới nhất và bỏ qua các dấu hiệu khác đang hoạt động |

Bằng chứng tái hiện gồm input, response API, facts, pending, cờ và trạng thái phiên trong `artifacts/phase2.1.2-followup/baseline/probes.json`. Ưu tiên xử lý phạm vi Safety trước, sau đó làm rõ tham chiếu, tiếp nhận thông tin thời gian và chạy lại bộ cũ cùng tập holdout. Chất lượng lâm sàng và biến thể phơi nhiễm ngoài mẫu cần đánh giá chuyên môn.

Lần mở holdout đầu phát hiện thêm việc báo nhận mốc ở hồ sơ chung trong khi fact riêng vẫn giữ mốc cũ, cùng các tuyến yếu về lời cảm ơn, giả định có lời dẫn, câu hỏi nguyên nhân, nhắc điều kiện tuổi và thông báo mới phủ định. Lần mở tiếp theo phát hiện trạng thái hiển thị khác sau reload và một trường hợp phục hồi theo cấu trúc chủ đề đứng trước cần checkpoint assertion. Cả hai oracle mở đầu được lưu và giữ nguyên expected. Ca 20 lượt ảnh hưởng đến sửa mã được chuyển sang đối chiếu phát triển và thay bằng phiên khác trong tập nghiệm thu.
