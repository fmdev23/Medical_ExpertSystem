# Kiểm toán Y-AI Phase 2.1.2 Closure

Kiểm toán ngày 08/12/2026 trong workspace `D:\NCTU\AI\medical_expert_system`. Khi bắt đầu, `main` và `origin/main` cùng ở `23e3e4a68383f3ebded981fad88c0ebad36ff74e` sau khi fetch. Working tree và index sạch. Các lần kiểm tra ứng dụng dùng SQLite riêng tại cổng loopback, với provider chat và truy cập cloud tắt.

## Luồng xử lý thực tế

```mermaid
flowchart TD
    A["Chat UI và POST /api/chat"] --> B["app.py xác định phiên và tách chủ thể"]
    B --> C["NLP nhận diện cụm từ, phạm vi phủ định và thời gian"]
    C --> D["Safety đọc lời kể và bản sao facts trước khi định tuyến"]
    D --> E["Intent Router chọn tuyến trả lời"]
    E --> F["Conversation cập nhật facts, profile và pending khi đủ căn cứ"]
    F --> G["Safety duy trì cờ của phiên"]
    G --> H["Cảnh báo hoặc nhận định theo Knowledge Base"]
    H --> I["Đối chiếu DDXPlus nếu đủ điều kiện và có checkpoint"]
    H --> J["Soạn phản hồi"]
    I --> J
    J --> K["SQLite lưu facts, pending, kết quả và tin nhắn"]
    K --> L["SSE hoặc JSON, sidebar và khôi phục bằng /api/case"]
```

`app.py` quyết định có ghi dữ kiện hay chỉ phản hồi xã giao, tâm sự hoặc kiến thức. Nó tách lời kể về người khác trước khi xét hồ sơ bản thân. `nlp.py`, `nlp_text.py` và `medical_entities.py` cung cấp mã, span, chủ thể và các trạng thái `present`, `absent`, `resolved`, `unknown`. `assertion_model.py` có thể hỗ trợ ở bước hiểu tự động. `safety.py` chạy trước tuyến phản hồi và sau khi cập nhật hồ sơ. Cờ nguy hiểm đã lưu được giữ trong phiên, kể cả khi lượt tiếp theo chỉ hỏi đánh giá.

`chatbot.py` dùng các mẫu có nguồn trong `knowledge_base/patient_guidance.json`. `diagnosis.py` dùng Bernoulli Naive Bayes của DDXPlus để đối chiếu khi kết quả Knowledge Base, điều kiện áp dụng và chính sách trên checkpoint đều phù hợp. Luồng chat chính đi qua `assess_case()`. `engine.py` và `rules_vie.py` còn phục vụ đối chiếu, lựa chọn ứng viên và các luồng nghiên cứu. Hai checkpoint UCI phục vụ hai bài toán riêng trong ma trận 21 tổ hợp. Danh mục dữ liệu, nguồn và hướng dẫn tái lập nằm trong [data/datasets.json](../data/datasets.json) và [báo cáo đồ án](BAO_CAO_TIEN_DO_2026-12-04.md).

`static/app.js` hiển thị tên và trạng thái do backend cung cấp. Chat trực tiếp, tải lại trang và tải tóm tắt đều đọc từ hồ sơ phiên. Việc gộp tên Sốt và Sốt cao được làm ở phép chiếu từ facts cho người đọc. Các mã dùng trong suy luận vẫn có thể cùng tồn tại.

## Các lỗi đã tái hiện

| ID | Mức | Quan sát trước sửa | Nguyên nhân và cách sửa |
|---|---|---|---|
| C01 | P1 | “sáng thức dậy thấy hơi choáng” chỉ tạo câu hỏi xác nhận. Ba lượt kể đau khi nuốt không lưu được đau họng. | `nlp.py` chỉ nhận choáng đơn từ trong phạm vi hẹp và còn thiếu cấu trúc động từ nuốt đi cùng vị từ đau/rát. Bổ sung ngữ cảnh thức dậy và cụm đau khi nuốt có phạm vi assertion, lưu nguyên văn span. Khó nuốt/vướng được hỏi rõ riêng. |
| C02 | P1 | “vậy cuối cùng tôi bị gì” rơi vào fallback dù phiên còn nhiều dấu hiệu. Các cách nói “rốt cuộc”, “có vấn đề gì” và hỏi về tình trạng cũng có khoảng trống. | `chatbot.py` và `intent_router.py` nhận nhóm câu tự hỏi về tình trạng và câu có tham chiếu. Câu hỏi kiến thức riêng và phần lời kể thật trong câu ghép đi đúng tuyến. Khi được yêu cầu đánh giá, phản hồi đọc toàn bộ facts đang có. |
| C03 | P1 | Sidebar và lời đáp có cả “Sốt” và “Sốt cao”. Sau “đã hết sốt cao”, fact `fever` suy ra vẫn present. | `nlp.py` ghi quan hệ `implied_by`. `conversation.py` hòa giải thứ tự phát biểu, kết thúc dấu hiệu liên kết và giữ cơn mới hay mức khác có căn cứ. API, tóm tắt và giao diện hiển thị một tên cho cùng trạng thái. |
| C04 | P2 | “nay tôi thấy không khỏe” và “không ảnh hưởng nhiều” trả lời chung. Lượt khai triệu chứng mới giống lời tóm tắt toàn phiên. Trong vòng kiểm tra Chrome tiếp theo, lời kể trùng còn làm lặp cả hướng dẫn. | Router hỏi rõ thể chất, tinh thần hay cả hai khi lời kể còn chung. Parser mức ảnh hưởng phân biệt nhẹ với không ảnh hưởng. Phản hồi nói “ghi nhận thêm” khi có dữ kiện mới và xác nhận ngắn khi dữ kiện không đổi, trừ khi cần tiếp tục cảnh báo hoặc trình bày nhận định. |
| C05 | P2 | “Tối qua có một lần, sáng nay lại bị” và câu ăn xong mới đau không gắn thông tin vào triệu chứng. | Bổ sung thời điểm lần trước, lần xuất hiện lại và hoàn cảnh ăn uống cho dấu hiệu duy nhất có tham chiếu rõ. Giữ trường khởi phát riêng. Khi nhiều dấu hiệu có thể cùng được nhắc, hỏi tên dấu hiệu trước khi ghi. |
| C06 | P2 | “Dạ xin chào” và lời tự sự “tui khó nói với ai, nghe lòng nặng quá” đi vào fallback. | Bổ sung quy tắc chào có tiếng đệm và tín hiệu tâm sự gián tiếp. Người dùng có thể quay lại chủ đề cảm xúc đã tạm gác. Dấu hiệu thể chất và cảnh báo vẫn được tiếp nhận qua tuyến hiện có. |
| C07 | P1 | Một thử nghiệm mở rộng tuyến hỏi thêm làm lệch bốn lượt legacy đã khai tuổi và một ca Phase 2.1 mất sổ mũi sau lời dẫn hỏi sức khỏe. Cách nói “chưa muốn nói tuổi” đổi nhãn ở một ca follow-up chưa có chủ đề y tế. | Giới hạn câu hỏi mới vào trường hợp thật sự cần số đo. Tách câu hỏi kiến thức có chủ đề khỏi lời dẫn theo sau bằng một khai báo riêng. Tiếp nhận cách từ chối tạm thời về tuổi khi đã có ngữ cảnh y tế hoặc có câu hỏi tuổi đang chờ. Các oracle lịch sử được giữ để kiểm tra lại. |

Ở lượt hỏi cuối của kịch bản gốc, phản hồi liệt kê cả chóng mặt, đau họng, sốt cao, ho, đau bụng và buồn nôn. Trường đo thân nhiệt được hỏi khi phù hợp và lời khuyên dùng nguồn hiện có về sốt cao kèm đau họng. Sốt do người dùng kể và nhiệt độ đã đo là hai loại dữ kiện. Câu “uống ít nước” được giữ trong lời kể và không tạo fact mất nước. [NHS về đau họng](https://www.nhs.uk/symptoms/sore-throat/) · [NHS về khó nuốt](https://www.nhs.uk/symptoms/swallowing-problems-dysphagia/) · [NHS về chóng mặt](https://www.nhs.uk/symptoms/dizziness/)

## Phạm vi bằng chứng

- [Fixture 12 lượt nguyên văn](../data/phase2_1_2_closure_screenshot.jsonl) giữ đúng thứ tự và nội dung người dùng cung cấp. Điểm được đối chiếu trên facts, trạng thái hội thoại, nội dung phản hồi, Safety, SQLite và Chrome.
- [Holdout Closure](../data/phase2_1_2_closure_holdout.jsonl) gồm 41 lượt trong 3 phiên. Hash được chốt trước khi chấm và file không đổi sau lần mở đầu. Đây là tập kiểm thử kỹ thuật do cùng tác giả biên soạn, chưa có người rà độc lập hoặc chuyên gia y tế xác nhận.
- Ca nhập vai tự do được gửi lần lượt qua giao diện Chrome, sau khi đọc phản hồi của lượt trước. Các ca này dùng để phát hiện lỗi. Chúng thuộc tập đối chiếu phát triển.
- Bộ legacy nguyên bản có 171 lượt sai khác đã có tại baseline. Nhiều kỳ vọng cũ đòi hỏi kết quả dành cho người lớn khi người dùng chưa khai tuổi. Phép kiểm thứ hai thêm lượt khai 30 tuổi trong từng phiên thử để kiểm hồi quy trên phạm vi đủ điều kiện. Hai kết quả được báo cáo riêng và fixture gốc được bảo toàn.
- Các cụm mơ hồ có nhiều triệu chứng, nhiều mốc hoặc chủ thể ẩn vẫn có thể cần làm rõ hoặc chỉ ghi thời gian ở hồ sơ chung. Độ tự nhiên và hiệu quả lâm sàng cần bằng chứng từ người dùng và chuyên gia ngoài các oracle kỹ thuật này.

Biên bản nghiệm thu và hướng dẫn chạy lại nằm trong [báo cáo nghiệm thu Closure](PHASE2_1_2_CLOSURE_ACCEPTANCE_REPORT.md). Raw log, ảnh và SQLite thử nghiệm nằm dưới `artifacts/phase2.1.2-closure/`.
