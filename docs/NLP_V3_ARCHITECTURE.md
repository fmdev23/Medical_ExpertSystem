# Kiến trúc Y-AI NLP v3

## Luồng đang chạy

```mermaid
flowchart TD
    A["Chrome gửi lời kể tiếng Việt"] --> B["Flask POST /api/chat"]
    B --> C["NFC và tách báo cáo theo chủ thể"]
    C --> D["Span nguyên văn, scope trích dẫn, trạng thái và thời gian"]
    D --> E["Safety độc lập cho từng người"]
    D --> F["Dữ kiện của người dùng và câu hỏi đang chờ"]
    F --> G["Tri thức có nguồn và cổng đối chiếu BernoulliNB DDXPlus"]
    D -. "câu còn mơ hồ" .-> H["Từ vựng và TF-IDF ký tự"]
    H -. "nếu còn mơ hồ và người dùng đã bật" .-> I["LM Studio cục bộ"]
    H --> J["Gợi ý hỏi xác nhận"]
    I --> J
    E --> K["Cảnh báo ưu tiên"]
    F --> L["SQLite lưu phiên"]
    G --> M["SSE hoặc JSON"]
    J --> M
    K --> M
    L --> N["GET /api/case, khôi phục và xuất tóm tắt"]
```

`TextView` giữ ánh xạ Unicode về câu nhập. Parser bỏ nội dung dẫn lời và giả định khỏi đường cập nhật facts. Mệnh đề quay lại lời kể thật có thể dùng cue như “nhưng thực ra”. “Chẳng phải không” cho trạng thái chưa rõ. Cách viết trần “hong” trước một tính chất của họng hoặc cấu trúc phủ định có thể mơ hồ. Luồng giữ nhánh hỏi lại khi thiếu căn cứ. Triệu chứng chỉ được nhắc trong quá khứ không ghi đè trạng thái hiện tại đã xác nhận. [Chuẩn hóa](../nlp_text.py) · [Parser](../nlp.py)

`split_subject_views` giữ các khoảng ký tự của từng phần lời kể. “Ngực của tôi” hay “cổ tui” là cue quay lại người dùng, kể cả khi vế trước nói về gia đình. Bản 3.0.3 chuyển vị trí tên bộ phận và chủ sở hữu để khớp câu đảo trật tự như “ngực tui đang bị tức”. Quy tắc khác giữ vai trò của từ “vã” trong “vã mồ hôi” và tránh nhầm với liên từ “và”. Offset trả về vẫn tính trên văn bản gốc. [Parser](../nlp.py)

`language_entities` nhận các đề cập triệu chứng theo từng span, gồm người khác và nhắc lại ở quá khứ. `medical_entities.py` dùng từ điển cho bệnh, bộ phận, thuốc, xét nghiệm, tiền sử và yếu tố nguy cơ. Quy tắc đo nhận dạng nhiệt độ, huyết áp và đường huyết có đơn vị phù hợp. Nhãn bệnh trong lời hỏi chỉ là đề cập. `reported_conditions` có nguồn theo lời kể và bằng chứng người dùng báo. `language_candidates` mang phương pháp, evidence, span và score nếu có. Cosine similarity là điểm xếp hạng. Phần facts chỉ cập nhật sau lời kể có căn cứ hoặc sau khi người dùng xác nhận. [Thực thể](../medical_entities.py) · [Ứng viên](../symptom_ranking.py)

`conversation.py` giữ một trạng thái chuẩn cho mỗi mã. Câu trả lời ngắn cần câu hỏi đang chờ hoặc một triệu chứng hiện có đủ gần và duy nhất. Câu “đỡ” giữ triệu chứng đang có, còn “nay hết” có thể cập nhật nếu tìm được tham chiếu rõ. Lời kể riêng về người khác chặn suy diễn từ câu đáp ngắn sang hồ sơ của mình. Cookie định danh phiên được tách khỏi SQLite. Sửa đổi tận dụng trường JSON đang lưu hiện có. [Hội thoại](../conversation.py) · [Lưu trữ](../storage.py)

`safety.py` nhận các dấu hiệu theo từng chủ thể và chạy trước nhánh provider. Cảnh báo trong cùng lượt về người khác ngăn kết xuất xếp hạng bệnh và có `other_person_flags`. Cảnh báo này thuộc lượt đó. Cảnh báo của người dùng giữ theo phiên như cũ. `/api/status` có trường `nlp_version` để xác minh bản Flask đã chạy. [Flask](../app.py) · [Safety](../safety.py)

## Mô hình theo vai trò

| Vai trò | Thành phần |
|---|---|
| Demo mặc định | Từ điển, luật, Logistic Regression assertion có kiểm cue, TF-IDF ký tự cho gợi ý, SQLite, tri thức và BernoulliNB DDXPlus có cổng điều kiện |
| Tùy chọn bật bằng cấu hình | LM Studio loopback, đề xuất một mã từ danh sách ứng viên, kiểm schema và giới hạn thời gian |
| Thử nghiệm | LinearSVC span BIO, từ điển fit theo PhoNER, E5 và đầu học BIO, các fit Logistic Regression/LinearSVC/MLP NLP |
| Đánh giá bệnh offline | ExtraTrees Early Diabetes và Logistic Regression hai đầu ra Acute Inflammations. Lưu 21 tổ hợp nghiên cứu tách riêng ba bộ |

Khi mất provider hoặc JSON sai, lời đáp quay về luồng offline. Với những câu đã đủ căn cứ, phần gợi ý dùng từ vựng và TF-IDF trước, nhằm giới hạn chi phí. Tài liệu [benchmark](NLP_V3_EVALUATION.md) có đối chứng về chất lượng, độ trễ và mô hình đã loại.
