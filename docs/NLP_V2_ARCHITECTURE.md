# Kiến trúc NLP v2

```mermaid
flowchart LR
    A["Lời kể tiếng Việt"] --> N["NFC, phương ngữ, offset nguyên văn"]
    N --> P["Chủ thể, mệnh đề, trạng thái"]
    P --> S["Luật an toàn"]
    P --> C["Từ điển và LR trạng thái có căn cứ"]
    C --> Q["Từ vựng hoặc TF-IDF để hỏi lại"]
    Q -. "nếu bật và còn cần làm rõ" .-> L["LM Studio"]
    L --> V["Câu hỏi xác nhận"]
    Q --> V
    C --> D["Facts và phiên SQLite"]
    D --> S
    D --> K["Tri thức có nguồn và đối chiếu DDXPlus"]
    S --> R["Flask SSE và giao diện"]
    K --> R
    V --> R
```

Backend giữ nguyên văn, bảng offset NFC và văn bản tìm kiếm. “Hông lưng” giữ nghĩa vị trí cơ thể. Dữ kiện chỉ nói về quá khứ giữ trạng thái hiện tại đã xác nhận. Phủ định, đã hết, chưa rõ và chưa nhắc có cách xử lý riêng.

`language_entities` trong SSE `meta` chứa thuật ngữ bệnh, vị trí, xét nghiệm, thuốc, tiền sử và nguy cơ được nhắc tới. Thuật ngữ chỉ là thông tin ngôn ngữ. Span triệu chứng được gửi nếu lượt chưa bị tái cấu trúc do nhiều người. Offset tính theo ký tự Python. `normalized_span` của dấu hiệu thuộc mệnh đề đã chuẩn hóa.

Runtime dùng LR trạng thái và BernoulliNB DDXPlus cũ. Các ứng viên fit mới, E5, NER và chỉ mục mở rộng phục vụ thực nghiệm. Câu cần làm rõ đi qua ứng viên cục bộ trước, còn LM Studio có kiểm schema và chỉ đưa đề xuất. [Parser](../nlp.py) · [Điều phối](../chatbot.py) · [API](../app.py) · [An toàn](../safety.py)
