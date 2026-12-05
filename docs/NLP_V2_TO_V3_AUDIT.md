# Kiểm toán từ NLP v2 sang NLP v3

## Môi trường và baseline

Đối chiếu trực tiếp trên workspace `D:\NCTU\AI\medical_expert_system`. HEAD chính xác là `b6b45451d9a87fa5c60c02c2d0f3d6e0dc952adf`. Cây Git sạch lúc bắt đầu. Tạo nhánh `codex/yai-nlp-v3` từ cùng HEAD. `.env`, `.runtime/`, `.run-tmp/`, `.venv/`, `artifacts/` và `data/raw/` là các mục local được ignore. Quyền ghi được xác minh khi tạo thư mục biên bản. [Git snapshot](../artifacts/nlp_v3/phase2-20261205-v1/baseline/git-status.txt) · [Môi trường](../artifacts/nlp_v3/phase2-20261205-v1/baseline/environment.json) · [SHA-256 baseline](../artifacts/nlp_v3/phase2-20261205-v1/baseline/integrity.json)

Hồ sơ audit cũ nằm ở gốc dự án. Master prompt cũ trong `context_y-ai/` mô tả việc kiểm toán một đợt trước. Prompt người dùng đính kèm ngày 05/12/2026 xác định phạm vi triển khai Giai đoạn 2. [Hồ sơ ngữ cảnh](../Y_AI_PROJECT_CONTEXT.md) · [Kiến trúc gốc NLP v2](NLP_V2_ARCHITECTURE.md)

## Luồng đang chạy ở baseline

```mermaid
flowchart LR
    A["Chrome nhập lời kể"] --> P["POST /api/chat"]
    P --> I["Tách chủ thể và phân loại ý định"]
    I --> D["Parser từ điển, Unicode, assertion"]
    D --> S["Safety trước provider"]
    S --> F["Ghép facts và trạng thái pending"]
    F --> K["Luật, tri thức và đối chiếu DDXPlus có điều kiện"]
    D -. "câu chưa phân tích được" .-> R["Ứng viên từ vựng, TF-IDF, LM Studio tùy chọn"]
    R --> F
    K --> X["SQLite và phản hồi SSE"]
```

Flask `app.py` gọi `understand_turn`, trích xuất bằng `nlp.py`, chạy Safety độc lập trước provider rồi hợp nhất state. `chatbot.py` đối chiếu BernoulliNB chỉ với các bệnh và điều kiện đã qua cổng theo tri thức. `GET /api/status` báo checkpoint nạp, còn log phiên Chrome ghi checkpoint đã thực sự được gọi. `assertion_model.py` hỗ trợ Logistic Regression rồi kiểm lại cue của luật. `medical_entities.py` v2 dùng từ điển. Hai mô hình UCI, MLP assertion, VietMed-NER và E5 ở luồng nghiên cứu, CLI hoặc benchmark riêng. `GET /api/case`, cookie phiên và `storage.Store` đọc tóm tắt từ SQLite. [Flask](../app.py) · [Đối chiếu bệnh](../diagnosis.py) · [Provider](../providers.py) · [Phiên SQLite](../storage.py)

## Tái lập

44/44 unittest chạy lại, 329/329 lượt hội thoại chung và 21/21 lượt NLP v2 qua Flask test client. Các phép đo mới có JSON riêng. Challenge 20 câu cũ dùng để tái lập hồi quy, vì dữ liệu này đã được xem khi phát triển NLP v2. Macro-F1 là F1 trung bình theo lớp, mỗi lớp có trọng số bằng nhau. [Unit](../artifacts/nlp_v3/phase2-20261205-v1/baseline/unittest.log) · [Flask 329 lượt](../artifacts/nlp_v3/phase2-20261205-v1/baseline/dialogue-all-flask.json) · [Flask 21 lượt](../artifacts/nlp_v3/phase2-20261205-v1/baseline/dialogue-nlp_v2-flask.json) · [Benchmark thành phần](../artifacts/nlp_v3/phase2-20261205-v1/baseline/components-nlp-v2.json)

Chrome có cửa sổ đã tái lập 329/329 lượt cũ, 21/21 lượt NLP v2 và 56/56 hàng nguồn trên instance rate limit thường. Lượt bulk chạy thêm toàn bộ 4.832 hàng đủ điều kiện và cũng khớp cả 4.832. Kết quả 110 lần có gọi DDXPlus trong bulk là số lượt kích hoạt. Bộ 20 ca cũ đạt 20/20 facts, ba ca có kỳ vọng Safety đều khớp và Assertion Macro-F1 tái lập 1,0000 trên bộ cũ đã qua sửa lỗi. [Tập mẫu](../artifacts/nlp_v3/phase2-20261205-v1/baseline/source-56/chrome-results.json) · [Chrome 21 lượt](../artifacts/nlp_v3/phase2-20261205-v1/baseline/nlp_v2/semantic-check.json) · [Chrome bulk](../artifacts/nlp_v3/phase2-20261205-v1/baseline/chrome/chrome-results.json)

## Các lỗi baseline đã tái hiện

1. “Ho từ hôm qua, còn vợ tôi bị sốt” đưa cả hai dấu hiệu vào hồ sơ. “Tui đau hông lưng” có thể sinh thêm thực thể họng.
2. “K bị sốt” bị ghi là sốt đang có và “không phải không đau đầu” bị ghi là phủ định đơn.
3. Ví dụ trích dẫn có đau ngực và khó thở tạo cảnh báo. Một lượt kể người nhà có dấu hiệu cấp cứu có thể hiện chữ nhưng thiếu cờ ưu tiên của API.
4. “Nay hết rồi” không cập nhật lượt ho trước đó. Quá khứ trong cùng lời kể có thể thay thế fact hiện tại.
5. Span của dấu hiệu trong lượt trộn nhiều chủ thể và các giá trị y tế chưa được xuất nhất quán.

Development dùng câu kỹ thuật và các bộ hồi quy đã biết. Thực nghiệm PhoNER dùng split chính thức, kiểm chồng lặp trước fit. Tập mới đánh giá sau khi khóa mã, dataset, cấu hình và checkpoint. [Ca tái hiện baseline](../artifacts/nlp_v3/phase2-20261205-v1/baseline/observed-defects.json) · [Kết quả phát triển](NLP_V3_EVALUATION.md)
