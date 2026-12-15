# Kiểm toán kiến trúc Y-AI Phase 5.3.3

Workspace `D:/NCTU/AI/medical_expert_system`, nhánh `main`, HEAD `80eea0bdc244299af15415141c44409c2c27474d`. Working tree sạch tại thời điểm tiếp quản. Baseline kiểm lại đạt 245/245 unit/API và 52/52 lượt Phase 5.3.2. Đối chiếu cả hai tầng với một tập mới trước khi sửa runtime. [Danh mục 216 tệp tại HEAD](../artifacts/phase5_3_3/source-audit.json) · [Unit baseline](../artifacts/phase5_3_3/baseline/unit.log) · [Phase 5.3.2](../artifacts/phase5_3_3/baseline/phase532/result.json)

## Luồng đã xác minh

```mermaid
flowchart TD
    UI[Trình duyệt gửi lượt chat] --> A[Flask nạp hồ sơ và câu hỏi từ SQLite]
    A --> N[Tách chủ thể, NLP và assertion cục bộ]
    N --> S[Đánh giá Safety trước khi gọi provider]
    S -->|Đủ điều kiện| P[Groq trả đề xuất có schema]
    S -->|Offline hoặc ưu tiên Safety| K[Quy tắc định tuyến]
    P --> D[Kiểm định schema và trích đoạn]
    D --> K
    K --> W[Ghi facts và cập nhật câu hỏi]
    W --> T[Safety và Knowledge Base quyết định nội dung]
    T --> R[Ghép nội dung phản hồi và ghi SQLite]
    R --> F[SSE hoặc JSON cập nhật chat và sidebar]
```

Điểm vào là `app.py` với `chat_turn`. `nlp.py` và `conversation.py` xác định chủ thể, assertion, thời điểm và câu đáp. `providers.py` gọi một lượt xử lý ngữ nghĩa khi `chat_configuration` cho phép. `semantic_cloud.py` và `shadow_mode.py` xác minh giới hạn trường, mã, vị trí bằng chứng và xung đột trong payload. `intent_router.py` và `chatbot.py` quyết định hành động. `knowledge_base.py`, `safety.py` và `diagnosis.py` xử lý suy luận theo phạm vi. `storage.py` lưu cả phiên bằng ghi có điều kiện và cấp phiên riêng theo tab. `static/app.js` cập nhật sidebar từ dữ kiện API.

NLP v3 dùng từ điển và luật làm nguồn chính, có tầng xử lý assertion và tìm ứng viên khi phù hợp. Các bảng bệnh và hướng dẫn truy từ `knowledge_base/`. DDXPlus BernoulliNB ở chế độ `research_only` theo manifest. ExtraTrees và Logistic Regression ở hai bộ UCI phục vụ so sánh thực nghiệm. Hồ sơ E5, PhoBERT, XLM-R và Groq 120B thuộc phần nghiên cứu. Luồng đang chạy dùng Groq GPT‑OSS 20B khi cấu hình phù hợp. [Bằng chứng Phase 5.3.2](PHASE_5_3_2_IMPLEMENTATION_REPORT.md) · [DDXPlus manifest](../data/ddxplus_model_manifest.json)

## Các lỗi đã tái hiện và vị trí sửa

| Mục | Bằng chứng ở baseline | Nguyên nhân và hướng sửa |
|---|---|---|
| A · Cảm xúc | Ở D02, Groq trả đúng quan sát bất an với trích đoạn nguyên văn, trong khi hồ sơ và lời đáp chưa có quan sát tương ứng. | `g.turn_affect` chỉ lấy từ lần chạy cục bộ trước khi có proposal. Hàm ghi phiên nhận danh sách đó. Hợp nhất quan sát sau khi nhận provider, xác minh chủ thể, trích đoạn, phủ định và thời điểm. |
| B · Nhiều triệu chứng | D02 lưu đau đầu và bỏ sót khó ngủ. D11 vẫn chỉ lưu đau đầu dù có ứng viên về họng đủ căn cứ để hỏi. | `semantic_clarification` chỉ đi qua nhánh `not codes` và danh sách `_ROUTINE_HINTS`. `reconcile_semantic_slots` chỉ gắn slot vào dấu hiệu đã nhận ra. Đối chiếu riêng từng ứng viên, giữ dấu hiệu cục bộ và thêm dạng diễn đạt được xác minh. `_ROUTINE_HINTS` tiếp tục phục vụ đường gọi Groq cũ. |
| C · Phản hồi | Lời dẫn nhận ba giá trị `none`, `reflect`, `brief`. Ở D02, câu vừa lặp mốc “trong khoảng từ”, vừa thiếu phần cảm xúc và khó ngủ. | Style được áp dụng trước khi có một kế hoạch phản hồi chứa đầy đủ dữ kiện đã xác minh. Ghép phần phản hồi đã duyệt với lời dẫn dựa trên cảm xúc hiện tại, chuẩn hóa cách nói về thời điểm và đo thử phương án cho Groq diễn đạt lại phần mở đầu. |
| D · Mức chắc chắn và vòng đời | “Tôi nghĩ mình bị đau đầu” được ghi đang có. “Hết lo lắng” lại cập nhật như đang lo. Trạng thái cảm xúc có thể theo phiên quá lâu. | Phạm vi assertion chưa bao hàm đủ cấu trúc tự nhận và tương lai. Bộ cảm xúc thiếu nhánh kết thúc và ngưỡng hết hiệu lực. Phân loại lại và bổ sung nhật ký chuyển đổi. |
| E · Hồi quy Safety trong lúc sửa | Nếu dùng riêng trạng thái `unknown` cho “nghĩ mình bị khó thở và đau ngực”, thử nghiệm giữa chừng làm mất cảnh báo tổ hợp. | Bộ Safety nhận tập triệu chứng hiện có. Đưa dấu hiệu có bằng chứng về tình trạng *có thể đang xảy ra* vào một bản tạm cho Safety và vẫn lưu `unknown` trong hồ sơ. Quy tắc và cách diễn đạt cảnh báo dùng nguồn hiện hành. |

[Tái hiện baseline bằng provider giả lập](../artifacts/phase5_3_3/baseline/mock-paired/result.json) · [Raw Groq ở baseline](../artifacts/phase5_3_3/baseline/live/result.json) · [Groq Structured Outputs](https://console.groq.com/docs/structured-outputs) · [Nguồn Safety về khó thở](https://www.nhs.uk/symptoms/shortness-of-breath/)

## Dữ liệu và mô hình đối chiếu

Tập triệu chứng **3 × 7** là `data/phase5_3_semantic.jsonl`, với ba mẫu cho mỗi nhóm `direct`, `long_multi`, `dialect`, `negation`, `correction`, `pending`, `emotional`. Kiểm thử pairwise có chín tổ hợp tại `test_phase5_3_2.py`. Ma trận ML độc lập có 21 dòng thực nghiệm từ ba bộ phân loại và bảy thuật toán. Đối chiếu SHA‑256 cho 7/7 tài sản gốc và 7/7 tài sản dữ liệu mở rộng. [Tập 21 lượt ngữ nghĩa](../data/phase5_3_semantic.jsonl) · [Ma trận ML](../artifacts/bao-ve-20261204/experiments.csv) · [Đối chiếu hash](../artifacts/phase5_3_3/source-audit.json)
