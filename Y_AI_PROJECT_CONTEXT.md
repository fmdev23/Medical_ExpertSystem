# Y-AI — Hồ sơ ngữ cảnh dự án và kiểm toán kỹ thuật

**Ngày khảo sát** 05/12/2026, giờ Việt Nam (UTC+7)  
**Workspace** `D:/NCTU/AI/medical_expert_system`  
**Phạm vi** Mã nguồn, dữ liệu và metadata cục bộ, checkpoint, log, báo cáo kiểm thử có sẵn và trạng thái Git. Hồ sơ đánh giá trạng thái của workspace và các lần chạy đã được lưu.

Các nhãn `[VERIFIED-CODE]`, `[VERIFIED-DATA]`, `[VERIFIED-ARTIFACT]`, `[VERIFIED-LOG]` và `[VERIFIED-TEST]` nêu loại bằng chứng dùng để kiểm tra. `[USER-PROVIDED]` và `[CODEX-REPORTED]` chỉ thông tin do người dùng hoặc báo cáo cũ cung cấp. `[INFERENCE]` là diễn giải dựa trên bằng chứng được dẫn. `[NOT-FOUND]` là chưa tìm thấy trong phạm vi khảo sát. `[UNKNOWN]` là dữ kiện chưa đủ để kết luận. Kết quả lưu được xác minh bằng cách đọc và đối chiếu, còn việc xác minh tiến trình đang chạy và chạy lại thí nghiệm nằm ngoài phạm vi lần này. [Phạm vi đã giao](context_y-ai/MASTER_PROMPT_READ_ONLY_YAI_AUDIT.md)

## Mục lục

1. [Executive Summary](#audit-01)
2. [Project Identity & Scope](#audit-02)
3. [Environment & Technology Stack](#audit-03)
4. [Repository Structure](#audit-04)
5. [System Architecture](#audit-05)
6. [End-to-End Conversation Flow](#audit-06)
7. [NLP & Symptom Representation](#audit-07)
8. [Rules & Knowledge Base](#audit-08)
9. [Dataset Inventory](#audit-09)
10. [Training Pipeline](#audit-10)
11. [Experiment Matrix — 3 × 7 = 21](#audit-11)
12. [Selected Models & Runtime Integration](#audit-12)
13. [Other NLP/ML Components](#audit-13)
14. [Model Evaluation & Partial-Symptom Evaluation](#audit-14)
15. [Testing & Browser Evidence](#audit-15)
16. [Runtime Data Flow & Deployment](#audit-16)
17. [Current Strengths](#audit-17)
18. [Current Limitations & Risks](#audit-18)
19. [Discrepancies & Unverified Claims](#audit-19)
20. [Change History & Current Working State](#audit-20)
21. [Glossary](#audit-21)
22. [Context Handoff for the Next Session](#audit-22)
23. [Appendix — Evidence Index](#audit-23)

<a id="audit-01"></a>

## 1. Executive Summary

- **[VERIFIED-CODE] Y-AI là ứng dụng AI lai hỗ trợ trình bày và đối chiếu triệu chứng bằng tiếng Việt.** Giao diện gửi văn bản tới Flask. Backend nhận diện trạng thái triệu chứng, ghi dữ kiện vào phiên SQLite, xét cảnh báo, chọn mẫu tri thức có nguồn và có thể gắn đối chiếu từ Bernoulli Naive Bayes đã học trên DDXPlus. Logistic Regression + TF-IDF là bộ phân loại trạng thái triệu chứng phụ. [Luồng chat](app.py#L149) · [Điều phối](chatbot.py#L106) · [Mô hình trạng thái](assertion_model.py#L113)
- **[VERIFIED-DATA] [VERIFIED-LOG] Ma trận có 21/21 cặp bộ dữ liệu–họ mô hình.** Ba bộ được giữ riêng và mỗi bộ đã đánh giá bảy họ. Các mô hình được chọn là ExtraTrees cho Early Stage Diabetes, Logistic Regression hai đầu ra cho Acute Inflammations và Bernoulli Naive Bayes cho DDXPlus. CSV lưu cả 21 dòng, còn checkpoint phân loại được lưu cho từng mô hình được chọn. [Ma trận gốc](artifacts/bao-ve-20261204/experiments.csv) · [Báo cáo máy sinh](artifacts/bao-ve-20261204/experiments.json)
- **[VERIFIED-ARTIFACT] [VERIFIED-TEST] Demo phân loại dùng một checkpoint DDXPlus.** Hai checkpoint UCI hiện diện trên đĩa và có kết quả đánh giá offline. Biên bản Chrome đã ghi các lượt giao diện qua Flask có và không có đối chiếu DDXPlus. Báo cáo hồi quy gần nhất có hash của các tệp web trùng workspace đang khảo sát. [Đường dẫn nạp](diagnosis.py#L10) · [Biên bản Chrome gần nhất](artifacts/doi-chieu-mo-hinh-20261205/dialogue-chrome/chrome-results.json)
- **[INFERENCE] [UNKNOWN] Mức độ kiểm chứng phù hợp với một đồ án nghiên cứu.** DDXPlus gồm ca mô phỏng, Acute do chuyên gia xây dựng, còn Early Diabetes là bảng hỏi một bệnh viện tại Bangladesh. Hồ sơ hiện có chưa xác nhận hiệu quả lâm sàng trên người bệnh Việt Nam. Kết quả hiện trường ở mục 15 là bằng chứng của các phiên cũ có thời điểm ghi nhận. [Danh mục nguồn](data/datasets.json) · [Kết quả đánh giá](artifacts/bao-ve-20261204/experiments.json)

<a id="audit-02"></a>

## 2. Project Identity & Scope

**[USER-PROVIDED]** Ràng buộc học thuật được ghi từ ảnh trao đổi với giảng viên ngày 05/11/2026. Đồ án cần demo, tối thiểu ba bộ riêng và tối thiểu năm họ mô hình trên từng bộ. Ma trận 3 × 7 hiện có đáp ứng cấu trúc này theo tiêu chí đã được cung cấp. Tình trạng chấm hoặc phê duyệt của giảng viên chưa có bằng chứng độc lập trong kiểm toán. [Kế hoạch C](docs/KE_HOACH_C.md) · [Tiêu chí trong manifest](data/datasets.json) · [Ma trận](#audit-11)

**[VERIFIED-CODE]** Đối tượng của luồng nhận định là người trưởng thành mô tả triệu chứng hoặc hỏi thông tin trước khi khám. Giao diện tiếp nhận câu kể tự nhiên, có thẻ dữ kiện, lời giải thích, liên kết nguồn, câu hỏi bổ sung và tóm tắt tải xuống. Thông tin bệnh do người dùng báo có nhóm trạng thái riêng. Tuổi dưới 18 rẽ sang hướng dẫn về phạm vi nhi khoa và bỏ xếp nhóm người lớn. Thiếu tuổi được xử lý theo mặc định 18 trong nhiều điều kiện, nên mặc định này chỉ là hành vi phần mềm. [Giao diện](templates/index.html) · [Guard và phạm vi tuổi](app.py#L248) · [Nhánh thiếu dữ kiện](chatbot.py#L748)

**[VERIFIED-CODE] [NOT-FOUND]** Kiến trúc hiện tại là các module Python gọi nhau trong cùng ứng dụng. Trong các call site đã kiểm, phần chat dùng tri thức có nguồn và xếp hạng có điều kiện. Cơ sở dữ liệu vector, agent tự trị, bỏ phiếu giữa ba checkpoint và cơ chế cập nhật trọng số từ hội thoại chưa có trong đường chạy này. [Các nhánh chat](app.py#L149) · [Tích hợp mô hình](chatbot.py#L106) · [Cơ chế lưu phiên](storage.py#L27)

<a id="audit-03"></a>

## 3. Environment & Technology Stack

| Thành phần | Phiên bản hoặc công nghệ xác minh | Bằng chứng |
|---|---|---|
| Hệ điều hành và thiết bị của lượt train lưu | Windows, CPU. Hồ sơ phần cứng cũ ghi Ryzen 7 5825U trên ThinkPad E14 Gen 4. | [Metadata train](artifacts/bao-ve-20261204/experiments.json) · [Báo cáo phần cứng cũ](artifacts/lmstudio-20261204/hardware.json) |
| Python và web | Python 3.14.3 theo `.venv/pyvenv.cfg` và log. Flask 3.1.3, Jinja2 3.1.6 và Werkzeug 3.1.7 theo metadata gói đã cài. Venv cho phép gói cài ở môi trường Python gốc. | [Ghim thư viện](requirements.txt) · [Đối chiếu môi trường của lần train](artifacts/bao-ve-20261204/setup.json) |
| Học máy | scikit-learn 1.8.0, NumPy 2.4.4, joblib 1.5.3. Metadata cục bộ còn ghi SciPy 1.17.1 và threadpoolctl 3.6.0. Pipeline ma trận dùng scikit-learn và giới hạn thread pool khi train. | [Ghim thư viện](requirements.txt) · [Mã huấn luyện](diagnosis_training.py#L347) |
| NLP và lưu trữ | Regex, Unicode NFD, từ điển và bộ phân loại TF-IDF tùy luồng. SQLite qua `sqlite3` và API Flask. JS, HTML và CSS tĩnh cho browser. | [Chuẩn hóa](nlp.py#L469) · [TF-IDF](assertion_model.py#L48) · [SQLite](storage.py#L9) |
| Dụng cụ ngoài runtime chính | Node.js và Playwright 1.62.1 với Chrome 158.0.8127.108 theo báo cáo. Phân tích Parquet dùng PyArrow nếu có hoặc Node + Hyparquet cục bộ và Zstandard của Python. LM Studio và các nhà cung cấp cloud là tùy chọn theo cấu hình. | [Biên bản Chrome](artifacts/doi-chieu-mo-hinh-20261205/dialogue-chrome/chrome-results.json) · [Parquet](extension_training.py#L46) · [Nhà cung cấp](providers.py#L123) |

**[VERIFIED-CODE]** Entry point được tài liệu nêu là `start.cmd`, `start.ps1` hoặc `python app.py`. Các script Windows trỏ vào `.venv/Scripts/python.exe`. `app.py` có thể chạy lại chính nó bằng interpreter của dự án nếu gọi trực tiếp qua Python khác. Cổng mặc định là 10000 và bind mặc định là loopback. `train.py` là CLI riêng cho đánh giá và huấn luyện. Các lệnh này được kiểm tra qua source và báo cáo sẵn có. [Hướng dẫn repo](README.md#chạy-trên-windows) · [Entrypoint](app.py#L18) · [CLI](train.py#L98)

<a id="audit-04"></a>

## 4. Repository Structure

**[VERIFIED-CODE]** Cây rút gọn theo luồng gọi. Các đường dẫn tương đối bắt đầu từ thư mục gốc đã ghi trên đầu hồ sơ.

```text
.
├── app.py, start.cmd, start.ps1          Flask và cách khởi chạy
├── chatbot.py, conversation.py, nlp.py Điều phối, trạng thái, nhận diện câu kể
├── safety.py, storage.py, providers.py Cảnh báo, SQLite, bộ phân tích ngôn ngữ tùy chọn
├── knowledge_base.py
│   └── knowledge_base/                 patient_guidance.json và rule_sources.json
├── diagnosis.py, assertion_model.py    Nạp và suy luận hai loại mô hình
├── diagnosis_data.py, diagnosis_training.py, train.py
├── engine.py, rules_vie.py             Engine luật cũ để đối chứng offline
├── extension_training.py             NER, truy xuất và kiểm kê ViBioMIR
├── templates/index.html, static/       Giao diện và giao tiếp API
├── data/
│   ├── datasets.json, ddxplus_vi.json  Nguồn, hash, quy trình và ánh xạ
│   ├── *.json, *.jsonl                 Bộ mẫu chức năng và trạng thái triệu chứng
│   └── raw/                           ZIP, CSV, Parquet, XML cục bộ
├── artifacts/
│   ├── *_best.joblib, assertion_*.joblib, experiments.*
│   ├── bao-ve-20261204/                Lượt train và nguồn đối chiếu gốc
│   ├── doi-chieu-mo-hinh-20261205/       Kiểm thử, hồi quy và thay đổi cỡ train
│   └── extensions/, ...               Các thí nghiệm và phiên cũ
├── test_app.py, scripts/               Unit, Flask test client, Chrome, đối chứng
├── requirements.txt, .env.example       Phụ thuộc và tên biến cấu hình
└── docs/, context_y-ai/                 Báo cáo, tài nguyên và phạm vi kiểm toán
```

`.git/` chỉ được khảo sát qua lệnh đọc Git. `.venv/` chỉ đọc cấu hình và metadata gói cần thiết. Bỏ qua cache, binary vendor, profile Chrome và nội dung GGUF. `.run-tmp/` chỉ đọc script kiểm thử liên quan. `.runtime/` chỉ kiểm kê sự hiện diện ở mức thư mục, còn schema được xác minh qua code. `.env` và cấu hình cá nhân chỉ xác minh có tệp. PDF/DOCX học thuật được kiểm kê tên, phần nội dung học thuật được truy về Markdown và bằng chứng kỹ thuật gốc. [Quy tắc ignore](.gitignore) · [Storage](storage.py) · [Danh mục chuẩn bị](docs/TAI_DU_LIEU_VA_TU_TRAIN.md)

<a id="audit-05"></a>

## 5. System Architecture

**[VERIFIED-CODE]** Sơ đồ phản ánh các module có thật. Nhánh provider là tùy chọn, còn nhánh CLI train tách khỏi lượt chat. Khi model bệnh đồng thuận, phần `primary` vẫn là kết quả khớp tri thức. Backend thêm nguồn DDXPlus và cập nhật metadata chứ không thay danh sách nhóm bằng toàn bộ bảng xếp hạng.

```mermaid
flowchart LR
    UI["Chrome / JS và template"] --> API["Flask app.py"]
    API --> DB["SQLite Store"]
    DB --> API
    API --> CTX["conversation.py và chatbot.py"]
    CTX --> NLP["nlp.py: từ điển, trạng thái, chủ thể"]
    CTX --> ASSERT["assertion_model.py: TF-IDF + LR"]
    CTX -. "chỉ khi cấu hình và đủ điều kiện" .-> LLM["providers.py: gợi ý ngôn ngữ"]
    CTX --> GUARD["safety.py: cảnh báo"]
    CTX --> KB["patient_guidance.json: mẫu có nguồn"]
    CTX --> INF["diagnosis.py: đối chiếu DDXPlus"]
    INF --> DDX["artifacts/ddxplus_best.joblib"]
    RAW["Ba nguồn dữ liệu độc lập"] --> TRAIN["CLI train.py và diagnosis_training.py"]
    TRAIN --> DDX
    TRAIN --> UCI["Hai checkpoint UCI và ma trận đánh giá"]
    GUARD --> REPLY["Tạo câu trả lời tại backend"]
    KB --> REPLY
    INF --> REPLY
    REPLY --> API
    API --> UI
```

**[VERIFIED-CODE]** `engine.py` dùng `rules_vie.py` và `rule_sources.json` cho baseline. `conversation.pick_question()` cũng tham chiếu engine, nhưng route chat hiện gọi `chatbot.next_question()`. MedQuAD góp một JSON URL cố định cho bốn chủ đề. Index TF-IDF của MedQuAD chỉ thấy ở đường thực nghiệm. [Baseline trong huấn luyện](diagnosis_training.py#L224) · [Câu hỏi đang dùng](app.py#L288) · [Tham chiếu MedQuAD](knowledge_base.py#L16)

<a id="audit-06"></a>

## 6. End-to-End Conversation Flow

### Giao tiếp HTTP và hành vi giao diện

| Route và hàm | Đầu vào và xử lý | Đầu ra và nơi sử dụng |
|---|---|---|
| `GET /` → `index()` | Flask render `templates/index.html`. | Chat, sidebar, ô nhập, gợi ý, nút gửi và tóm tắt. [app.py](app.py#L144) |
| `POST /api/chat` → `chat()` | JSON object có `message` kiểu chuỗi, sau trim dài 1–2.000 ký tự. `before_request` kiểm same-origin nếu có header, từ chối fetch cross-site, giới hạn 60 POST/phút theo IP khi không ở chế độ test. | Thường là SSE `meta → text → done`. Lời chào, help, reset bằng chữ, một số nhánh chủ thể khác và lỗi dùng JSON. `sendMessage()` hỗ trợ cả hai. [API](app.py#L102) · [sendMessage](static/app.js#L104) |
| `GET /api/case` → `case_summary()` | Đọc phiên bằng ID trong cookie. | `summary_text`, hồ sơ, facts, trạng thái, lịch sử và kết quả. `restoreCase()` chạy trên `pageshow` và `downloadSummary()` tạo Blob tải TXT ở trình duyệt. [API](app.py#L356) · [Khôi phục và tải tóm tắt](static/app.js#L176) |
| `POST /api/reset` → `reset()` | Xóa dòng SQLite cho phiên hiện tại và xóa cookie session. | JSON `status=ok`. UI hủy request đang đợi, xóa thẻ và hiển thị tin mới. [API](app.py#L337) · [resetChat](static/app.js#L86) |
| `GET /api/status` và `GET /api/providers/status` | Đọc trạng thái backend, phạm vi, trạng thái model và thứ tự provider. | JSON phiên bản `7.0-simple`, model nếu sẵn sàng và chỉ dấu cấu hình provider. [Status](app.py#L343) · [Provider status](app.py#L397) |

**[VERIFIED-CODE]** Khuôn SSE chứa nhãn hiển thị của bốn trạng thái, `facts`, `reported_conditions`, `urgent`, `safety`, `followup`, `pending_question`, `conversation_intent` và `processing` trong `meta`. `text` mang phản hồi hoàn chỉnh. `done` mang danh sách kết quả với nhóm, nguồn và dấu hiệu hỗ trợ. Flask lưu phiên trước khi trả ba sự kiện đã ráp sẵn. Giao diện phân tích block `data:`, cập nhật thẻ dữ kiện, kết quả và trạng thái. Timeout phía trình duyệt là 10 giây. Hủy chờ phía browser có thể xảy ra sau khi server đã xử lý, nên UI hướng dẫn tải lại để xem lượt đã gửi. [Tạo SSE](app.py#L303) · [Đọc SSE và timeout](static/app.js#L104)

### Từ câu nhập tới một lượt trả lời

```mermaid
flowchart TD
    A["Ô nhập rồi POST /api/chat"] --> B["Kiểm JSON và phát hiện reset / greeting / help"]
    B -->|"lệnh ngắn"| Z["Trả JSON nhánh riêng"]
    B -->|"lượt triệu chứng"| C["Đọc phiên, tăng turn, tách các chủ thể"]
    C -->|"chỉ kể người khác"| O["Xét riêng mức ưu tiên rồi trả JSON"]
    C -->|"có lời kể của mình"| D["chat_intent, nhận diện bệnh tự báo, understand_turn"]
    D --> E["Ghép facts vào bản sao và xét an toàn sơ bộ"]
    E -->|"văn bản cần làm rõ và đủ điều kiện"| F["understand_automatic: LR phụ hoặc gợi ý provider"]
    E -->|"đã đủ hoặc nhánh hội thoại khác"| G["Chốt intent, profile, facts và bệnh tự báo"]
    F --> G
    G --> H{"Cảnh báo khẩn đang có hoặc đã ghi trong phiên?"}
    H -->|"có"| I["emergency_reply, bỏ xếp nhóm"]
    H -->|"chưa"| J{"Có dữ kiện để đối chiếu ở người lớn?"}
    J -->|"có"| K["assess_case: số đo ưu tiên → mẫu tri thức → đối chiếu có điều kiện"]
    J -->|"chưa"| M["Giải thích, gợi hỏi hoặc hướng dẫn theo phạm vi"]
    K --> M
    I --> P["Lưu phiên SQLite, tạo meta / text / done"]
    M --> P
    P --> R["Chrome hiển thị lời đáp, sidebar và nguồn"]
```

1. **[VERIFIED-CODE] Tách chủ thể và ý định.** `split_subject_reports()` chia lời kể của người chat và từng người khác, dùng hồ sơ tạm cho người khác để xét an toàn. Trường hợp chỉ kể người khác trả JSON sớm, không gán triệu chứng của họ vào facts cá nhân. Khi vừa kể về người khác vừa có dữ kiện của mình, cảnh báo cho người khác có thể được thêm vào trước phần phản hồi về mình. `chat_intent()` và `dialogue_move()` xử lý hỏi căn cứ, mô hình, mức chắc chắn, tự học, tóm tắt, chăm sóc, hỏi bài học và phản hồi ngắn. `reported_condition_updates()` theo dõi riêng tên bệnh người dùng khai, xét nghiệm hoặc tiền sử. [Tách chủ thể trong route](app.py#L169) · [Intent](chatbot.py#L162) · [Trạng thái bệnh tự báo](conversation.py#L19)
2. **[VERIFIED-CODE] Đọc dữ kiện rồi kiểm an toàn.** `understand_turn()` hiểu câu trả lời ngắn theo `pending_question`, rồi chạy từ điển mặc định. Backend thử facts trong bản sao phiên và gọi `assess_safety()` trước lúc cân nhắc lớp tự động. Lớp tự động được dùng có điều kiện, chẳng hạn lời kể còn đoạn chưa nhận ra hoặc chưa có mẫu tri thức khớp. Những lượt hỏi thông tin thuần thường đi qua nhánh giữ dữ kiện. Sau khi cập nhật facts chính, hệ thống xét lại an toàn và giữ cờ khẩn trước đó. [Điều kiện đầy đủ](app.py#L200) · [understand_turn](conversation.py#L114) · [understand_automatic](chatbot.py#L350)
3. **[VERIFIED-CODE] Đối chiếu và sinh phản hồi.** `assess_case()` xử lý ưu tiên số đo, tính mẫu tri thức, sau đó chỉ cân nhắc DDXPlus cho nhóm đầu phù hợp. Backend soạn câu trả lời theo mẫu. `next_question()` chọn tối đa một câu mỗi lượt, theo bệnh đang tự nghi ngờ, mẫu đã khớp, gợi ý nhận dạng, vùng than phiền hoặc chi tiết còn thiếu. Danh sách `asked_questions` và `facts` tránh hỏi lại các chi tiết đã ghi, ngân sách trong luồng thường giới hạn ba câu hỏi cho phiên. Nhánh khẩn xóa câu hỏi đang chờ. [Đối chiếu](chatbot.py#L106) · [Chọn câu hỏi](chatbot.py#L523) · [Kết xuất lời đáp](chatbot.py#L629)
4. **[VERIFIED-CODE] Lưu và hiển thị.** Mỗi lượt thường lưu cặp user–bot, giữ tối đa 60 tin tương đương 30 cặp, trong khi facts và profile vẫn được giữ riêng. Câu hỏi nhanh ở sidebar chỉ hiện cho `kind=differential`. Các nút nhanh đi qua cùng `sendMessage()`. Thẻ cho biết nhóm cần xem xét hoặc mức ưu tiên, và không hiển thị tỷ lệ bệnh cá nhân. [Lưu lịch sử](chatbot.py#L610) · [Thẻ kết quả](static/app.js#L65) · [Câu hỏi nhanh](static/app.js#L171)

<a id="audit-07"></a>

## 7. NLP & Symptom Representation

**[VERIFIED-CODE]** `normalize_text()` đưa về chữ thường, gộp khoảng trắng và tách dấu câu. `fold_text()` dùng Unicode NFD để so khớp bỏ dấu và đổi `đ` sang `d`. `fold_assertions()` quy về phủ định cho các biến thể như “hông”, “hổng”, “hok”, “hem”, “đâu có”. Từ điển có **62 mã** và **591 mục từ thô** trước khi gộp các biến thể trùng sau bỏ dấu. Ví dụ “đi tiểu hoài” → `frequent_urination`, “nhức đầu” → `headache`, “đau thắt lưng” → `back_pain`. Bản câu gốc ở lịch sử khác với khóa so khớp. [Từ điển và chuẩn hóa](nlp.py#L27) · [Gộp pattern](nlp.py#L591)

**[VERIFIED-CODE]** `assertion_clauses()` tách dấu câu, từ nối, tình huống tương phản và một số giả định. Nó giữ phủ định xuyên qua danh sách nối bằng “và” cho tới khi có tín hiệu chuyển. `extract_symptoms_with_context()` ưu tiên cụm dài, xử lý một số vùng chồng nhau như ho/ho ra máu và sốt/sốt cao, lấy mệnh đề sau cùng cho mỗi mã. Nó bỏ các mẫu trích dẫn, câu hỏi thuần và trường hợp chủ thể khác theo điều kiện. Bộ dò cách diễn đạt chưa nhận ra dùng từ trong câu hiện tại có giữ dấu, xếp tối đa tám ứng viên và có thể hỏi xác nhận. Code hỗ trợ từ đồng nghĩa và một số viết tắt qua danh mục, từ khóa và chính tả của trình duyệt. Cơ chế sửa lỗi chính tả tổng quát chưa được thấy trong backend. [Cắt mệnh đề và trích xuất](nlp.py#L600) · [Tìm ứng viên](nlp.py#L572)

| Trạng thái trong phiên | Tạo và lưu | Đưa vào vector DDXPlus |
|---|---|---|
| `present` | Dấu hiệu được kể là đang có, kèm mức độ và lượt ghi. | Giá trị `1` nếu mã nằm trong ánh xạ. |
| `absent` | Có phát biểu phủ định hoặc trả lời “không” đúng câu đang hỏi. | Không sinh cột âm riêng, cột đã học nhận 0 ở lần biến đổi. |
| `resolved` | Dấu hiệu được nói đã hết, đã khỏi hoặc trả lời xác nhận đã hết. | Không đưa vào tập hiện có. |
| `unknown` | Người dùng nói chưa rõ, cách diễn đạt còn mơ hồ hoặc một số lời kể quá khứ không xác nhận hiện trạng. | Không đưa vào tập hiện có. |
| Chưa được hỏi hoặc chưa nhắc | Chưa có khóa trong `facts`, có thể dùng để chọn câu hỏi. | Không đưa vào tập hiện có. |

**[VERIFIED-CODE] [INFERENCE]** `merge_facts()` giữ một trạng thái chuẩn mỗi mã và sinh bốn danh sách hiển thị. `0` trong mô hình có thể là phủ định, đã hết, chưa rõ, chưa kể hoặc đặc trưng nguồn không xuất hiện trong câu tiếng Việt. Phiên phân biệt được các trường hợp này, nhưng mô hình DDXPlus dùng cùng biểu diễn thưa cho chúng. BernoulliNB có tính đến đặc trưng bằng 0 khi xếp hạng, nên thiếu dữ kiện có thể làm điểm của mô hình lệch. [Gộp trạng thái](conversation.py#L157) · [Vector suy luận](diagnosis.py#L61)

**[VERIFIED-CODE]** `update_profile()` nhận tuổi và giới khi có mẫu cụ thể, thêm có thai, thời gian, ảnh hưởng sinh hoạt, một số đặc điểm đau đầu và đau bụng. Từ ngữ chỉ mức độ tạo hệ số cho dấu hiệu trong ngữ cảnh nhỏ. `measured_temperature()` đọc một số cách ghi °C, giữ dấu phẩy/chấm thập phân, bỏ phần giả định, dùng số cuối phù hợp và giữ lời đo lại dù giá trị giống trước. Câu “đỡ chút” hoặc “vẫn vậy” đi qua nhánh hội thoại và không tự đặt một triệu chứng cụ thể thành đã hết. Hệ thống hỏi lại khi thiếu căn cứ để gán. [Hồ sơ theo lượt](chatbot.py#L409) · [Nhiệt độ](nlp.py#L524) · [Tiến triển](chatbot.py#L316)

<a id="audit-08"></a>

## 8. Rules & Knowledge Base

| Tầng | Điều kiện và vai trò | Nguồn |
|---|---|---|
| Khẩn trong `assess_safety()` | Khó thở có hệ số mức độ từ 1,15, đau ngực cùng khó thở hoặc vã mồ hôi, ho ra máu, một số biểu đạt nguy cơ tự hại, đau dữ dội đột ngột, sưng vùng đường thở đột ngột, dấu hiệu thần kinh/ý thức, dấu xuất huyết hoặc ngất. Dựa trên facts đang có và mệnh đề hiện tại. | [Luật và mẫu phản hồi](safety.py#L6) |
| Giữ ưu tiên trong phiên | Với người đang chat, cờ khẩn đã ghi được hợp lại với tín hiệu từ chuẩn hóa trước và sau. Nhánh khẩn trả lời ưu tiên và gửi danh sách kết quả trống. Với người khác, tách hồ sơ tạm theo chủ thể. | [Giữ cờ và rẽ nhánh](app.py#L248) |
| Ưu tiên `same_day` | Số đo từ 40,6 °C đi vào nhánh có nguồn MedlinePlus. Tri thức còn có các mẫu ưu tiên về sốt kèm ban, khó thở, tiêu hóa có dấu hiệu xuất huyết và tiết niệu. Mẫu tiểu buốt/tiểu nhiều xét thêm tuổi, giới, thai kỳ và vị trí theo `priority_profile`. Đây là các điều kiện triển khai trong code. | [Số đo](chatbot.py#L106) · [Nguồn của nhánh nhiệt độ](chatbot.py#L756) · [Mẫu tri thức](knowledge_base/patient_guidance.json) |
| Đối chiếu thường | `contextual_assessment()` kiểm `required`, `any`, `exclude`, `profile_any`, rồi xếp theo ưu tiên, độ đầy đủ, số dấu hiệu, ID. Nhóm thứ hai chỉ được giữ nếu thuộc nhóm khác và có bằng chứng lõi bổ sung. Tên bệnh tự báo đang hoạt động có thể loại đối chiếu lặp tên trừ mẫu ưu tiên. | [Khớp và xếp mẫu](chatbot.py#L51) · [Loại theo bệnh tự báo](chatbot.py#L115) |

**[VERIFIED-DATA] [VERIFIED-CODE]** `patient_guidance.json` ghi rà nguồn ngày **31/10/2026**, phạm vi thông tin giáo dục người trưởng thành và `source_checked_not_clinician_validated`. Có 10 chủ đề, 11 định nghĩa bệnh tự báo, 14 mẫu nhận định và hai hướng hỏi cho đầu và bụng. Các mẫu thường bao gồm cúm, cảm lạnh, họng, phế quản, trào ngược, đau nửa đầu, dị ứng da/mũi, tiết niệu và tiêu hóa. Nội dung được so theo mã facts hoặc alias chủ đề, với liên kết NHS và CDC ở các mẫu liên quan. MedlinePlus có ở nhánh nhiệt độ và có thể bổ sung bốn liên kết đã lập trong metadata MedQuAD. Không thấy lịch cập nhật tự động cho bộ tri thức. [Tri thức và metadata](knowledge_base/patient_guidance.json) · [Liên kết MedQuAD](knowledge_base.py#L7) · [Trả lời theo chủ đề](chatbot.py#L616)

**[VERIFIED-CODE]** `rules_vie.py` có **52 luật** và `rule_sources.json` có **33 mục nguồn** dùng bởi `engine.py`. Phép so sánh baseline gọi engine này để tính điểm theo `if_all/if_any/if_none`, mức độ và ngưỡng. Trường `sourced_rules=33` trong status đếm mục nguồn của lớp cũ, còn số mẫu đang tham gia chat là 14. Dự án dùng tri thức tĩnh theo mẫu và tra URL. Nội dung gợi ý từ LLM phải qua JSON và xác nhận. Backend tạo câu trả lời và gắn nguồn từ code. [Engine luật cũ](engine.py#L55) · [Danh mục nguồn](knowledge_base/rule_sources.json) · [Metadata status](knowledge_base.py#L39) · [Sử dụng đề xuất](chatbot.py#L393)

<a id="audit-09"></a>

## 9. Dataset Inventory

### Nguồn, kiểm tra tệp và chất lượng có thể quan sát

| Bộ | Nguồn và bản trên đĩa | Kết quả kiểm tra cục bộ |
|---|---|---|
| **DDXPlus English v2** | DOI `10.6084/m9.figshare.22687585.v2`, `data/raw/ddxplus-v2.zip`. Ca được mô phỏng từ tri thức y khoa theo metadata và bài báo được dẫn trong hồ sơ. | SHA-256 của ZIP đúng manifest. Ba ZIP con và hai JSON có MD5 trùng 5/5 mục Figshare đã lưu. Đọc đủ 1.292.579 hàng, sáu cột CSV, 49 tên bệnh trong từ điển, 223 định nghĩa bằng chứng. |
| **UCI Early Stage Diabetes Risk Prediction** | DOI `10.24432/C5VG8H`, bảng hỏi bệnh nhân Sylhet Diabetes Hospital tại Bangladesh theo mô tả UCI lưu trong hồ sơ. `data/raw/early_diabetes/diabetes_data_upload.csv`. | Kiểm đủ 520/520 hàng giống ZIP chính thức đã lưu sau đọc CSV, có khác byte do định dạng. Tuổi 16–90, 320 `Positive` và 200 `Negative`. 251 nhóm đầu vào, 269 dòng lặp và 0 nhóm có nhãn mâu thuẫn. |
| **UCI Acute Inflammations** | DOI `10.24432/C5V59S`. `data/raw/acute_inflammations/diagnosis.data` và `diagnosis.names`. Tệp mô tả gốc nói đây là ca tiềm năng do chuyên gia tạo cho kiểm tra hệ chuyên gia. | Đọc đủ 120/120 dòng khớp ZIP UCI đã lưu sau chuẩn hóa mã hóa và khoảng trắng. `diagnosis.names` trùng byte. 99 nhóm đầu vào, 21 dòng lặp, 0 nhóm có nhãn mâu thuẫn. Cặp nhãn `(0,0)/(1,0)/(0,1)/(1,1)` lần lượt 30/40/31/19. |

**[VERIFIED-DATA]** Các tệp bảng gốc không có ô rỗng hoặc ký hiệu `?` trong lượt kiểm tra này. Sáu cột DDXPlus không có trường CSV trống trong ba tập đã đọc. Kết quả này nói về trường được lưu, còn dấu hiệu không xuất hiện trong danh sách `EVIDENCES` vẫn là một trường hợp khác. Các loader báo lỗi với schema hoặc giá trị ngoài miền, không điền dữ liệu khuyết. Hai bộ UCI có SHA-256 nằm trong miền chấp nhận của manifest và được so với ZIP đã lưu. [Manifest và hash](data/datasets.json) · [Kiểm nguồn đã lưu](artifacts/bao-ve-20261204/source-verification.json) · [ZIP UCI 529](artifacts/bao-ve-20261204/uci-529-official.zip) · [ZIP UCI 184](artifacts/bao-ve-20261204/uci-184-official.zip) · [Mã đọc](diagnosis_data.py#L214)

**[VERIFIED-DATA] [UNKNOWN]** Manifest ghi CC-BY-4.0 cho cả ba nguồn. Hai trang cấp phép UCI và các URL tải trực tiếp được lưu trong tài liệu nguồn. Riêng metadata Figshare v2 lưu cục bộ có `license.name`, `value`, `url` là null. Do đó đây là giấy phép được ghi trong manifest đối với DDXPlus, còn bản metadata đã lưu chưa xác nhận độc lập dòng cấp phép đó. [Điều khoản và nơi tải đã ghi](docs/TAI_DU_LIEU_VA_TU_TRAIN.md#1-tệp-cần-có-để-chạy-ngay) · [Metadata Figshare v2](artifacts/bao-ve-20261204/ddx-figshare-v2.json)

### Đặc trưng, nhãn và số mẫu theo pipeline

**[VERIFIED-DATA] [VERIFIED-CODE] DDXPlus.** Các CSV có `AGE`, `DIFFERENTIAL_DIAGNOSIS`, `SEX`, `PATHOLOGY`, `EVIDENCES`, `INITIAL_EVIDENCE`. Có **208 bằng chứng B** nhị phân, **10 C** phân loại và **5 M** nhiều giá trị theo JSON. Mục tiêu học là `PATHOLOGY`. Tuổi/giới chỉ dùng lọc và tạo nhóm. `DIFFERENTIAL_DIAGNOSIS` không làm nhãn bổ sung hoặc đặc trưng. `INITIAL_EVIDENCE` chỉ được ưu tiên khi lập góc nhìn ít dấu hiệu nếu đã ánh xạ. `read_ddxplus()` bỏ người dưới 18 và giữ nhãn có ≥20 ca người lớn trong train. Trong bản này 47 nhãn có ca người lớn, thiếu Bronchiolitis và Croup so với 49 tên nguồn. [Loader](diagnosis_data.py#L105) · [Kiểm kê DDx](artifacts/bao-ve-20261204/data-and-app-audit.json)

| Tập DDXPlus | Tổng nguồn | Từ 18 tuổi | Trước bỏ nhóm lặp trong mẫu | Nhóm lặp đã bỏ | Ca giữ lại |
|---|---:|---:|---:|---:|---:|
| Train | 1.025.602 | 837.465 | 18.800 | 30 | 18.770 |
| Validation | 132.448 | 108.372 | 4.673 | 12 | 4.661 |
| Test | 134.529 | 109.938 | 4.671 | 15 | 4.656 |

Reservoir sampling có seed 42, 43, 44 theo thứ tự tập và trần 400/100/100 cho mỗi nhãn. Sau lấy mẫu, hash nhóm gồm tuổi, giới, bộ token thô sắp xếp. Tập nhóm dùng chung, xét train trước rồi validation và test. Phân phối giữ lại theo lớp nằm trong khoảng **388–400 / 73–100 / 71–100** qua ba tập. Ba nhãn demo đều có **400/100/100**. File JSON gốc giữ số ca người lớn và số mẫu cho từng nhãn, kể cả các nhãn hiếm trong validation/test. Nhóm theo biểu hiện thay cho ID người bệnh. [Quy tắc lấy mẫu và loại trùng](diagnosis_data.py#L146) · [Phân phối từng nhãn trong audit.sampling.splits](artifacts/bao-ve-20261204/experiments.json)

`ddx_features()` chuyển danh sách token bằng `ast.literal_eval`. Token mã hóa giá trị C/M có dạng `mã_@_giá_trị`, giá trị mặc định bị bỏ và mỗi token hiện diện thành cột 1. **46 token/giá trị** được ánh xạ về **27 mã triệu chứng** tiếng Việt. Token còn lại thành `evidence:<token>`, token ánh xạ thành `symptom:<code>`. Có ba biểu diễn. `features` gồm toàn bộ đặc trưng được chuyển từ nguồn. `dialogue` giữ các token đã quy về mã tiếng Việt. `partial` lấy tối đa ba mã từ `dialogue`, ưu tiên triệu chứng mở đầu và tiếp theo theo hash cố định. Kiểm kê đã lưu có 453 khóa ở train, 444 ở validation và 445 ở test khi đếm theo tập. Từ vựng pipeline được học bằng tập train, các token chưa gặp bị bỏ khi transform. [Ánh xạ](data/ddxplus_vi.json) · [Khai triển token](diagnosis_data.py#L121) · [Kiểm kê kích thước](artifacts/bao-ve-20261204/data-and-app-audit.json)

**[VERIFIED-DATA] [VERIFIED-CODE] Early Diabetes.** 16 trường đầu vào gồm tuổi, giới, 14 cờ `yes/no` (tiểu nhiều, khát nhiều, sụt cân, yếu, đói nhiều, nấm sinh dục, nhìn mờ, ngứa, dễ cáu, chậm lành, liệt một phần, cứng cơ, rụng tóc, béo phì). Nhãn `class` được chuẩn hóa về `positive/negative`. Tuổi thành chuỗi chỉ báo `age_at_least_k` từ 0 tới tuổi quan sát, giới và cờ dùng giá trị chuỗi. Nhóm gồm tuổi, giới và 14 dấu hiệu. Giữ 520 dòng, dùng nhóm khi chia fold. [Loader Early Diabetes](diagnosis_data.py#L267) · [Danh mục nguồn](data/datasets.json)

**[VERIFIED-DATA] [VERIFIED-CODE] Acute.** Sáu đầu vào gồm nhiệt độ và năm trường có/không về buồn nôn, đau thắt lưng, mót tiểu, đau khi tiểu và biểu hiện niệu đạo. Nhiệt độ nguồn từ 35,5 đến 41,5 °C. Pipeline đổi dấu phẩy, nhân 10 và làm tròn, tạo `temperature_tenths_at_least_k` từ 350 đến giá trị đo, miền hợp lệ 350–420. Hai cột đích thành cặp `(bladder_inflammation, nephritis)` có thể cùng 1. Nhóm dựa trên nhiệt độ và năm cờ đã chuẩn hóa. Giữ 120 dòng. [Từ điển trường chính thức](data/raw/acute_inflammations/diagnosis.names) · [Loader Acute](diagnosis_data.py#L244)

<a id="audit-10"></a>

## 10. Training Pipeline

**[VERIFIED-CODE]** `train.py --train-diagnosis` đi tới `diagnosis_training.run_study()`. Tham số `--train-all` chạy thêm phần mở rộng sau ma trận. `load_dataset()` kiểm SHA-256 theo manifest khi có giá trị ghim rồi kiểm schema. Loader tạo dictionary bằng luật mã hóa cố định cho DDXPlus và UCI. `DictVectorizer(dtype=float32)` học danh mục cột trong `fit` trên phần train của từng lượt rồi chuyển dữ liệu qua pipeline. Giá trị danh mục UCI thành cột `tên=giá_trị`. Chưa thấy bộ imputation, `OneHotEncoder` riêng hoặc scaler trong pipeline của ma trận. Mỗi lần fit dùng estimator clone mới. Acute bọc `MultiOutputClassifier` với estimator riêng cho mỗi đầu ra. [CLI](train.py#L98) · [Kiểm hash](diagnosis_data.py#L294) · [Tạo pipeline và chọn tham số](diagnosis_training.py#L102)

```mermaid
flowchart TD
    X["Manifest, schema và SHA-256 nguồn"] --> D["DDXPlus: official train / validation / test"]
    X --> E["Early Diabetes: nhóm đầu vào, 5 outer folds"]
    X --> A["Acute: nhóm đầu vào, 5 outer folds, 2 nhãn"]
    D --> DA["Lọc người lớn, lấy mẫu, bỏ nhóm lặp và thêm góc nhìn trong train"]
    DA --> DF["Fit 7 họ × 2 cấu hình và chọn bằng validation đủ trường"]
    DF --> DT["Đánh giá official test và kiểm điều kiện bật nhãn"]
    E --> EA["Fit 7 họ × 2 cấu hình trên mỗi inner split của Early Diabetes"]
    EA --> ET["Chấm OOF và chọn bằng validation, rồi lưu ExtraTrees"]
    A --> AA["Fit 7 họ × 2 cấu hình trên mỗi inner split của Acute"]
    AA --> AT["Chấm OOF và chọn bằng validation, rồi lưu Logistic Regression"]
    DT --> P["Lưu ba checkpoint riêng và ma trận CSV / JSON"]
    ET --> P
    AT --> P
```

**[VERIFIED-CODE] [VERIFIED-LOG] DDXPlus.** `inputs(augment=True)` thêm `partial` và `dialogue` nếu khác góc nhìn đã có của cùng ca train. Có **40.850 lượt biểu diễn** từ 18.770 ca train độc lập. Mỗi biến thể fit train, chọn theo Macro-F1 validation ở đầu vào `features`, rồi chọn họ điểm cao nhất. `partial_validation_macro_f1` được ghi bổ sung. Test được báo cáo sau khi chọn họ. Nhãn được phép hiển thị qua thêm bước kiểm trên test, trình bày riêng ở mục 12. [inputs](diagnosis_training.py#L60) · [run_ddx](diagnosis_training.py#L242)

**[VERIFIED-CODE] [VERIFIED-LOG] UCI.** Outer `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` chia theo nhóm đặc trưng giống nhau và tầng nhãn. Inner chạy bộ chia bốn fold với seed `42 + index`, lấy **lượt chia đầu tiên** mà cả hai phần còn đủ nhãn, sau đó so hai cấu hình trên đúng validation đó. Với mỗi họ, refit cấu hình thắng trên toàn bộ outer train rồi chấm outer test. Gộp dự đoán ngoài fold để tính cột test và lấy trung bình năm điểm inner validation để chọn họ. Fit checkpoint cuối trên toàn bộ bộ UCI sau khi chọn lại tham số trong phép chia inner của toàn bộ bộ. Với ExtraTrees, năm fold có 312 train / 104 validation / 104 test. Acute có 72/24/24 ở bốn fold theo checkpoint đã chọn, fold cuối 71/25/24. [Chia nhóm và inner validation](diagnosis_training.py#L131) · [run_grouped](diagnosis_training.py#L285) · [Kết quả từng fold](artifacts/bao-ve-20261204/experiments.json)

| Họ mô hình | Lớp và tham số quan trọng | Hai cấu hình thử |
|---|---|---|
| Logistic Regression | `LogisticRegression`, `max_iter=300`, seed 42 | `C=0.5, 2.0` |
| Bernoulli Naive Bayes | `BernoulliNB` | `alpha=0.5, 1.0` |
| Linear SVM | `LinearSVC`, `dual=auto`, `max_iter=4000`, seed 42 | `C=0.1, 1.0` |
| Random Forest | `RandomForestClassifier`, 80 cây, tối thiểu hai mẫu/lá, hai jobs, seed 42 | `max_depth=14, 26` |
| MLP | `MLPClassifier`, 110 vòng tối đa, batch 128, `tol=0.001`, `n_iter_no_change=10`, seed 42 | `hidden_layer_sizes=(48,24), (64,32)` |
| ExtraTrees | `ExtraTreesClassifier`, 80 cây, tối thiểu hai mẫu/lá, hai jobs, seed 42 | `max_depth=14, 26` |
| Decision Tree | `DecisionTreeClassifier`, tối thiểu ba mẫu/lá, seed 42 | `max_depth=12, 24` |

**[VERIFIED-LOG]** Lượt chính chạy từ **17:07:34 tới 17:08:49 ngày 04/12**, thời gian **74,565 giây**. Code/hyperparameter, ma trận nhầm lẫn, lỗi, cờ cảnh báo và định danh nhóm đã có trong JSON. MLP có cảnh báo chạm 110 vòng ở một số lượt UCI và giảm batch khi vượt kích thước tập nhỏ ở Acute. `fit_seconds` là thời gian tổng fit trong hàng thí nghiệm theo giao thức tương ứng. Với DDXPlus là hai trial. Với UCI cộng các trial và các fit outer, ngoài lượt fit checkpoint cuối. [Cấu hình](diagnosis_training.py#L39) · [Log](artifacts/bao-ve-20261204/train.log) · [Thông số và cảnh báo](artifacts/bao-ve-20261204/experiments.json)

<a id="audit-11"></a>

## 11. Experiment Matrix — 3 × 7 = 21

**[VERIFIED-LOG]** CSV dưới đây đối chiếu được với JSON gốc theo từng cột. Dòng 1 là header. Điểm làm tròn chín chữ số, thời gian fit bảy chữ số. `—` tương ứng ô trống, tức metric chưa được định nghĩa cho giao thức đó. Hai cột test UCI là phép đo ngoài fold. Cột test DDXPlus dùng mẫu test chính thức đã mô tả. [CSV](artifacts/bao-ve-20261204/experiments.csv) · [JSON](artifacts/bao-ve-20261204/experiments.json) · [Mã xuất cột](diagnosis_training.py#L398)

| Dòng CSV | dataset | model | validation_macro_f1 | test_accuracy | test_macro_f1 | test_top_3 | partial_test_macro_f1 | fit_seconds | selected |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 2 | early_diabetes | logistic_regression | 0.875572464 | 0.857692308 | 0.849687500 | — | — | 0.5219516 | False |
| 3 | early_diabetes | bernoulli_nb | 0.859525067 | 0.794230769 | 0.784032201 | — | — | 0.3014936 | False |
| 4 | early_diabetes | linear_svm | 0.870979426 | 0.842307692 | 0.832471594 | — | — | 0.3287054 | False |
| 5 | early_diabetes | random_forest | 0.920047328 | 0.905769231 | 0.900184510 | — | — | 1.6745923 | False |
| 6 | early_diabetes | mlp | 0.920576642 | 0.867307692 | 0.858606000 | — | — | 3.2948908 | False |
| 7 | early_diabetes | extra_trees | 0.932965989 | 0.901923077 | 0.895057991 | — | — | 1.4104799 | True |
| 8 | early_diabetes | decision_tree | 0.861044069 | 0.880769231 | 0.876741448 | — | — | 0.3284516 | False |
| 9 | acute_inflammations | logistic_regression | 1.000000000 | 1.000000000 | 1.000000000 | — | — | 0.2309097 | True |
| 10 | acute_inflammations | bernoulli_nb | 0.772036159 | 0.608333333 | 0.770903010 | — | — | 0.0828663 | False |
| 11 | acute_inflammations | linear_svm | 1.000000000 | 1.000000000 | 1.000000000 | — | — | 0.1018887 | False |
| 12 | acute_inflammations | random_forest | 0.983625731 | 0.983333333 | 0.989795918 | — | — | 2.5828244 | False |
| 13 | acute_inflammations | mlp | 1.000000000 | 0.991666667 | 0.995726496 | — | — | 1.5509568 | False |
| 14 | acute_inflammations | extra_trees | 0.988888889 | 1.000000000 | 1.000000000 | — | — | 2.0546641 | False |
| 15 | acute_inflammations | decision_tree | 0.990736842 | 1.000000000 | 1.000000000 | — | — | 0.0832210 | False |
| 16 | ddxplus | logistic_regression | 0.995521621 | 0.995060137 | 0.995071617 | 0.999785223 | 0.553581242 | 6.9003850 | False |
| 17 | ddxplus | bernoulli_nb | 0.996375914 | 0.995274914 | 0.995287725 | 1.000000000 | 0.319913575 | 0.8300892 | True |
| 18 | ddxplus | linear_svm | 0.995521126 | 0.994415808 | 0.994406899 | 0.999570447 | 0.547042129 | 4.2206980 | False |
| 19 | ddxplus | random_forest | 0.993384537 | 0.993127148 | 0.993123574 | 0.999785223 | 0.478802855 | 3.0586993 | False |
| 20 | ddxplus | mlp | 0.995314846 | 0.994415808 | 0.994447244 | 1.000000000 | 0.553563456 | 17.9006806 | False |
| 21 | ddxplus | extra_trees | 0.993177514 | 0.992697595 | 0.992717494 | 0.999785223 | 0.493980849 | 3.2039497 | False |
| 22 | ddxplus | decision_tree | 0.933028055 | 0.929123711 | 0.935850056 | 0.958333333 | 0.530902604 | 1.1753374 | False |

**[VERIFIED-CODE] [VERIFIED-LOG]** `max(..., key=validation_macro_f1)` dùng cấu hình/họ có điểm lớn nhất. Hòa thì mục gặp trước đứng đầu. Early Diabetes chọn ExtraTrees theo **0,932965989** validation, trong khi Random Forest cao hơn ở OOF test **0,900184510** so với **0,895057991**. Acute hòa ở validation **1,0** giữa Logistic Regression, Linear SVM và MLP. Logistic Regression đứng đầu thứ tự khai báo. DDXPlus chọn BernoulliNB **0,996375914** ở validation đủ đặc trưng. Logistic Regression và MLP đạt điểm cao hơn khi chỉ có ít dấu hiệu nhưng đây là chế độ đánh giá khác. [Thứ tự họ](diagnosis_training.py#L39) · [Tie-break DDXPlus](diagnosis_training.py#L256) · [Tie-break UCI](diagnosis_training.py#L313)

Đối chiếu thêm `artifacts/experiments.csv` ở thư mục gốc. Điểm và cờ chọn khớp giữa hai bản ở cả 21 dòng, còn thời gian fit khác ở 21/21 dòng. Bảng trong chương này dùng lần lưu ngày 04/12/2026. Các chênh lệch giữa bản chép prompt và file máy sinh nằm ở mục 19. [CSV đang ở thư mục mặc định](artifacts/experiments.csv) · [Các chênh lệch](#audit-19)

<a id="audit-12"></a>

## 12. Selected Models & Runtime Integration

### Trạng thái của từng checkpoint

| Bộ và mô hình | Train và lưu | Load, gọi và bằng chứng kiểm thử |
|---|---|---|
| Early Diabetes · **ExtraTrees** | `DictVectorizer(float32) → ExtraTreesClassifier`, 80 cây, độ sâu 14. Validation **0,932965989**, OOF Accuracy **0,901923077**, OOF Macro-F1 **0,895057991**, độ lệch chuẩn F1 giữa các fold **0,0549**. OOF có 51 dòng sai. Checkpoint được fit lại từ 520 dòng. | Có `artifacts/early_diabetes_best.joblib` và bản cùng SHA-256 ở hồ sơ 04/12. **[NOT-FOUND]** Call site Flask cho mô hình này và kiểm thử suy luận với schema từ một phiên chat. Biên bản browser từ UCI kiểm NLP, facts và giao diện. |
| Acute · **Logistic Regression** | `DictVectorizer(float32) → MultiOutputClassifier(LogisticRegression)`, `C=0.5` ở tệp cuối. Validation, OOF exact match và OOF Macro-F1 đều **1,0**, 0 dòng sai trên 120 dự đoán OOF. Logistic Regression thắng theo thứ tự khi hòa validation. Checkpoint fit từ 120 dòng sau khi đánh giá. | Có `artifacts/acute_inflammations_best.joblib` và bản cùng SHA-256 ở hồ sơ 04/12. **[NOT-FOUND]** Call site Flask cho hai đầu ra này và kiểm thử suy luận từ hội thoại. Nhánh số đo cao là luật, kể cả khi nhiệt độ được chọn từ UCI. |
| DDXPlus · **Bernoulli Naive Bayes** | `DictVectorizer(float32) → BernoulliNB(alpha=0.5)`, fit train có các góc nhìn của 18.770 ca. Validation **0,996375914**, test Accuracy **0,995274914**, Macro-F1 test **0,995287725** và Top-3 **1,0** với đủ đặc trưng. Lưu pipeline, mã triệu chứng, policy, nguồn và metadata. | `diagnosis.local_model()` nạp `artifacts/ddxplus_best.joblib`, rồi `assess_with_model()` dự đoán khi `assess_case()` gọi. Biên bản Chrome và các phép chiếu dấu hiệu có bằng chứng suy luận. `DIAGNOSIS_MODEL=disabled` tắt lớp này. |

**[VERIFIED-LOG]** Hai bộ UCI lưu kết quả của từng lần chấm ngoài fold. Random Forest đứng đầu test Macro-F1 tại Early Diabetes, còn ExtraTrees đứng đầu validation. Acute có nhiều họ cùng đạt đúng 120/120. BernoulliNB đứng đầu test Macro-F1 đủ đặc trưng ở DDXPlus. Kết quả ít biểu hiện thuộc chế độ đánh giá riêng. [Tham số và ma trận nhầm lẫn](artifacts/bao-ve-20261204/experiments.json) · [Loader và điều kiện](diagnosis.py#L35) · [Call site chat](chatbot.py#L106)

### Schema, thứ tự cột và nguồn gốc tệp

**[VERIFIED-CODE] [VERIFIED-DATA]** Thứ tự cột được lưu trong `DictVectorizer` đã fit cùng estimator, với sắp xếp mặc định `sort=True`. Không có file encoder cần nạp tách ngoài checkpoint ma trận. Suy từ schema và miền giá trị đã quan sát, checkpoint fit toàn bộ Early Diabetes có **121 cột khả dĩ** gồm 91 ngưỡng tuổi, hai cột giới và 28 cột cờ. Acute có **76 cột khả dĩ** gồm 66 ngưỡng nhiệt độ và 10 cột cờ. Đây là kích thước suy từ đầu vào của lượt fit cuối. Nhãn Early Diabetes là `negative/positive`. Acute giữ hai vị trí cố định `bladder_inflammation` rồi `nephritis`, mỗi vị trí là 0 hoặc 1. DDXPlus có 47 nhãn `PATHOLOGY` và 453 khóa train theo kiểm kê, cùng từ vựng nằm trong bundle. Kiểm toán dùng mã tạo pipeline, thống kê và báo cáo cũ để xác minh schema, thay vì giải tuần tự hóa tệp joblib trong phiên này. [Mã encoders](diagnosis_data.py#L214) · [Cách đóng pipeline](diagnosis_training.py#L102) · [Kích thước kiểm kê](artifacts/bao-ve-20261204/data-and-app-audit.json)

| Tệp dưới `artifacts/` | SHA-256 trong lần kiểm toán | Đối chiếu hồ sơ `bao-ve-20261204` |
|---|---|---|
| `early_diabetes_best.joblib` | `a161d8dad082c618cf4e0180fca89ee4d3fcd7f2c5d6c83f94320574b338a7a9` | Trùng byte. |
| `acute_inflammations_best.joblib` | `e5e6453bc0fd76b238d5f2df597571aa48d9045bd1b88b18390fafb3c861efad` | Trùng byte. |
| `ddxplus_best.joblib` | `325d6c144f92c565768afecc48f2a911d343c76b02c7209001bb036c4093310c` | Bản hồ sơ có SHA `aee30aeebd90e81c086db10ebb9af5134cb4503d3d2ec67c6eef91ca4d817a01`. Báo cáo đối chiếu cũ ghi trùng `run_id`, lớp, thống kê học và chính sách. |

**[VERIFIED-ARTIFACT]** Bản Chrome hồi quy gần nhất dùng checkpoint cùng SHA với bản hồ sơ 04/12. Route Flask mặc định trỏ bản ở thư mục `artifacts/`. Hash tệp hiện có được đo lại và so với báo cáo cũ. Sự tương đương nội dung của hai bundle DDXPlus dựa trên kết quả đối chiếu đã lưu, không suy từ sự trùng byte. `run_id` được tạo từ hash đầu vào, họ thắng và seed nên có thể trùng giữa hai lượt, không đại diện cho mã phiên chạy duy nhất. Mã loader kiểm task, bộ dữ liệu và tập nhãn policy sau khi nạp. Nguồn mô hình đáng tin được nhận diện bằng hồ sơ và SHA, còn loader không tự đối chiếu SHA trước khi nạp. [Báo cáo trọng số và policy](artifacts/hoi-thoai-nhap-vai-20261205/data-model-audit.json) · [Bản DDXPlus mặc định](artifacts/ddxplus_best.joblib) · [Bản hồ sơ](artifacts/bao-ve-20261204/ddxplus_best.joblib) · [Tạo run_id](diagnosis_training.py#L383)

### Nạp và sử dụng trong một lượt chat

```mermaid
flowchart TD
    START["Chạy app.py trực tiếp hoặc GET status hoặc call site chat"] --> CONFIG{"DIAGNOSIS_MODEL là disabled?"}
    CONFIG -->|"có"| FALL["Lớp tri thức xử lý phản hồi"]
    CONFIG -->|"chưa"| LOAD["Nạp joblib DDXPlus, cache theo đường dẫn và mtime"]
    LOAD --> VALID{"Bundle hợp lệ và policy còn nhãn?"}
    VALID -->|"chưa"| FALL
    VALID -->|"có"| USE{"Đang xử lý một lượt chat đủ điều kiện?"}
    USE -->|"khởi tạo hoặc status"| READY["Nạp sẵn pipeline hoặc trả metadata"]
    USE -->|"lượt chat"| INPUT["Lấy giao của confirmed_symptoms và mã ánh xạ"]
    INPUT --> SIZE{"Từ hai dấu hiệu trở lên?"}
    SIZE -->|"chưa"| FALL
    SIZE -->|"có"| PRED["Dictionary symptom:code=1 → DictVectorizer → BernoulliNB"]
    PRED --> GATE{"Top 1 được bật, có dấu hiệu mấu chốt và đủ margin?"}
    GATE -->|"chưa"| FALL
    GATE -->|"có"| KB{"Cùng mã với nhóm chính từ tri thức?"}
    KB -->|"chưa"| FALL
    KB -->|"có"| SHOW["Gắn nguồn DDXPlus và cờ model_agreement"]
```

**[VERIFIED-CODE]** `assess_case()` chỉ gọi xếp hạng khi đã có mẫu tri thức chính không ưu tiên, mã thuộc danh sách ứng viên và còn trong phạm vi người lớn. `rank_scores()` sắp thứ hạng bằng `predict_proba` hoặc `decision_function` nếu estimator không hỗ trợ xác suất. BernoulliNB dùng `predict_proba`. Kết quả hiển thị dựa vào top-1 của toàn không gian 47 nhãn, cổng nhãn, ít nhất hai dấu hiệu đã ánh xạ, dấu hiệu mấu chốt và chênh lệch top-1–top-2. Các mã khả dĩ là `influenza`, `bronchitis`, `pharyngitis`, `gerd` trong source. Policy được lưu bật **Influenza, Bronchitis, GERD**, còn Viral pharyngitis chưa có policy bật trong báo cáo. [Bảng ánh xạ nhãn và dấu hiệu mấu chốt](diagnosis.py#L11) · [Kết quả policy](artifacts/bao-ve-20261204/experiments.json)

**[VERIFIED-LOG] [VERIFIED-CODE]** Policy thử các mức margin 0 và phân vị trên `dialogue` validation. Cần ≥20 lượt được chọn ở khoảng chính xác ≥0,75 trong validation. Test dùng thêm điều kiện ≥20 lượt và ≥0,65 để bật nhãn. Ba margin đã báo cáo lần lượt là **0,0** cho Influenza, **0,998189** cho Bronchitis và **0,0** cho GERD. Họ và trọng số được khóa theo validation. Tập test góp phần quyết định nhãn nào được phép hiện, nên phép đo coverage trên chính tập đó cần đọc với điều kiện này. Kể cả khi model qua cổng, runtime chỉ gắn nguồn DDXPlus khi cùng mã với nhóm chính từ tri thức. [Chọn và áp cổng](diagnosis_training.py#L185) · [Kiểm cuối ở chat](chatbot.py#L120)

**[VERIFIED-CODE]** BernoulliNB học xác suất nhãn và tần suất xuất hiện của đặc trưng 0/1 theo nhãn, với làm trơn alpha và giả định độc lập có điều kiện. Đầu vào đầy đủ từ DDXPlus vẫn nhị phân sau khi khai triển C/M. Trong chat chỉ có projection tiếng Việt, nên các cột `evidence:` chỉ có ở lúc train/đánh giá đủ trường sẽ bằng 0. `0` thu gọn nhiều trạng thái như mục 7. Điểm nội bộ dùng cho xếp hạng. Giao diện và API kết quả giữ `confidence=None` đối với đường nhận định đang chạy. [Biểu diễn](diagnosis_data.py#L121) · [Suy luận](diagnosis.py#L61) · [Kết quả tri thức](chatbot.py#L80)

<a id="audit-13"></a>

## 13. Other NLP/ML Components

### Bộ phân loại trạng thái Logistic Regression + TF-IDF

**[VERIFIED-CODE] [VERIFIED-DATA]** `assertion_model.train_assertion("ml")` học ngữ cảnh đã đánh dấu `[SYM]` bằng TF-IDF `char_wb` n-gram 2–5, `sublinear_tf=True`, rồi `LogisticRegression(C=8, max_iter=600, random_state=42)`. Dữ liệu `assertion_patterns.jsonl` có **120 mẫu nội bộ**, **80/20/20** train/validation/test và 30 mẫu mỗi nhãn `present/absent/resolved/unknown`. Hàm đọc chặn ID trùng, nhóm/nội dung chuẩn hóa vắt qua split và chạy khi mỗi split đủ bốn nhãn. Ngưỡng dự đoán được chọn theo Macro-F1 validation từ 0/0,4/0,5/0,6/0,7. Bộ `assertion_challenge.jsonl` gồm **30** mẫu thách thức có nhãn kỹ thuật riêng và được đọc ở nhánh đánh giá, không đi vào hàm fit mặc định. [Huấn luyện và kiểm nhóm](assertion_model.py#L26) · [Mẫu train](data/assertion_patterns.jsonl) · [Mẫu challenge](data/assertion_challenge.jsonl) · [CLI đánh giá](train.py#L144)

**[VERIFIED-ARTIFACT] [VERIFIED-LOG]** Có `artifacts/assertion_ml.joblib` và `artifacts/assertion_mlp.joblib`. Báo cáo lưu test LR **20/20**, Macro-F1 **1,0**, còn MLP **18/20**, Macro-F1 **0,8995**. MLP phụ là TF-IDF → SVD 32 chiều → StandardScaler → MLP (32,16), tách khỏi MLP của ma trận. Kết quả này chấm ngữ cảnh biên soạn bởi dự án. Chưa có báo cáo cho biết điểm từng biến thể phương ngữ của riêng classifier trên một tập có gán nhãn độc lập với bộ mẫu nội bộ. [Checkpoint LR](artifacts/assertion_ml.joblib) · [Checkpoint MLP](artifacts/assertion_mlp.joblib) · [Báo cáo hai bộ phân loại](artifacts/bao-ve-20261204/assertion-results.json)

**[VERIFIED-CODE]** Runtime lấy mã triệu chứng từ từ điển trước. `analyse(text,"ml")` phân loại trạng thái của mã đã nhận ra. `understand_automatic()` chỉ cho LR cập nhật một trạng thái từ điển đang `present` khi gợi ý absent/resolved/unknown có dấu hiệu ngôn ngữ đi kèm, phù hợp ngữ cảnh và loại trường hợp chỉ hỏi nguyên nhân. MLP phụ không được gọi trong đường chính. LR phụ, MLP phụ và các mẫu kiểm thử tiếng Việt ở ngoài ma trận 21. [Điều kiện lớp phụ](chatbot.py#L350) · [Nhận diện ngữ cảnh](assertion_model.py#L113)

### Provider và thí nghiệm mở rộng

| Thành phần | Vai trò đã kiểm | Bằng chứng |
|---|---|---|
| LM Studio, Gemini, OpenAI | Provider tùy chọn trong lớp hiểu ngôn ngữ. LM Studio nhận câu hiện tại và danh sách mã có dấu hiệu liên quan rồi chọn một mã hoặc `none`. Cloud nhận ngữ cảnh gồm câu hiện tại, tối đa bốn tin gần nhất đã cắt 300 ký tự mỗi tin và câu hỏi đang chờ khi được bật. JSON phải hợp lệ và bằng chứng gắn với câu hiện tại. Code ứng dụng đưa gợi ý ra hỏi lại rồi mới ghi nhận. | [Gọi local](providers.py#L55) · [Ngữ cảnh và validate](providers.py#L223) · [Dùng gợi ý](chatbot.py#L380) |
| VietMed-NER | Pipeline LinearSVC chọn `C=0.25`, nhãn BIO theo từ, chỉ dùng cột `words/labels` từ Parquet. Sau lọc trùng giữ 4.616/1.152/3.496 câu. Span micro-F1 test **0,4917**, baseline tra từ **0,2351**. Checkpoint được đọc bởi CLI `--ner-text`. | [Mã NER](extension_training.py#L143) · [Bản đánh giá](artifacts/bao-ve-20261204/extensions/extensions.json) |
| MedQuAD và LiveQA | TF-IDF theo từ và ký tự trên 1.935 đáp án, xếp lại tập ứng viên đã chấm của mỗi truy vấn. 78/103 truy vấn có đáp án liên quan trong chỉ mục được tính, nDCG@5 **0,6005/0,6056**. Chat chỉ tra JSON liên kết bốn chủ đề qua `medquad_reference()`. | [Mã truy xuất](extension_training.py#L262) · [Tham chiếu](knowledge_base.py#L16) · [Kết quả](artifacts/bao-ve-20261204/extensions/extensions.json) |
| ViBioMIR | Kiểm kê 1.200 truy vấn và 1.220.598 URL. 93/1.200 truy vấn khớp alias chủ đề, 7,75%. Bộ tệp khảo sát không có nhãn liên quan dùng chấm retrieval. | [Mã kiểm kê](extension_training.py#L324) · [Kết quả](artifacts/bao-ve-20261204/extensions/extensions.json) |

<a id="audit-14"></a>

## 14. Model Evaluation & Partial-Symptom Evaluation

**[VERIFIED-CODE]** Accuracy là tỷ lệ dự đoán đúng. Với hai nhãn Acute phải đúng đồng thời trên cùng dòng. Macro-F1 là trung bình F1 qua các lớp, riêng Acute là trung bình F1 của lớp dương ở mỗi đầu ra nhị phân. Đánh giá DDXPlus truyền `model.classes_` vào metric để giữ tập 47 nhãn kể cả khi một nhãn vắng ở một phép chiếu. `test_top_3` là tỷ lệ các ca có nhãn gốc trong ba vị trí đầu khi xếp theo score của estimator. `partial_test_macro_f1` chấm các ca có ít nhất một dấu hiệu ánh xạ, dùng 1–3 dấu hiệu từ bộ test nguồn. `chat_projection_test` dùng toàn bộ dấu hiệu ánh xạ ở những ca đó. Những lượt này dùng dictionary dựng từ dữ liệu. Parser và phiên Chrome được đánh giá riêng. [Mã metric](diagnosis_training.py#L75) · [Chọn hàng và chấm Top-3](diagnosis_training.py#L170)

| Phép đánh giá DDXPlus lưu | Phạm vi và mẫu số | Kết quả cần đọc |
|---|---|---|
| Ma trận chính, BernoulliNB | 4.656 ca test chính thức đã lấy mẫu, đủ trường. Có 4.192 ca có projection tiếng Việt, 464 ca không có. | Full Macro-F1 **0,9953**. Partial Macro-F1 **0,3199**, Accuracy **0,4225**. Tất cả dấu hiệu đã ánh xạ cho Macro-F1 **0,3888**. |
| Cổng offline của ma trận | Dùng `dialogue`, dấu hiệu mấu chốt, số dấu hiệu và margin. | Chọn **175/4.656** ca (3,76%), đúng **174/175** trong số được chọn. Chưa tính điều kiện phải cùng nhóm tri thức của Flask. |
| Độ nhạy khi bỏ vector trùng | Giữ checkpoint, loại **744** vector test trùng biểu diễn fit hoặc validation, còn **3.912** ca đủ 47 nhãn. | Accuracy **0,9944**, Macro-F1 **0,9953**. Trước đó kiểm kê có **691/4.656** biểu diễn đủ trường trùng một hàng train khi bỏ tuổi/giới. Hai con số dùng tiêu chí trùng khác nhau. |
| Toàn bộ release test đã lưu | Đếm 134.529 dòng gốc. Loại 24.591 dưới 18 tuổi và 155 nhóm đã xuất hiện ở train/validation, chấm **109.783** ca mô phỏng đủ trường. | Đúng **109.436**, sai **347**. Accuracy **0,996839**, Macro-F1 **0,996343**, Top-3 **1,0**. |

[Ma trận và policy](artifacts/bao-ve-20261204/experiments.json) · [Kiểm trùng](artifacts/bao-ve-20261204/data-and-app-audit.json) · [Độ nhạy](artifacts/bao-ve-20261204/ddxplus-overlap-sensitivity.json) · [Toàn tập test](artifacts/kiem-thu-toan-dien-20261204/ddxplus-test-release.json)

**[VERIFIED-LOG] [VERIFIED-CODE]** Phép đối chứng `compare_diagnosis --matrix` giữ tham số bảy họ và lấy 4.600 hàng khác từ test chính thức. `unused_test_rows()` loại ID test đã dùng, nhóm thô của các tập trước và trùng khi lấy mẫu, dùng seed **143**. Có **4.146** hàng dùng được cho xếp hạng sparse. Logistic Regression **0,564844**, Linear SVM **0,561097**, MLP **0,560576** và BernoulliNB **0,327925** theo Macro-F1. Cổng được chấm trên toàn bộ 4.600. Logistic Regression đạt **70/70** đúng trong nhóm cổng chấp nhận, BernoulliNB với cổng hiệu chỉnh của thí nghiệm **82/83**, còn BernoulliNB với policy đã tích hợp **98/100**. Mẫu số và độ bao phủ khác nhau. Việc chọn một ứng viên đưa lên web còn cần kiểm luồng đồng thuận tri thức và dữ kiện hội thoại. [Mã lấy test](scripts/compare_diagnosis.py#L24) · [Mã ma trận sparse](scripts/compare_diagnosis.py#L167) · [Biên bản 4.600 ca](artifacts/bao-ve-20261204/diagnosis_sparse_matrix.json)

### Kiểm tra số mẫu train 9.387 và 18.770

**[VERIFIED-LOG]** `train-size-study.json` lưu sáu bản ghi fit, ba họ nhân hai mức ca train. Mỗi mức tạo **20.436** hoặc **40.850** lượt biểu diễn. Tệp lưu hash nguồn, định nghĩa ba biểu diễn, tham số, thời gian và kết quả cho từng lần. Hash ID của 4.600 dòng giữ lại trùng với `test_sample_sha256` trong biên bản sparse. 4.146 dòng có ánh xạ dùng cho cột partial. [Sáu lần fit](artifacts/doi-chieu-mo-hinh-20261205/train-size-study.json) · [Biên bản test cùng hash](artifacts/bao-ve-20261204/diagnosis_sparse_matrix.json)

| Họ | Tham số giữ nguyên | 9.387 ca, Macro-F1 với 1–3 dấu hiệu | 18.770 ca, Macro-F1 với 1–3 dấu hiệu | Fit giây nửa/đủ |
|---|---|---:|---:|---:|
| Bernoulli Naive Bayes | `alpha=0.5` | 0,319755 | 0,327925 | 0,326 / 0,619 |
| Logistic Regression | `C=2.0` | 0,565385 | 0,564844 | 2,800 / 4,962 |
| MLP | `hidden_layer_sizes=[48,24]` | 0,562958 | 0,560576 | 8,050 / 8,649 |

**[INFERENCE] [NOT-FOUND]** Tăng cỡ train cùng nguồn giúp nhẹ BernoulliNB trong phép thử và không cho cùng chiều thay đổi ở hai họ kia. Metadata và số lượt biểu diễn nhất quán với pipeline DDXPlus. Không tìm thấy runner riêng cho phép chia nửa, danh sách/hash ca train nửa, seed lấy tập nửa hoặc log dòng lệnh của sáu fit trong các tệp đã khảo sát. Cùng hash test và cùng tham số theo cặp có thể kiểm trực tiếp, còn tái lập đúng phép chọn 9.387 ca cần bổ sung bằng chứng của lượt đó. Đây là thí nghiệm bổ sung, ngoài 21 cặp và ngoài đánh giá lâm sàng. [Mã biểu diễn có thể truy](diagnosis_training.py#L60) · [Phạm vi đã ghi của phép thử](artifacts/doi-chieu-mo-hinh-20261205/train-size-study.json)

<a id="audit-15"></a>

## 15. Testing & Browser Evidence

### Các lần chạy và đơn vị đếm

**[VERIFIED-TEST]** Các con số là lượt đã lưu. Bảng tách **bản ghi nguồn**, **lượt gửi**, **assertion**, **kịch bản** và **test unit**. Giờ trong bảng là UTC+7.

| Nhóm và phiên khi có thời gian | Quy mô và kết quả | Thực sự kiểm tra | Bằng chứng |
|---|---|---|---|
| Unit và backend tích hợp · 05/12 | `test_app.py` có **41** hàm test. Log ghi **41/41**, `OK`, không ghi skip. | Flask test client và SQLite tạm. Kiểm schema, SSE, trang/ID, tóm tắt, reset, tuổi, facts, ưu tiên và gọi model. Case provider dùng patch/mô phỏng để kiểm giao thức, timeout và việc hỏi xác nhận. | [Mã test](test_app.py#L23) · [Log 41 test](artifacts/doi-chieu-mo-hinh-20261205/unittest.log) |
| Chrome có cửa sổ · 05/12 khoảng 00:58 · 6 phiên nhập vai | **47 lượt**. Trước **225/261**, sau **261/261 assertion**. | Hỏi căn cứ, mô hình, tỷ lệ, bệnh tự khai, giữ trạng thái, reload, số đo giả định và số thật, cảnh báo. Dùng sáu bản ghi nguồn đã đối chiếu hash. | [Trước](artifacts/doi-chieu-mo-hinh-20261205/before.json) · [Sau](artifacts/doi-chieu-mo-hinh-20261205/after.json) |
| Chrome có cửa sổ · 05/12 00:49 và 00:58 · 2 phiên bổ sung | **9 lượt**. Trước **48/56**, sau **56/56 assertion**. | Hỏi hai câu liên tiếp, hỏi web tự học, gõ một câu hỏi về mô hình rồi bổ sung dấu hiệu cảnh báo. Lặp hai bản ghi DDXPlus trong nhóm trên. | [Trước](artifacts/doi-chieu-mo-hinh-20261205/followup-before.json) · [Sau](artifacts/doi-chieu-mo-hinh-20261205/followup-after.json) |
| Chrome có cửa sổ · 05/12 01:00 · phiên Sylhet dài | **32 lượt, 170/170 assertion**. | Dùng lại một hàng công khai từ UCI Early Diabetes. Kiểm phủ định, bổ sung, hỏi lại, giữ facts khi reload, giới hạn 30 cặp và nút tải tóm tắt. | [Biên bản 32 lượt](artifacts/doi-chieu-mo-hinh-20261205/long-session.json) |
| Hồi quy Chrome có cửa sổ · 05/12 00:58 | **138/138 kịch bản, 329/329 lượt**, 177 lượt miền Tây và 152 lượt tiêu chuẩn. Không có lỗi trong bộ đánh giá ngữ nghĩa. | Mẫu hội thoại kỹ thuật trong `dialogue_cases.json`, gửi qua HTTP và giao diện. Đối chiếu reply đã render, facts, nguồn, cảnh báo và câu hỏi. Flask tạm dùng `TESTING=True`. | [Biên bản Chrome](artifacts/doi-chieu-mo-hinh-20261205/dialogue-chrome/chrome-results.json) · [Đánh giá lưu](artifacts/doi-chieu-mo-hinh-20261205/dialogue-chrome/semantic-check.json) |
| Chrome headless theo hàng nguồn · 04/12 17:19 | **56/56 bản ghi** được render và khớp trường kỳ vọng trên 57 lượt. Tập mã khớp tuyệt đối **54/56**. | 26 DDXPlus, 18 Early Diabetes, 12 Acute. Tám ca có cảnh báo, năm ca hiện đối chiếu DDXPlus và **5/5** trong số đó khớp nhãn nguồn. | [Biên bản nguồn](artifacts/bao-ve-20261204/chrome-results.json) · [Tổng hợp kiểm chứng](artifacts/bao-ve-20261204/evidence-verification.json) |
| Chrome headless hàng loạt · 04/12 18:07 | **4.832/4.832 bản ghi** qua HTTP/UI, **4.833 lượt nguồn**. 464 dòng test DDX không có dấu hiệu ánh xạ được bỏ trước khi nhập web. | 4.192 DDXPlus, 520 Early Diabetes, 120 Acute. Trường mong đợi khớp 4.832/4.832, 135 ca có thêm mã. 1.215 bản ghi kích hoạt cảnh báo, 110 ca hiện đối chiếu DDXPlus và khớp nhãn nguồn trong nhóm được hiện. Phiên chạy dùng `TESTING=True`. | [Biên bản hàng loạt](artifacts/kiem-thu-toan-dien-20261204/chrome-rong/chrome-results.json) |
| Trạng thái NLP và nguồn dữ liệu · 04/12 | **160/160** lời kể kỹ thuật khớp chính xác cặp mã/trạng thái, micro-F1 **1,0** trong 40 nhóm paraphrase. | Từ điển/chuẩn hóa trên dữ liệu do dự án biên soạn. Phép đo tách khỏi ma trận bệnh và bộ 329 lượt. | [Tệp kỳ vọng](data/diagnosis_vi_cases.json) · [Báo cáo NLP](artifacts/bao-ve-20261204/nlp-regression.json) |
| Kiểm thử cảnh báo và UI bổ sung · 04–05/12 | Bản ghi có kiểm tách chủ thể, giữ cảnh báo, mobile viewport 390 × 844 đạt bảy tiêu chí, và các lượt Chrome LM Studio đã lưu. | Nhánh an toàn, nút gửi và layout/resume trên Chrome máy tính ở viewport di động. Lượt LM Studio dùng cấu hình riêng. | [Chủ thể](artifacts/kiem-thu-toan-dien-20261204/live-subjects.json) · [Mobile viewport](artifacts/kiem-thu-toan-dien-20261204/mobile-check.json) · [LM Studio qua Chrome](artifacts/lmstudio-20261204/browser-qwen.json) |
| Đánh giá mô hình | Ma trận 3 × 7, partial, 4.600 ca bổ sung và phép tăng cỡ train. | Nhãn nguồn, metric xếp hạng và cổng offline theo mục 11 và 14. | [Ma trận](#audit-11) · [Phép đánh giá](#audit-14) |
| Nhập tay độc lập hoặc kiểm chứng lâm sàng | **[NOT-FOUND]** Chưa thấy nhật ký đủ để xác nhận một đợt do bệnh nhân nhập tay hoặc bác sĩ đánh giá đầu ra của web. | Log “nhập vai” có driver tự động, một số câu dựa trên bản ghi nguồn và một số là hội thoại thêm để thử chức năng. | [Driver nhập vai](.run-tmp/patient_chrome.cjs#L187) · [Phạm vi đánh giá đã lưu](artifacts/doi-chieu-mo-hinh-20261205/dialogue-chrome/semantic-check.json) |

### Đọc đúng báo cáo 88 lượt và giới hạn bằng chứng

**[VERIFIED-TEST]** Con số **88 lượt** được giải thích bởi ba nhóm khác nhau trên bản sau sửa. Hai nhóm tập trung có **47 + 9 = 56 lượt** trên tám phiên. Kết quả tăng từ **273/317** lên **317/317 assertion**. Nhóm Sylhet là **32 lượt** ở một phiên riêng với **170/170 assertion**. Có **sáu bản ghi nguồn khác nhau**, gồm ba DDXPlus, một Early Diabetes và hai Acute. Script Node/Playwright tự điền `#userInput`, gửi Enter hoặc nút, chờ HTTP, đọc DOM, khôi phục và tải tóm tắt. Sáu bản ghi có hash nhóm trùng với biên bản nguồn hàng loạt. Các lượt hội thoại được biên soạn để mô phỏng cách kể bằng tiếng Việt, còn nguồn đầu vào của Sylhet là bảng hỏi bệnh nhân công khai. [Driver và cách đo](.run-tmp/patient_chrome.cjs#L205) · [Biên bản trước/sau](artifacts/doi-chieu-mo-hinh-20261205/after.json) · [Rà nguồn](artifacts/kiem-thu-toan-dien-20261204/chrome-rong/chrome-results.json)

**[VERIFIED-TEST]** Các báo cáo 47, 9 và 32 lượt ghi `headless=false`, Chrome 158.0.8127.108, `provider=disabled`, `cloud_chat=false`, thứ tự còn `knowledge_base`. Đây là trạng thái provider hiểu lời kể. Nhánh đối chiếu DDXPlus có bằng chứng hoạt động riêng. File nhập vai chứa trạng thái config tại đầu phiên và tình huống/câu trả lời, nhưng không chứa hash toàn bộ source. Biên bản hồi quy **329 lượt** lưu hash 10 tệp web trùng workspace tại thời điểm kiểm toán, cùng hash runner, launcher, checkpoint và JSON train được đối chiếu. [Biên bản nhập vai](artifacts/doi-chieu-mo-hinh-20261205/followup-after.json) · [Hash của lần hồi quy](artifacts/doi-chieu-mo-hinh-20261205/dialogue-chrome/chrome-results.json)

**[VERIFIED-TEST]** Trước sửa, các failure đã lưu tập trung ở câu hỏi bệnh bị biến thành tự báo, câu trả lời thiếu căn cứ hoặc mô hình, và số giả định ghi nhầm vào profile. Sau sửa, mã và kết quả lưu xác nhận hỏi căn cứ/tự học giữ facts, tách số thật – giả định, xác nhận lần đo lại, và giữ ưu tiên khi có dấu hiệu mới. Bộ Chrome đại trà phiên 04/12 có vài hash khác với mã hiện tại vì thuộc lượt trước. Các lần chạy phần mềm thực hiện điều kiện kỳ vọng được viết sẵn, gồm các trường hợp rút từ nguồn chứ chưa đo độ chính xác y khoa của cuộc hội thoại. [So sánh trước](artifacts/doi-chieu-mo-hinh-20261205/before.json) · [So sánh sau](artifacts/doi-chieu-mo-hinh-20261205/after.json) · [Kiểm lỗi bằng unit](test_app.py#L131)

<a id="audit-16"></a>

## 16. Runtime Data Flow & Deployment

**[VERIFIED-CODE]** `app.py` đọc cấu hình lúc import bằng `os.environ.setdefault`, tức biến môi trường có sẵn được ưu tiên. `APP_ENV=production` yêu cầu `SECRET_KEY` và đặt cookie Secure. Cookie phiên là HttpOnly và SameSite Lax. Cấu hình mặc định từ code là host `127.0.0.1`, port `10000`, debug tắt và threaded. `CHAT_PROVIDER` mặc định `disabled`, `ALLOW_CLOUD_CHAT` phải bật rõ mới có đường cloud, `DIAGNOSIS_MODEL` mặc định `auto`. Các giá trị trong tiến trình thực tế còn tùy môi trường lúc khởi chạy. [Khởi tạo Flask](app.py#L25) · [Cấu hình mẫu](.env.example) · [Cấu hình provider](providers.py#L123)

**[VERIFIED-CODE]** ID phiên ngẫu nhiên nằm trong cookie, dữ kiện nằm trong SQLite mặc định `.runtime/yai.sqlite3` hoặc đường dẫn `YAI_STORE_PATH`. Bảng `sessions(id, data, expires)` lưu JSON phiên. Mỗi save đặt TTL **7.200 giây** tính từ lần ghi. `Store.load()` dọn dòng hết hạn trước SELECT, nên ngay cả GET phiên cũng có thể ghi SQLite trong luồng ứng dụng. Reset xóa hội thoại đó và cookie. Dòng SQLite giữ lịch sử ngắn, facts, hồ sơ, nguồn trả lời và thông tin tự báo. Tóm tắt TXT được tạo tại trình duyệt nếu người dùng bấm tải. [Cookie và thư mục lưu](app.py#L53) · [Schema và TTL](storage.py#L9) · [Tóm tắt](static/app.js#L182)

**[VERIFIED-CODE]** Runtime cơ bản cần các gói trong `requirements.txt`, schema JSON tri thức, template và static. Model DDXPlus và assertion là lớp có điều kiện, với đường dự phòng khi thiếu hoặc không đọc được checkpoint. Dữ liệu thô và hai checkpoint UCI cần cho tái lập/đánh giá, ngoài call site chat. LM Studio bắt buộc URL loopback cho nhánh cục bộ. Nếu cloud đã được bật và đủ cấu hình, mã có thể gửi câu nhập, phần lịch sử đã cắt và câu hỏi đang chờ tới provider đó. Timeout hiểu lời kể là **3 giây** cho cấu hình chỉ LM Studio và **1,5 giây** ở luồng còn lại, có giới hạn hai worker và một slot LM Studio. [Loader DDXPlus](diagnosis.py#L47) · [Loader assertion](assertion_model.py#L121) · [Ngân sách và fallback](providers.py#L181)

**[UNKNOWN]** Workspace có các báo cáo HTTP ở nhiều cổng và thời điểm. Cổng **10006** và provider tắt được chứng minh cho các phiên ngày 05/12 đã lưu. Cổng thực sự lắng nghe, giá trị hiệu lực của tiến trình của người dùng, nội dung cơ sở dữ liệu đang chạy và tình trạng LM Studio tại thời điểm khảo sát không được thăm dò. Trạng thái Git và byte tệp không thay cho quan sát live. [Biên bản 01:00](artifacts/doi-chieu-mo-hinh-20261205/long-session.json)

<a id="audit-17"></a>

## 17. Current Strengths

- **[VERIFIED-DATA] [VERIFIED-LOG]** Ba nguồn đã ghim hash, có phép chia rõ, đủ 21 hàng nhất quán giữa CSV/JSON và có thời gian chạy cùng checkpoint. Quyết định chọn họ và chọn tham số truy được về code. [Danh mục nguồn](data/datasets.json) · [Kết quả máy sinh](artifacts/bao-ve-20261204/experiments.json)
- **[VERIFIED-CODE]** Hệ thống phân biệt dấu hiệu hiện tại, phủ định, đã hết, chưa rõ và bệnh tự báo ngay trong phiên. Luật cảnh báo có ưu tiên riêng. Nhánh đối chiếu có thể bỏ qua mô hình khi thiếu căn cứ. [Facts](conversation.py#L157) · [Điều phối](app.py#L248)
- **[VERIFIED-TEST]** Có bằng chứng qua HTTP và DOM thực tế trong Chrome, kiểm reload, tải tóm tắt, UI mobile và chạy lại sau các lỗi cụ thể. Hash của chạy hồi quy cuối giúp phân biệt lần chạy nào gắn với mã hiện tại. [Hồi quy Chrome](artifacts/doi-chieu-mo-hinh-20261205/dialogue-chrome/chrome-results.json)
- **[VERIFIED-LOG]** Báo cáo có đánh giá với triệu chứng ít, độ bao phủ có chọn lọc, đánh giá bỏ vector trùng và baseline. Các phép đo này cho thấy chất lượng khác nhau theo biểu diễn đầu vào. [Sparse benchmark](artifacts/bao-ve-20261204/diagnosis_sparse_matrix.json) · [Độ nhạy trùng](artifacts/bao-ve-20261204/ddxplus-overlap-sensitivity.json)

<a id="audit-18"></a>

## 18. Current Limitations & Risks

1. **[VERIFIED-DATA] [INFERENCE] Tính đại diện.** DDXPlus là mô phỏng cùng hệ sinh dữ liệu trong cả train/test. Early Diabetes chỉ có dữ liệu một bệnh viện Bangladesh, với nhiều nhóm lặp. Acute là bộ nhỏ có cấu trúc do chuyên gia tạo. Không có đoàn hệ lâm sàng Việt Nam đã xác minh, nên hiệu quả lâm sàng trên người bệnh Việt Nam vẫn chưa được xác nhận. [Nguồn](data/datasets.json) · [Kiểm nguồn](artifacts/bao-ve-20261204/source-verification.json)
2. **[VERIFIED-CODE] [VERIFIED-LOG] Giới hạn phép chia.** DDX có khóa nhóm tuổi/giới/tập token, với khả năng vẫn trùng ở biểu diễn mô hình sau khi bỏ trùng nhóm. Điểm mô phỏng có thể phản ánh đặc tính quy trình tạo bằng chứng. Với UCI, outer test giữ nhóm riêng trong từng fold, nhưng một hàng có thể vào train/validation ở fold khác. Checkpoint fit cuối dùng cả bộ, còn điểm báo cáo là OOF từ các fit trong fold. Chưa thấy phép chấm ngoài nguồn cho checkpoint UCI, và đạt 120/120 ở Acute phản ánh đúng phạm vi benchmark nhỏ này. [Tạo nhóm DDXPlus](diagnosis_data.py#L185) · [Chia UCI](diagnosis_training.py#L285) · [Kiểm trùng](artifacts/bao-ve-20261204/ddxplus-overlap-sensitivity.json)
3. **[VERIFIED-CODE] [VERIFIED-LOG] Khoảng cách giữa điểm và chat.** Top-3 trên đủ bằng chứng khác với xếp hạng khi chỉ có 1–3 dấu hiệu và khác với khả năng hiểu câu. Cổng hiển thị có coverage thấp, giữ ba nhãn sau bước kiểm có dùng test. Các trạng thái thiếu thông tin được gom về 0 ở mô hình mặc dù phiên tách trạng thái. Mô hình chưa có lớp “ngoài dataset” riêng. Phạm vi hiển thị do cổng và tri thức kiểm soát. [Phép thử reduced](#audit-14) · [Cổng nhãn](diagnosis_training.py#L274)
4. **[VERIFIED-CODE] [INFERENCE] Bao phủ hội thoại và an toàn.** Điều kiện từ khóa, regex và alias có thể bỏ cách diễn đạt ngoài mẫu. Việc giữ cảnh báo và hỏi làm rõ hỗ trợ đường dự phòng trong bộ kiểm thử. Độ nhạy/đặc hiệu lâm sàng của luật chưa có bằng chứng. Tuổi mặc định trong code có thể đưa phiên chưa khai tuổi vào nhánh người lớn. Độ mới nguồn sau ngày rà trong JSON chưa được xác minh. [Parser](nlp.py#L626) · [Cảnh báo](safety.py#L6) · [Tri thức](knowledge_base/patient_guidance.json)
5. **[VERIFIED-CODE] [INFERENCE] Lưu phiên và vận hành.** SQLite lưu JSON tại máy chủ, theo cơ chế đọc–sửa–ghi mỗi lượt và cleanup khi load. Không tìm thấy cơ chế phân phiên bản để hòa giải hai lần ghi đồng thời cùng SID hoặc lịch xóa độc lập. Kiểm thử đồng thời đã lưu về provider nói về slot ngôn ngữ. Cloud tùy chọn có thể truyền văn bản sức khỏe nếu được bật. Chưa có kết luận về cấu hình thực tế hoặc mức bảo vệ của một triển khai bên ngoài. [SQLite](storage.py#L27) · [Ngữ cảnh gửi đi](providers.py#L248) · [Biên bản hai phiên](artifacts/lmstudio-20261204/concurrent-live.json)
6. **[VERIFIED-LOG] [NOT-FOUND] Tái lập và phân phối.** Dữ liệu gốc, artifact và bằng chứng chạy là tệp cục bộ bị ignore trong Git. Khi đối chiếu bàn giao cần chỉ đúng code, dữ liệu và lần chạy tương ứng. Runner chia nửa DDXPlus và bằng chứng giấy phép Figshare còn thiếu như mục 9 và 14. [Ignore](.gitignore) · [Điểm chưa xác minh](#audit-19)

<a id="audit-19"></a>

## 19. Discrepancies & Unverified Claims

Đối chiếu mỗi ô trong bản chép §4.4 với số chưa làm tròn trong CSV gốc cho thấy ba sai khác vượt mức làm tròn của giá trị hiển thị. Các ô tham chiếu còn lại khớp trong mức làm tròn đó. [CSV gốc](artifacts/bao-ve-20261204/experiments.csv)

| Tuyên bố hoặc điểm dễ nhầm | Nguồn | Bằng chứng và trạng thái | Điều còn thiếu hoặc cách đọc |
|---|---|---|---|
| Early Diabetes · Logistic Regression có `test_accuracy=0.875692308`. | [Bản chép trong prompt, mục 4.4](context_y-ai/MASTER_PROMPT_READ_ONLY_YAI_AUDIT.md#L273) | **[VERIFIED-LOG]** CSV/JSON ghi **0,8576923076923076**. **0,875572464** là Macro-F1 validation. | Bản chép lệch. Dùng [CSV gốc](artifacts/bao-ve-20261204/experiments.csv). |
| Early Diabetes · Logistic Regression có `test_macro_f1=0.849687308`. | [Bản chép trong prompt](context_y-ai/MASTER_PROMPT_READ_ONLY_YAI_AUDIT.md#L273) | **[VERIFIED-LOG]** Giá trị gốc **0,8496874999999999**, làm tròn chín chữ số **0,849687500**. | Sai khác nhỏ ở bản chép. [JSON gốc](artifacts/bao-ve-20261204/experiments.json) |
| Early Diabetes · Random Forest có validation `0.920047326`. | [Bản chép trong prompt](context_y-ai/MASTER_PROMPT_READ_ONLY_YAI_AUDIT.md#L273) | **[VERIFIED-LOG]** Giá trị gốc **0,9200473276925434**, làm tròn **0,920047328**. | Sai khác nhỏ ở bản chép. [JSON gốc](artifacts/bao-ve-20261204/experiments.json) |
| Hai bảng CSV là cùng bản ghi huấn luyện. | [CSV mặc định](artifacts/experiments.csv) · [CSV của hồ sơ](artifacts/bao-ve-20261204/experiments.csv) | **[VERIFIED-LOG]** Điểm và cờ giống nhau, `fit_seconds` khác ở 21/21 dòng. Metadata root ghi lượt bắt đầu 10/11, hồ sơ ghi 04/12. | Khi dùng thời gian fit cần trỏ đúng phiên. |
| Test hoàn toàn không tham gia quyết định hiển thị. | Tiêu chí `selected=True` và báo cáo policy. | **[VERIFIED-CODE]** Họ, trọng số và margin xuất phát từ train/validation. Kết quả test có bước giữ hoặc loại nhãn dùng cho demo. | Phân biệt họ thắng với policy bật nhãn. [Mã test gate](diagnosis_training.py#L274) |
| Acute 1,0 hoặc DDX Top-3 1,0 thể hiện độ chính xác khi chat trên người bệnh. | [Ma trận](artifacts/bao-ve-20261204/experiments.csv) | **[VERIFIED-CODE]** Metric được định nghĩa trên OOF UCI hoặc test mô phỏng đủ trường. Chrome đo luồng phần mềm riêng. | **[NOT-FOUND]** Báo cáo xác minh chất lượng lâm sàng. [Phạm vi đánh giá](#audit-14) |
| Ba checkpoint được Flask gọi hoặc dùng một ensemble chung. | Kết quả lưu ba mô hình được chọn. | **[VERIFIED-ARTIFACT] [NOT-FOUND]** Ba tệp có trên đĩa. Chỉ có call site DDXPlus trong đường xếp nhóm của `assess_case()`. | Chưa thấy schema UCI chuyên biệt trong web. [Loader](diagnosis.py#L10) · [Call site](chatbot.py#L106) |
| 88 là một phiên thủ công và 317 là số lượt trò chuyện. | [Báo cáo Codex đã lưu](docs/DOI_CHIEU_MO_HINH_VA_HOI_THOAI_2026-12-05.md) | **[VERIFIED-TEST]** 88 lượt gồm hai nhóm tập trung 56 lượt trên tám phiên và một phiên 32 lượt. 317 là số assertion của 56 lượt. Driver là Chrome tự động có cửa sổ. | Kiểm tra chức năng từ bản ghi nguồn hoặc lời kể biên soạn. [Bảng từng lần chạy](#audit-15) |
| Sáu lượt fit tăng dữ liệu tái lập đầy đủ từ mã trên đĩa. | [Báo cáo thay cỡ train](artifacts/doi-chieu-mo-hinh-20261205/train-size-study.json) | **[VERIFIED-LOG] [NOT-FOUND]** Có số ca, tham số, hash test và điểm. Chưa tìm thấy seed/ID chia tập nửa hoặc runner riêng. | Đã đối chiếu kết quả. Tái lập chính xác cách chọn 9.387 ca chưa xác minh. |
| CC-BY-4.0 của DDXPlus đã được metadata Figshare lưu xác nhận. | [Manifest](data/datasets.json) · [Metadata Figshare](artifacts/bao-ve-20261204/ddx-figshare-v2.json) | **[VERIFIED-DATA] [UNKNOWN]** Manifest ghi CC-BY-4.0, trường license trong metadata lưu là null. | Điều khoản cho bản phát hành cần bằng chứng nếu dùng để phân phối. |
| Cổng 10006, LM Studio và API ngoài đang ở đúng cấu hình của báo cáo. | [Lần chạy 01:00](artifacts/doi-chieu-mo-hinh-20261205/long-session.json) | **[VERIFIED-TEST] [UNKNOWN]** Phiên lưu xác nhận cổng và provider tại thời điểm chạy. | Trạng thái live tại thời điểm kiểm toán chưa được kiểm tra. |

<a id="audit-20"></a>

## 20. Change History & Current Working State

**[VERIFIED-CODE]** Git tại đầu khảo sát cho thấy nhánh **`main`**, ref theo dõi cục bộ `origin/main`, HEAD **`c18adeb`** ngày 28/05/2026 với subject `change`. Lịch sử gần có `ad9eb3c` (25/05, `updateUI`), `e2e9c77` (17/05, `changeApp.py`), `63b96c1` (04/05, `use-rules_vie.py-knowledge-base`) và `bed1fa2` (02/05, `changeNLP-removeLLM`). Ref từ xa được mô tả theo bản local. Các quyết định tháng 11–12 có bằng chứng từ working tree và artifact, với trạng thái chưa commit được ghi bên dưới.

| Trạng thái đã có trước kiểm toán | Nội dung đáng chú ý |
|---|---|
| Tệp Git theo dõi có sửa | `app.py`, `engine.py`, `nlp.py`, `requirements.txt`, `static/style.css`, `templates/index.html`. |
| Xóa sẵn trong working tree | 13 tệp bytecode cũ trong `__pycache__/` vẫn còn được Git theo dõi ở HEAD. |
| Tệp/thư mục mới chưa theo dõi | Các module `chatbot.py`, `conversation.py`, `diagnosis*.py`, `assertion_model.py`, `providers.py`, `safety.py`, `storage.py`, `extension_training.py`, `knowledge_base.py`, `train.py`, `test_app.py`. Ngoài ra có data/KB cấu hình, scripts, JS/CSS, tài liệu và prompt. |
| Tệp cục bộ bị ignore | `.env`, `.venv/`, `.run-tmp/`, `.runtime/`, `data/raw/` và `artifacts/`. Chúng có vai trò khác nhau đối với chạy, tái lập và làm bằng chứng. |

**[VERIFIED-LOG]** Lượt fit trong `artifacts/experiments.json` ghi ngày 10/11. `artifacts/retrain-20261112` ghi ngày 12/11. Hồ sơ bảo vệ `bao-ve-20261204` có mã băm sáu tệp train/cấu hình trùng workspace hiện tại. Biên bản web cho thấy nhiều đợt 04/12 và 05/12. Gần nhất trong các bằng chứng được kiểm gồm cập nhật hỏi về mô hình, nhận diện lại số đo và kiểm thử mới trong `chatbot.py`, `nlp.py`, `app.py`, `test_app.py`. Các tệp đã có được đọc theo trạng thái working tree. [Metadata mặc định](artifacts/experiments.json) · [Lượt 12/11](artifacts/retrain-20261112/experiments.json) · [Lượt 04/12](artifacts/bao-ve-20261204/experiments.json) · [Chạy lại 05/12](docs/DOI_CHIEU_MO_HINH_VA_HOI_THOAI_2026-12-05.md)

<a id="audit-21"></a>

## 21. Glossary

| Thuật ngữ | Nghĩa trong dự án |
|---|---|
| AI lai | Kết hợp xử lý ngôn ngữ, luật, tri thức có nguồn và học máy trong một luồng. |
| NLP | Chuyển câu kể thành mã, trạng thái, intent và dữ kiện có cấu trúc. |
| Bernoulli Naive Bayes | Bộ phân loại xác suất có giám sát cho đặc trưng nhị phân, học thống kê theo nhãn. |
| Logistic Regression | Bộ phân loại tuyến tính. Bản Acute học từ cột numeric/binary đã mã hóa. Bản assertion học từ TF-IDF ngữ cảnh văn bản. |
| ExtraTrees | Nhiều cây quyết định sử dụng ngưỡng chia ngẫu nhiên, sau đó gộp dự đoán. |
| MLP / LLM | MLP là mạng nơ-ron truyền thẳng dùng trong các thí nghiệm. LLM của provider là mô hình ngôn ngữ lớn tùy chọn cho nhiệm vụ hiểu lời kể. |
| TF-IDF / NER | TF-IDF biểu diễn cường độ từ hoặc chuỗi ký tự theo tập văn bản. NER đánh dấu thực thể trong chuỗi. |
| Validation / test / OOF | Validation quyết định tham số hoặc họ. Test đo tập giữ lại. OOF là dự đoán trên phần giữ lại của từng outer fold, sau đó ghép các phần lại. |
| Macro-F1 / Top-3 / exact match | Trung bình F1 qua lớp/đầu ra, tỷ lệ nhãn đúng trong ba vị trí đầu, hoặc đúng đồng thời toàn bộ nhãn một hàng. |
| Checkpoint / policy | Tệp pipeline đã fit và tập điều kiện bật nhãn đã lưu. |
| Coverage / margin | Phần ca qua cổng và hiệu số điểm của hai nhãn đứng đầu. |
| SSE / assertion | Chuỗi sự kiện server gửi đến giao diện. Assertion trong biên bản kiểm thử là một điều kiện cụ thể về hành vi phải đạt, khác một lượt gửi. |

<a id="audit-22"></a>

## 22. Context Handoff for the Next Session

- **Trạng thái đã xác minh.** Y-AI có demo Flask/SQLite, từ điển và trạng thái hội thoại, guard an toàn, JSON tri thức và đối chiếu BernoulliNB. Hồ sơ 04/12 có **21/21** thí nghiệm. Bằng chứng 05/12 gồm Chrome có cửa sổ theo bản ghi nguồn và hồi quy cùng mã web. Các tệp chưa commit có thể quan trọng hơn phiên bản trong HEAD. [Tổng hợp](#audit-01) · [Trạng thái Git](#audit-20)
- **Bắt đầu từ đường chạy thật khi đọc ở phiên sau.** Xem `app.py::chat` → `conversation.understand_turn` → `nlp.extract_symptoms_with_context`. Tiếp tục ở `safety.assess_safety`, `chatbot.assess_case` và `diagnosis.assess_with_model`. UI ở `static/app.js`. Lưu phiên ở `storage.py`. Với bằng chứng train, mở trước CSV, JSON và log của cùng thư mục ngày 04/12. [Luồng hội thoại](#audit-06) · [Chỉ mục bằng chứng](#audit-23)
- **Quyết định hiện có.** Giữ ba bộ riêng và dùng đủ bảy họ trên mỗi bộ. Chọn mô hình bằng validation. Demo đối chiếu DDXPlus trong ba nhãn đã qua cổng. Hai UCI giữ vai trò thực nghiệm. Lớp trạng thái TF-IDF + LR có mục tiêu riêng. Bảo toàn các checkpoint, dữ liệu thô, ánh xạ, báo cáo đã phát sinh, cấu hình và phiên hiện hữu trong công việc chỉ đọc. Các thay đổi phát triển cần yêu cầu mới. [Mô hình và runtime](#audit-12) · [Tiêu chí và phạm vi đọc](context_y-ai/MASTER_PROMPT_READ_ONLY_YAI_AUDIT.md)
- **Câu hỏi còn mở.** Chưa có quyết định công bố/đưa UCI vào một bảng hỏi riêng, dùng thêm nguồn tiếng Việt có nhãn được rà soát, hay thay ứng viên DDXPlus dựa trên kết quả sparse. Khi cần trả lời khả năng tái lập phép chia nửa, phải tìm runner hoặc danh sách ID/seed tương ứng. Khi cần xác minh triển khai live hoặc cấp phép phát hành, cần bằng chứng ngoài phạm vi lần đọc này. [Giới hạn](#audit-18) · [Tuyên bố chưa đủ bằng chứng](#audit-19)

<a id="audit-23"></a>

## 23. Appendix — Evidence Index

| Dẫn chứng | Vị trí kỹ thuật | Nội dung chứng minh |
|---|---|---|
| [Prompt đã giao](context_y-ai/MASTER_PROMPT_READ_ONLY_YAI_AUDIT.md) | Mục 4–5 và 12–17 | Phạm vi read-only, số tham chiếu, yêu cầu đầu ra và nhãn chứng cứ. |
| [Flask](app.py#L149) · [JS](static/app.js#L104) · [Template](templates/index.html) | `chat`, `sendMessage`, `restoreCase` | Luồng UI/HTTP/SSE và render. |
| [State](conversation.py#L114) · [Parser](nlp.py#L626) · [Provider](providers.py#L223) | `understand_turn`, `extract_symptoms_with_context`, `parse_message` | Bốn trạng thái, mã, nhận diện nhiều lớp, giới hạn provider. |
| [Cơ chế lưu](storage.py#L9) · [Khôi phục và tóm tắt](app.py#L356) | `Store`, `case_summary` | Schema, TTL, lịch sử, xuất tóm tắt. |
| [Cảnh báo](safety.py#L6) · [Kiểm điều kiện cảnh báo](app.py#L248) · [Nguồn tri thức](knowledge_base/patient_guidance.json) | `assess_safety`, `contextual_assessment` | Hai tầng ưu tiên, nguồn, kết quả chỉ khi có bằng chứng. |
| [Manifest](data/datasets.json) · [Loader](diagnosis_data.py#L294) · [Ánh xạ](data/ddxplus_vi.json) | `load_dataset`, `ddx_features` | DDXPlus, UCI, schema, hash và ánh xạ. |
| [Metadata Figshare](artifacts/bao-ve-20261204/ddx-figshare-v2.json) · [Kiểm nguồn](artifacts/bao-ve-20261204/source-verification.json) | `files`, `members`, `checks` | Bản phát hành/MD5, so ZIP chính thức UCI. |
| [Mã fit](diagnosis_training.py#L242) · [Ma trận CSV](artifacts/bao-ve-20261204/experiments.csv) · [JSON](artifacts/bao-ve-20261204/experiments.json) · [Log](artifacts/bao-ve-20261204/train.log) | `run_ddx`, `run_grouped`, `run_study`, hàng 2–22 | Thời điểm, 21 cặp, tham số, fit, chia tập, đánh giá và lựa chọn. |
| [Bundle DDXPlus](artifacts/ddxplus_best.joblib) · [Bundle Diabetes](artifacts/early_diabetes_best.joblib) · [Bundle Acute](artifacts/acute_inflammations_best.joblib) · [Audit hash](artifacts/hoi-thoai-nhap-vai-20261205/data-model-audit.json) | `local_model`, `ddxplus_runtime` | Bản artifact, mô hình dùng trong web và đối chiếu với hồ sơ. |
| [Mã bộ trạng thái](assertion_model.py#L48) · [Kết quả](artifacts/bao-ve-20261204/assertion-results.json) | `train_assertion`, `analyse` | TF-IDF + LR, MLP phụ, bộ nhãn và điểm test. |
| [Mở rộng](extension_training.py#L361) · [JSON mở rộng](artifacts/bao-ve-20261204/extensions/extensions.json) | `run_extensions` | NER, MedQuAD, ViBioMIR và giới hạn mỗi thí nghiệm. |
| [DDX sparse](artifacts/bao-ve-20261204/diagnosis_sparse_matrix.json) · [Thay cỡ train](artifacts/doi-chieu-mo-hinh-20261205/train-size-study.json) · [Kiểm trùng](artifacts/bao-ve-20261204/ddxplus-overlap-sensitivity.json) | `test_sample_sha256`, `heldout_row_ids_sha256`, `deployed_policy` | Đánh giá với ít dấu hiệu, độ bao phủ và bằng chứng tái lập. |
| [Chrome driver](scripts/check_chrome.mjs#L194) · [Server test](scripts/chrome_source_cases.py#L122) · [Bộ chấm lượt](scripts/evaluate_dialogue.py#L154) | `main`, `serve`, `run_chrome` | Gửi thật qua web, cách so sánh UI và assertion ngữ nghĩa. |
| [Chrome 47 lượt](artifacts/doi-chieu-mo-hinh-20261205/after.json) · [9 lượt thêm](artifacts/doi-chieu-mo-hinh-20261205/followup-after.json) · [32 lượt](artifacts/doi-chieu-mo-hinh-20261205/long-session.json) | `cases[].observations`, `checks`, `failures`, `config` | Kịch bản và kết quả đã lưu trước/sau. |
| [329 lượt](artifacts/doi-chieu-mo-hinh-20261205/dialogue-chrome/semantic-check.json) · [41 Python](artifacts/doi-chieu-mo-hinh-20261205/unittest.log) · [Nguồn hàng loạt](artifacts/kiem-thu-toan-dien-20261204/chrome-rong/chrome-results.json) | `passed`, `errors`, `records`, `Ran 41 tests` | Phân biệt quy mô hồi quy, backend và hàng nguồn. |
| [Báo cáo bảo vệ gốc](docs/BAO_CAO_TIEN_DO_2026-12-04.md) · [Nguồn tải và tái lập](docs/TAI_DU_LIEU_VA_TU_TRAIN.md) | Tài liệu từng bước | Chỉ đường dẫn và ngữ cảnh, đối chiếu theo source/log phía trên. |
