# Phase 5.3.1 · Kiểm toán Semantic NLU và ngữ cảnh hội thoại

Ngày 15/12/2026 · Workspace `D:/NCTU/AI/medical_expert_system` · Nhánh `main` · Mốc `e4cf18143cade30405e7de164fed7c4e5715ac34`. Phase 5.3 đã có trong working tree khi tiếp quản. Lần này bổ sung xử lý câu trả lời theo danh tính câu hỏi, kiểm tra căn cứ trước khi lưu và bằng chứng xuyên suốt từ API đến Chrome và SQLite.

## 1. Phạm vi kiểm toán

Danh mục ghi SHA-256, số dòng và thông tin cấu trúc của 137 tệp mã nguồn, cấu hình, schema và fixture, tổng cộng 23.590 dòng. Việc kiểm kê đọc nội dung của các tệp này bằng script. Việc rà từng nhánh tập trung vào luồng hội thoại runtime và các công cụ kiểm thử dùng cho Phase 5.3.1. Bản ghi riêng có 18 tệp đã thay đổi từ đầu, các tệp lịch sử ngoài lượt phân tích cấu trúc và các mục loại trừ. [Danh mục kiểm toán](../artifacts/phase5_3_1/audit-inventory.json) · [Truy vết trước sửa](../artifacts/phase5_3_1/audit-before.md)

| Thành phần | Tệp đã xem | Mức độ | Vai trò và phát hiện |
|---|---|---|---|
| Flask, API và phiên | `app.py`, `storage.py`, `environment.py` | Luồng thực thi | SQLite lưu trạng thái JSON, ghi có điều kiện khi hai lượt tranh cùng phiên. Vị trí tích hợp NLU trước router thông thường đã tồn tại, còn bước nhận câu đáp phụ thuộc kết quả phân loại cục bộ. |
| Ngôn ngữ và hồ sơ | `nlp.py`, `nlp_text.py`, `assertion_model.py`, `medical_entities.py`, `symptom_ranking.py`, `symptom_slots.py`, `conversation.py` | Luồng thực thi | Facts đã hợp nhất theo mã triệu chứng. Cần giữ ổn định đích câu hỏi và phân biệt thời điểm bắt đầu, thời gian kéo dài, thời lượng mỗi cơn. |
| Điều phối hội thoại | `intent_router.py`, `chatbot.py` | Luồng thực thi | Vị trí đau đầu đã lưu trong fact đôi lúc vẫn bị hỏi lại do điều kiện chỉ đọc `profile.headache_side`. |
| Provider và hợp đồng | `providers.py`, `semantic_cloud.py`, `cloud_api.py`, `shadow_mode.py`, `.env.example`, tài liệu và kết quả Phase 5–5.3 | Luồng thực thi | Phase 5.3 thiếu danh tính câu hỏi trong payload và thiếu một trường trả lời có kiểu. Baseline trực tiếp cũng gặp giới hạn tốc độ. |
| Safety, tri thức và ML | `safety.py`, `knowledge_base.py`, nguồn trong `knowledge_base/`, `diagnosis.py`, `diagnosis_data.py`, `diagnosis_training.py`, `engine.py`, `rules_vie.py` | Đối chiếu luồng gọi và manifest | Safety xét lời kể cục bộ trước cloud. Runtime dùng Knowledge Base và chỉ cho phép ML đối chiếu khi có chính sách áp dụng. `auto` tải và xác minh checkpoint DDXPlus, policy hiện hành để tập nhãn runtime rỗng nên trạng thái là `research_only`. Hai model còn lại thuộc thực nghiệm riêng. |
| UI và kiểm thử | `static/app.js`, `templates/index.html`, `scripts/`, `test_*.py`, schema, fixture, workflow GitHub | Dòng dữ liệu và bộ chấm | Sidebar dựng từ SSE/JSON và API phiên. Test được phân tầng để quan sát proposal, state, nội dung phản hồi, DOM và SQLite. |

`.env` chỉ được xét theo tình trạng cấu hình cần thiết. Kho dữ liệu nén, checkpoint, DB hội thoại thật, `.git` internals, cache, `node_modules`, virtual environment và các bản build là nội dung loại trừ. Dữ liệu và checkpoint được đối chiếu bằng metadata và checksum. Tài liệu lịch sử được đọc theo phạm vi có liên quan đến baseline và hợp đồng runtime.

## 2. Luồng trước khi sửa và nguyên nhân gốc

```mermaid
flowchart TD
    U[Chrome gửi POST api/chat] --> S[Flask nạp snapshot SQLite]
    S --> L[Tách chủ thể, nhận diện và assertion cục bộ]
    L --> G[Safety kiểm tra trên bản nháp]
    G --> N[Semantic NLU nếu đủ điều kiện]
    N --> R[Phân loại và đối chiếu proposal]
    R --> F[Hợp nhất facts và diễn giải câu hỏi chờ]
    F --> K[Safety, Knowledge Base và ML đối chiếu nếu đủ điều kiện]
    F --> O[Nhánh xã giao và cảm xúc]
    K --> W[Ghi SQLite có điều kiện]
    O --> W
    W --> V[SSE hoặc JSON cập nhật UI]
```

| Phát hiện | Kết quả xác minh |
|---|---|
| Gọi API và thứ tự thực thi | Baseline Groq thật ghi sáu HTTP 200, một 429 và một lượt bị chặn bởi cooldown khi thử liên tiếp. Bộ kiểm tra cục bộ chạy để biết chủ thể và Safety trước. Đường đủ cấu hình, đồng ý và đủ điều kiện gọi Semantic NLU trước `route_turn`. Reset và Safety ưu tiên có lối đi riêng. Tình trạng cấu hình thường dùng trên máy vẫn là offline. |
| Câu chờ và kết quả bị bỏ qua | Baseline kiểm soát transport trả proposal có bằng chứng cho “Mới bị đây”. `app.py` cũ chỉ áp dụng slot sau khi định tuyến y tế. `reconcile_semantic_slots` cần một mention cục bộ trong cùng lượt, nên slot bị bỏ qua dù kết quả JSON đã giải mã. Provider cũ chỉ nhận hint khi có mã đích và không có ID câu hỏi. |
| Chứng cứ chứa cả câu dẫn | Groq thật trả đúng `question_id` và `field` cho “Nhớ ra rồi, từ sáng.”, kèm `value` là “từ sáng” và `evidence` là cả câu. Khi chỉ phân tích cả `evidence` như một mốc thời gian, backend bỏ qua giá trị hợp lệ. Bản cuối kiểm tra cả cụm trích riêng trong ngữ cảnh toàn câu, nên phần phủ định hoặc chủ thể cạnh tranh vẫn có thể chặn việc ghi. |
| Dữ kiện tích lũy | Chuỗi tiểu buốt, tiểu nhiều, đau bụng và buồn nôn đã giữ dữ kiện trước đó từ baseline. Lỗi cụ thể nằm ở việc lấy mốc và hỏi lại vị trí đã có. Trạng thái hiện tại, phủ định và đã hết được cập nhật theo từng mã trong `merge_facts`. |
| Câu nói khác loại câu hỏi | Lần sửa trung gian từ chối quá rộng câu tự nguyện bổ sung thời gian. Hồi quy chỉ ra ca đang hỏi vị trí vẫn có thể ghi mốc “Từ hôm qua tới giờ” cho triệu chứng duy nhất. Một ca khác mô tả kéo dài của ảnh hưởng giấc ngủ cần ở hồ sơ tác động, không gán thành khởi phát nghẹt mũi. Các luồng này có test riêng. |
| Chất lượng API và fallback | JSON hợp lệ có thể vẫn gán nhầm triệu chứng, chủ thể hoặc thời gian. Thiếu đồng ý, timeout, 429 và đề xuất thiếu căn cứ có lý do riêng. Phản hồi nội bộ tiếp tục dựa trên facts đã được xác minh. |

[Bản tái hiện điều khiển](../artifacts/phase5_3_1/baseline-local.json) · [Log Groq trước sửa](../artifacts/phase5_3_1/baseline-live.json) · [Bản tái hiện với Groq thật](../artifacts/phase5_3_1/live-context-before/result.json)

## 3. Thay đổi triển khai

- `conversation.py` lưu `question_context` cùng hồ sơ SQLite. ID có phạm vi phiên và dựa trên lượt tạo. Trạng thái có đích, kiểu, nội dung đã hỏi, đang mở hoặc tạm dừng. `last_question` ghi kết quả gần nhất khi câu hỏi đóng hay bị thay thế. Hỗ trợ tự đọc hồ sơ SQLite dạng cũ khi tiếp tục phiên.
- `app.py` phân giải câu đáp đã kiểm tra trước khi trả lời thông thường. Việc ghi chỉ diễn ra trên cùng snapshot SQLite. Nếu snapshot đổi trong khi xử lý câu đáp gắn ngữ cảnh thì trả 409 để tránh áp dụng dữ kiện sang câu khác. Trace tùy chọn thông qua `YAI_TRACE_TURNS=1` ghi ID tương quan, số lượng, trạng thái và thời gian qua tám bước từ `USER_INPUT` đến `FINAL_RESPONSE`.
- `chatbot.py`, `intent_router.py`, `nlp.py`, `symptom_slots.py` tái sử dụng bộ phân tích kiểu dữ liệu. Mốc mới, thời lượng, tần suất và vị trí được kiểm tra theo chủ thể, loại câu hỏi và bằng chứng trong lượt. Cụm mô tả vùng bụng ghép vị trí với loại cảm giác. Khi đích còn mơ hồ, hỏi triệu chứng nào. Cảm xúc và sự khó chịu mơ hồ dùng tuyến làm rõ tương ứng. Vị trí đã có trong fact được dùng để tránh hỏi trùng.
- `providers.py`, `semantic_cloud.py`, `shadow_mode.py` bổ sung JSON schema với `answer` theo ID và `unmapped` cho mô tả chưa có mã. Payload chỉ dùng lượt hiện tại, tối đa tám mã trạng thái trước đó và câu hỏi đang mở. Nội dung chưa có mã được giữ dưới dạng ứng viên trong tóm tắt, chưa thành fact. Slot do Groq đề xuất chỉ được dùng khi bộ kiểm tra cục bộ xác minh kiểu và bằng chứng. Hai đề xuất cùng đích mâu thuẫn bị loại có chọn lọc.
- `.env.example` mô tả mặc định chờ Semantic NLU 3 giây. Giới hạn foreground có biên 1–5 giây, tối đa một lần gọi Groq cho lượt, hai công việc đồng thời và cooldown cho lần sau. Cấu hình `.env` hiện có và các quy tắc cấp cứu được bảo toàn. [Groq Structured Outputs](https://console.groq.com/docs/structured-outputs) · [Groq API errors](https://console.groq.com/docs/errors) · [Groq rate limits](https://console.groq.com/docs/rate-limits)
- `.gitattributes`, `data/phase5_3_1_dialogues.jsonl`, `data/phase5_3_1_oracle_v2.json`, `scripts/evaluate_phase5_3_1.py` và `test_phase5_3_1.py` bổ sung fixture khóa SHA, chấm đánh giá và đối chứng. `scripts/check_phase5_3_1_live.py` mở `python app.py` với SQLite riêng và tái sử dụng `scripts/check_phase5_3_chrome.mjs` để kiểm DOM và chụp bằng chứng.

| Loại đề xuất | Quyết định của backend |
|---|---|
| Câu đáp vào đúng câu hỏi và tự phân tích được | Ghi một lần theo parser cục bộ. Trace ghi Groq đồng thuận nếu cùng kết quả. |
| Câu đáp gián tiếp có trích đoạn nguyên văn xác minh được | Xác minh ID, field, chủ thể, vị trí trích dẫn và cấu trúc câu. Nếu hợp lệ thì ghi chi tiết của triệu chứng đích. |
| Câu hỏi bị tạm dừng, đích không duy nhất hoặc đề xuất sai kiểu | Giữ hồ sơ, làm rõ khi cần. Thời điểm khởi phát không thế chỗ vị trí hoặc thời lượng mỗi cơn. |
| Cảm xúc, giả định, kiến thức hoặc người khác | Không cập nhật fact của bản thân từ nội dung này. Safety đánh giá đúng chủ thể. |
| Trạng thái hết, chưa rõ, tiền sử và tái phát | Hồ sơ dùng `present`, `absent`, `resolved`, `unknown` cùng mốc thời gian và diễn tiến. Tiền sử không đủ căn cứ xác nhận triệu chứng hiện tại. Tái phát giữ chi tiết mốc của lần trước và lần mới khi có. |
| Có cảnh báo hoặc review cần ưu tiên | Safety xử lý trước lần gọi và kiểm lại sau hợp nhất. Knowledge Base và chẩn đoán đối chiếu chạy theo điều kiện đã có. [NHS về đau ngực](https://www.nhs.uk/symptoms/chest-pain/) · [NHS về khó thở](https://www.nhs.uk/symptoms/shortness-of-breath/) |

## 4. Benchmark hội thoại độc lập với model

Fixture có 90 lượt gồm 10 câu dài, 18 câu đáp theo trường đang hỏi, 10 phiên độc lập x 5 lượt, bốn ca cảm xúc, bốn ca miền Tây và bốn ca Safety. Câu phủ định, đính chính, sai chủ thể, đổi chủ đề và triệu chứng hồi phục xuất hiện trong các nhóm. Người thực hiện viết đáp án kỹ thuật từ văn bản và trạng thái mong đợi trước khi sửa runtime. Cùng một người tạo và rà nhãn. Một số ví dụ đến từ yêu cầu Phase. Đây là tập kiểm thử kỹ thuật dùng trong phát triển.

Giữ nguyên fixture gốc và kết quả lần đầu 72/90. Sau rà nhãn, sử dụng lớp sửa `oracle_v2` cho bốn mẫu. “Ăn uống không ngon” chưa đủ để xác nhận giảm thèm ăn. Ba lượt khác chỉ kể dấu hiệu của tối hoặc đêm trước và chưa xác nhận hiện còn. Chấm lại trên cùng bản ghi baseline và cùng oracle để so sánh công bằng. [Nhãn hiệu chỉnh](../data/phase5_3_1_oracle_v2.json) · [Baseline gốc](../artifacts/phase5_3_1/baseline-suite/result.json) · [Baseline chấm lại](../artifacts/phase5_3_1/baseline-rescored-v2.json) · [Kết quả cuối](../artifacts/phase5_3_1/closure-offline/result.json)

| Chỉ số | Baseline cùng oracle | Phase 5.3.1 offline |
|---|---:|---:|
| Lượt đạt tất cả điều kiện | 76/90 | 90/90 |
| Ca pending đạt tất cả điều kiện | 11/18 | 18/18 |
| Kiểm tra câu hỏi có giữ hay đóng đúng | 13/18 | 18/18 |
| Kiểm tra chi tiết theo mã triệu chứng | 9/17 | 17/17 |
| Facts chính xác toàn lượt | 85/90 | 90/90 |
| Precision / Recall / F1 của cặp mã và trạng thái | 98,86% / 97,74% / 98,30% | 100% / 100% / 100% |
| Dữ kiện phủ định giữ đúng | 34/34 | 34/34 |
| Safety có oracle theo lượt | 5/5 | 5/5 |
| Facts và pending khớp API đọc lại | 90/90 | 90/90 |
| p50 / p95 API offline | 9,61 / 19,91 ms | 10,02 / 19,03 ms |

Baseline có 4/177 lượt quan sát fact mong đợi bị thiếu hoặc sai trạng thái và hai fact dư. Bản cuối không có sai khác trong 177 quan sát của tập này. Các lượt khác trong cùng phiên có thể kiểm tra lại một fact đang được giữ. Số quan sát vì thế khác số triệu chứng độc lập.

## 5. Groq thật và giới hạn chất lượng

`openai/gpt-oss-20b` qua endpoint Groq chính thức. Chỉ gửi câu tổng hợp, bật đồng ý trong QA. Khóa nạp ẩn vào tiến trình kiểm thử. Chạy 13 lượt, trong đó một lượt Safety không gửi ra ngoài. Lần cuối có 12/12 HTTP 200 và 12/12 kết quả giải mã qua schema, không có lượt fallback kỹ thuật trong 12 lượt gọi. Đợt trước có 11/12 lượt giải mã thành công và một HTTP 400, API nội bộ vẫn hoàn thành 13/13 oracle. Không có bằng chứng HTTP 400 đó là lỗi tương thích cố định của schema. [Lần đo cuối](../artifacts/phase5_3_1/closure-live/result.json) · [Lần đo trước chỉnh prompt](../artifacts/phase5_3_1/verified-live/result.json)

| Thước đo | Kết quả đo |
|---|---:|
| Groq sau giải mã, trước đối chiếu facts, bảy lượt mới có oracle tự thân | 11 đúng, 5 dư, 3 thiếu |
| Precision / Recall / F1 của Groq | 68,75% / 78,57% / 73,33% |
| Phủ định do Groq trích xuất trong nhóm đó | 1/2 |
| Đề xuất câu đáp có cấu trúc trong năm ca pending | 4/5 |
| Câu đáp Groq đồng thuận với cục bộ được trace xác nhận | 3/5 |
| Pipeline tích hợp giữ facts và đạt oracle | 13/13, 22/22 quan sát mã–trạng thái |
| Phủ định và câu hỏi được kiểm trong pipeline | 3/3 và 5/5 |
| p50 / p95 HTTP từ tiến trình QA | 780 / 980 ms |
| p50 / p95 toàn API server trên 13 lượt | 763 / 1.885 ms |

Bộ chấm Groq đếm theo mã và trạng thái của bản thân, loại ca Safety bị chủ động chặn và ca pending có facts được nạp sẵn. `historical` chiếu sang `unknown` về trạng thái hiện tại. `recurrent` chiếu sang `present` nếu triệu chứng đang có. Groq bỏ sót hoặc sai trạng thái 3/14 quan sát mong đợi. Ví dụ “lợm giọng” bị gán nhầm khó nuốt và có ca ho quá khứ bị đưa vào hiện tại. Bộ đối chiếu cục bộ chặn các thay đổi đó trong hồ sơ. Độ trễ đo trong lô nhỏ, các lượt được giãn cách 13 giây để hạn chế va quota. [Phản hồi đã giải mã và oracle theo lượt](../artifacts/phase5_3_1/closure-live/result.json)

Bốn ca ngữ cảnh bổ sung với Groq thật cải thiện từ 2/4 lên 4/4. Trace ghi Groq thực sự giúp nhận khởi phát “từ sáng” và tần suất “thỉnh thoảng”. Hai ca đối chứng về người thân và phủ định giữ nguyên dữ kiện của người dùng. Groq có đề xuất thời gian trong câu phủ định ở lượt cuối, nhưng backend từ chối ghi và hỏi rõ theo câu đang chờ. [Bản ghi trước vá](../artifacts/phase5_3_1/live-context-before/result.json) · [Bản ghi cuối](../artifacts/phase5_3_1/live-context-final/result.json)

## 6. Chrome, Safety và dữ kiện bền vững

Google Chrome 158 mở Flask thật ở cổng QA cùng SQLite riêng. Bảy lượt offline gồm hai phiên độc lập. Browser xác minh SSE, nội dung hiển thị, chip hiện có/phủ định/đã hết, chi tiết, reload, tóm tắt tải xuống và console. Đối chiếu trực tiếp SQLite đạt 2/2 phiên. p50/p95 từ lúc gửi đến khi giao diện hiển thị xong lần cuối là 86/240 ms. [Phiên offline và trạng thái](../artifacts/phase5_3_1/chrome-offline-final/result.json) · [Bản chat và trace](../artifacts/phase5_3_1/chrome-offline-final/browser.json) · [Tệp tóm tắt tải từ Chrome](../artifacts/phase5_3_1/chrome-offline-final/tom-tat-phien.txt)

Chrome với Groq chạy bốn lượt trên ba phiên và đối chiếu được 3/3 phiên SQLite. Có ba HTTP 200 qua schema, một lượt Safety không gọi cloud, đủ cả JSON và SSE, và không có lỗi console. Khi người dùng nói “Nhớ ra rồi, từ sáng.”, trace ghi `validated_pending_answer` với nguồn `semantic`. SQLite đóng câu `q1` ở trạng thái `answered` và mở `q2` hỏi thời lượng mỗi cơn. Browser hiển thị “từ sáng” đúng ở khởi phát đau đầu. p50/p95 từ thao tác gửi đến render là 719/1.134 ms. Lần kiểm chứng trước bản vá giữ riêng transcript và lỗi harness do hồ sơ chỉ có lượt cảm xúc chưa tạo khóa `urgent`. [Kết quả Chrome với Groq](../artifacts/phase5_3_1/chrome-cloud-final/result.json) · [Trace theo lượt và DOM](../artifacts/phase5_3_1/chrome-cloud-final/browser.json) · [Ảnh câu đáp được dùng](../artifacts/phase5_3_1/chrome-cloud-final/groq-giai-ngu-canh.png) · [Transcript trước vá](../artifacts/phase5_3_1/chrome-cloud/browser.json)

| Ảnh bằng chứng | Chi tiết đã kiểm |
|---|---|
| [Trước khi nhập](../artifacts/phase5_3_1/chrome-offline-final/01-truoc-trieu-chung.png) | Sidebar mới trống. |
| [Đã ghi nhiều dấu hiệu](../artifacts/phase5_3_1/chrome-offline-final/02-nhieu-trieu-chung.png) | Năm mã hiện tại thuộc ba nhóm triệu chứng. |
| [Trả lời câu hỏi xác minh](../artifacts/phase5_3_1/chrome-offline-final/03-sau-tra-loi-cau-hoi.png) | “Mới bị đây” vào khởi phát đau đầu và chuyển sang hỏi thời lượng cơn. |
| [Sau đính chính](../artifacts/phase5_3_1/chrome-offline-final/04-sau-dinh-chinh.png) | Chỉ `frequent_urination` chuyển sang phủ định. |
| [Sau khi triệu chứng hết](../artifacts/phase5_3_1/chrome-offline-final/05-sau-khi-trieu-chung-het.png) | Buồn nôn đã hết, các dấu hiệu độc lập được giữ. |
| [Sau khi tải tóm tắt](../artifacts/phase5_3_1/chrome-offline-final/06-da-tai-tom-tat.png) | Tệp tải đúng tên và nội dung trùng `summary_text`. |

Hồi quy Chrome lịch sử đạt 269/269, bộ trình duyệt Phase 5.3 đạt 14/14. Khôi phục sau restart đạt 2/2 phiên, giữ cờ Safety và cách ly reset. Hai phiên chuyên biệt giữ đúng câu hỏi mở hoặc tạm dừng sau khi khởi động lại Flask. Tám thử nghiệm HTTP đồng thời giữ cả hai lượt và cờ Safety. Đối chứng timeout, 429, 500, kết nối lỗi, JSON/schema sai, phản hồi chậm, ID câu hỏi cũ và tranh chấp ghi dùng transport kiểm soát để kiểm chứng nhánh khó tái hiện với dịch vụ thật. [Chrome lịch sử](../artifacts/phase5_3_1/closure-chrome-history/runs.json) · [Chrome Phase 5.3](../artifacts/phase5_3_1/closure-phase53-chrome/result.json) · [SQLite restart](../artifacts/phase5_3_1/release-restart/result.json) · [Câu hỏi qua restart](../artifacts/phase5_3_1/question-restart/result.json) · [Ghi đồng thời](../artifacts/phase5_3_1/release-http-race/) · [Test đối chứng](../test_phase5_3_1.py)

## 7. Hồi quy và quyết định phát triển

| Bộ kiểm | Kết quả |
|---|---|
| Unit/API | 232/232, gồm 13 test mới Phase 5.3.1. |
| Phase 1 và Phase 2 | 96/96 và 133/133. |
| Phase 2.1 và Phase 2.1.1 | Challenge 28/28, Holdout 26/26. Development, Regression, Holdout lần lượt 15/15, 42/42 và 18/18. |
| Phase 2.1.2 và Closure | 104/104, Closure Screenshot 12/12, Closure Holdout 41/41. Hai lượt chấm follow-up đều đạt 46/46. |
| Hardening | Revision 31/31. Bản gốc giữ mốc 25/31 facts, 26/31 trạng thái hội thoại, 31/31 Safety. |
| NLP | NLP v2 21/21, v3 development 45/45 trên evaluator hội thoại, v3.0.3 khóa 8/8 ca và 6/6 lượt hội thoại. |
| Phase 3 | 39/39 cả hai bộ tiêu chí, Follow-up 33/33. |
| Phase 5.1 và Phase 5.2 | 61/61 và 16/16 trên bộ offline. |
| Legacy và Catalogue | Legacy 158/329, Legacy có tuổi người lớn 313/329, Catalogue 1.237/1.302. Cùng mốc Phase 5.3 trước sửa. |

Hai biến thể Legacy và Hardening gốc vẫn có mã thoát 1 theo oracle lịch sử. Các sai lệch hiện hữu gồm điều kiện nhận định theo tuổi, dữ kiện bổ sung, và hợp đồng mã khó nuốt từ thời Phase 3. Fixture được giữ nguyên. [Lệnh, thời gian, mã thoát và điểm từng bộ](../artifacts/phase5_3_1/closure-api/runs.json) · [Baseline hồi quy Phase 5.3](../artifacts/phase5_3/regression-api/runs.json) · [Phase 5.1](../artifacts/phase5_3_1/release-phase51/) · [Phase 5.2](../artifacts/phase5_3_1/release-phase52/)

Đối chiếu được 7/7 SHA-256 từ ba bộ dữ liệu và ba checkpoint, gồm cả tệp từ điển nhãn của Acute Inflammations. `git diff --check` đạt. HEAD vẫn là `e4cf181` trên `main`, cùng ref `origin/main` lưu cục bộ. Các thay đổi nằm trong working tree và stage trống. Hai đường chạy của Flask dùng DB riêng trong artifact. [Checksum nguồn và checkpoint](../artifacts/phase5_3_1/preservation-check.json) · [Trạng thái Git và kiểm tra bản bàn giao](../artifacts/phase5_3_1/git-final.json)

**Đạt nghiệm thu kỹ thuật trong phạm vi các ca đã kiểm.** Oracle kỹ thuật viết tay, cohort Groq nhỏ, từ địa phương và lỗi gõ còn thiếu độ phủ. F1 73,33% trên bảy lượt trích xuất và ca phủ định thiếu cho thấy backend vẫn cần xác minh các đề xuất của Groq. Độ chính xác trên hội thoại thật và hiệu quả lâm sàng chưa được thẩm định. DDXPlus `research_only` là trạng thái thật của manifest hiện hành, vì vậy cấu hình này chưa hiển thị kết quả BernoulliNB.

Roadmap ưu tiên tập đánh giá mới từ nhiều người nói, có người thứ hai rà nhãn cho câu phủ định, miền Tây, thiếu chủ thể, các kiểu thời gian và câu đáp ngắn. Đo thêm có kiểm soát trên một nhóm có lỗi của parser cục bộ để định lượng mức cải thiện khi bật NLU. Điều kiện để mở rộng thử nghiệm là giảm bỏ sót trên nhóm đó, không thêm fact sai hoặc làm mất cảnh báo và p95 qua nhiều đợt dưới 3 giây. Giữ lựa chọn Groq theo đồng ý và dự phòng cục bộ. Cân nhắc provider phụ sau khi endpoint, schema, quota, độ chính xác tiếng Việt và độ trễ đều được xác minh.

## 8. Tái lập trên Windows

```powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$env:YAI_PLAYWRIGHT_PATH = (Resolve-Path artifacts/phase5_2/browser-driver/node_modules/playwright).Path
& $py -B -m unittest -v
& $py -B -m scripts.evaluate_phase5_3_1 --output artifacts/phase5_3_1/replay-offline
& $py -B -m scripts.evaluate_phase5_3_1 --live --prompt-missing --output artifacts/phase5_3_1/replay-live
& $py -B -m scripts.evaluate_phase5_3_1 --live-context --prompt-missing --output artifacts/phase5_3_1/replay-live-context
& $py -B -m scripts.check_phase5_3_1_live --output artifacts/phase5_3_1/replay-chrome-offline
& $py -B -m scripts.check_phase5_3_1_live --cloud --prompt-missing --output artifacts/phase5_3_1/replay-chrome-cloud
```

Mỗi lần dùng thư mục output mới. Lệnh cloud tùy chọn đọc `GROQ_API_KEY` từ môi trường hoặc cổng nhập ẩn. Tệp SQLite và nội dung benchmark trong `artifacts/phase5_3_1` chỉ chứa tình huống tổng hợp.
