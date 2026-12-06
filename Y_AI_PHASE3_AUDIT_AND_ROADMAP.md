# Y-AI Giai đoạn 3 — Kiểm toán và lộ trình sau NLP v3

Ngày 06/12/2026, giờ Việt Nam. Phạm vi kiểm toán đọc tại `D:/NCTU/AI/medical_expert_system`. Số liệu thực nghiệm trong tài liệu lấy từ các lượt chạy đã lưu. Các ví dụ bị nghi lỗi được xác định từ luồng code và cần được tái hiện ở đợt triển khai.

## 1. Tóm tắt điều hành

**[VERIFIED-CODE] [VERIFIED-ARTIFACT]** NLP 3.0.3 đã vào `main` tại `79c07b6`. Nền đồ án có đủ **21 tổ hợp** trên ba bộ riêng. Bản web kết hợp luật, tri thức có nguồn, NLP và hai chức năng ML riêng biệt. Logistic Regression hỗ trợ nhận dạng trạng thái triệu chứng. BernoulliNB DDXPlus chỉ củng cố một kết quả đã được tri thức chọn và qua cổng. [Ma trận](artifacts/bao-ve-20261204/experiments.csv) · [Luồng đối chiếu](chatbot.py#L106)

**[INFERENCE]** Ưu tiên tiếp theo là **định tuyến cục bộ theo đúng mục đích người dùng, bảo vệ cổng an toàn và làm rõ khi dữ kiện yếu**. Ở phép thử bệnh đã lưu, Macro-F1 DDXPlus giảm từ **0,9953 với đủ đặc trưng xuống 0,3199 với 1–3 dấu hiệu**. Trong hội thoại, câu chưa nhận ra ý định mặc định đi vào nhánh triệu chứng. Hai hạn chế này có ảnh hưởng trực tiếp hơn việc tăng số thuật toán. [Biên bản ma trận](artifacts/bao-ve-20261204/experiments.json) · [Router hiện tại](chatbot.py#L187)

**[VERIFIED-EXTERNAL-SOURCE] [INFERENCE]** Cloud chỉ đáng thử sau khi có bộ đối chứng offline. ChatGPT Plus và OpenAI API có cơ chế tính phí riêng. Điều khoản Gemini API giới hạn thực hành lâm sàng và tư vấn y tế, cả khi có gói trả phí. Phương án đề xuất chỉ thử bằng câu giả lập không định danh, với nhiệm vụ diễn đạt hội thoại hoặc đề xuất hiểu câu. [ChatGPT Plus](https://help.openai.com/en/articles/6950777-what-is-chatgpt-plus) · [Điều khoản Gemini](https://aistudio.google.com/docs/terms)

## 2. Trạng thái hiện tại của Y-AI

- **[VERIFIED-ARTIFACT]** HEAD `79c07b6` (`nlpv3`), sau `b6b4545` và `068f9de`. `main` trùng ref theo dõi `origin/main` tại máy lúc kiểm tra, chưa fetch. Cây làm việc sạch trước khi tạo tài liệu. So với NLP v2 có 32 file thay đổi. `.env`, `.venv/`, `.runtime/`, `.run-tmp/`, `artifacts/` và `data/raw/` nằm ngoài Git.
- **[VERIFIED-ARTIFACT]** 15 hash nền dữ liệu/checkpoint khớp. Freeze 3.0.3 có 21/42 file khớp byte và 21 file chỉ khác CRLF/LF. Tất cả 42 khớp sau đối chiếu kết thúc dòng. Với hash web của Chrome bulk, số tương ứng là 7/14 và 7/14. Trình chấm khóa kiểm byte nên có thể từ chối checkout Windows hiện tại. Giữ nguyên biên bản gốc, đưa kiểm provenance vào đợt tiếp theo. [Freeze](artifacts/nlp_v3/phase2-release-20261205-v303/freeze.json) · [Hash nền](artifacts/nlp_v3/phase2-release-20261205-v303/integrity-recheck.json) · [Chrome bulk](artifacts/nlp_v3/phase2-release-20261205-v303/chrome-bulk/chrome-results.json)
- **[VERIFIED-CODE] [VERIFIED-ARTIFACT] [UNKNOWN]** File cấu hình local khai báo `CHAT_PROVIDER=disabled` và `ALLOW_CLOUD_CHAT=false`, chỉ đối chiếu tên biến bí mật. Cổng 10017 đang lắng nghe loopback, 1234 không có listener tại thời điểm ghi nhận. Phiên bản và môi trường của tiến trình hiện hữu chưa xác minh trực tiếp. Bằng chứng chạy trong báo cáo đến từ artifact cũ.
- **[VERIFIED-ARTIFACT]** `Y_AI_PROJECT_CONTEXT.md` hữu ích cho nguồn và lịch sử ma trận. Số lượt test, hash mã và tình trạng nhánh trong hồ sơ đó thuộc snapshot cũ. `Bao_cao_Do_an_2_Y_AI.md` vẫn có đoạn nêu 15 tổ hợp, nên dùng CSV và nhật ký mới cho số thực đạt. [Hồ sơ cũ](Y_AI_PROJECT_CONTEXT.md) · [Báo cáo cũ](docs/Bao_cao_Do_an_2_Y_AI.md#L454) · [NLP v3](docs/NLP_V3_EVALUATION.md)

## 3. Kiểm kê repository

**[VERIFIED-CODE]** Inventory trước khi ghi có 96 tệp tracked, gồm 91 tệp văn bản và năm tài liệu PDF/Word đã trích văn bản. Rà schema JSON, AST Python, hướng gọi, fixture, frontend và tài liệu. Cấu hình TOML của Codex chỉ có mục thông báo. Với dữ liệu lớn và nhị phân, kiểm kê đường dẫn, schema nguồn, metadata/hash thay cho đọc mọi bản ghi hay dự đoán lại.

| Thành phần | Điểm vào, đầu vào → đầu ra và nơi sử dụng |
|---|---|
| Flask, SQLite | `app.chat` nhận JSON hoặc form → JSON/SSE, gọi `Store` để đọc/ghi trạng thái JSON theo SID. `/api/case` phục hồi và tóm tắt, `/api/reset` xóa phiên. [Flask](app.py#L151) · [SQLite](storage.py#L9) |
| Chuẩn hóa, thực thể | `TextView` giữ offset, `split_subject_views` và `extract_symptoms_with_context` biến câu thành mention và facts. `find_entities` nhận diện thuật ngữ, `report_entities` ánh xạ lại span, `clarification_candidate` tạo ứng viên. [TextView](nlp_text.py#L8) · [NLP](nlp.py#L512) · [Metadata](medical_entities.py#L80) · [TF-IDF](symptom_ranking.py#L52) |
| Hội thoại và assertion | `understand_turn` dùng câu đang chờ cùng lời kể → bản cập nhật. `merge_facts` duy trì trạng thái mới nhất. `analyse` áp mô hình trạng thái khi có cue, `next_question` chọn câu hỏi đang chạy. [State](conversation.py#L114) · [Assertion](assertion_model.py#L113) · [Câu hỏi](chatbot.py#L538) |
| Safety, tri thức và model bệnh | `assess_safety` nhận câu và facts, trả flag. `contextual_assessment` đọc nhóm điều kiện có nguồn. `assess_case` gọi `assess_with_model` có điều kiện. `engine.run_inference`, `rules_vie` và `conversation.pick_question` còn ở baseline huấn luyện/đối chứng/test. Router web hiện dùng `chatbot.next_question`. [Safety](safety.py#L6) · [Tri thức](knowledge_base/patient_guidance.json) · [DDXPlus](diagnosis.py#L61) · [Baseline luật](diagnosis_training.py#L225) |
| Provider và giao diện | `parse_message` trả ý định/ứng viên đã kiểm tra qua transport phía server. HTML/CSS quản lý bố cục, `sendMessage` đọc SSE hoặc JSON, `restoreCase` tải trạng thái. `start.cmd` và `start.ps1` là lối chạy local. [Provider](providers.py#L223) · [Frontend](static/app.js#L104) · [Template](templates/index.html) |
| Huấn luyện và đánh giá | `train.py` gọi loader/ma trận hoặc phần mở rộng. `scripts/` có runner Chrome, scoring hội thoại, probe provider, kiểm freeze, PhoNER và đối chiếu sparse. `test_app.py` kiểm API, trạng thái, luật và lỗi provider mô phỏng. [CLI](train.py#L98) · [Loader](diagnosis_data.py#L294) · [Trainer](diagnosis_training.py) · [Script](scripts/) · [Test](test_app.py) |

## 4. Kiến trúc hiện tại

~~~mermaid
flowchart LR
  UI["HTML / JS"] --> API["Flask /api/chat"]
  API --> NLP["Chủ thể, assertion, facts và câu hỏi chờ"]
  NLP --> SAF["Safety theo từng người, giữ cờ của phiên"]
  NLP -. "câu có dấu hiệu nhưng chưa hiểu" .-> CLA["Từ vựng / TF-IDF / provider tùy chọn"]
  CLA --> ASK["Gợi ý hỏi xác nhận"]
  NLP --> KB["Luật trong patient_guidance và nguồn"]
  KB --> ML["DDXPlus nếu đủ điều kiện và cùng nhóm"]
  SAF --> OUT["Phản hồi ưu tiên, mẫu văn bản, JSON/SSE"]
  ASK --> OUT
  ML --> OUT
  OUT --> UI
  API <--> DB["SQLite theo SID"]
~~~

**[VERIFIED-CODE]** KB dùng JSON tuyển chọn, khớp điều kiện và tra liên kết. MedQuAD runtime chỉ bổ sung liên kết hợp lệ cho một số chủ đề. Pipeline xếp hạng retrieval MedQuAD, NER và embedding có artifact đánh giá riêng. [KB](knowledge_base.py#L16) · [Thí nghiệm mở rộng](extension_training.py)

## 5. Luồng từ đầu vào đến phản hồi

1. **[VERIFIED-CODE]** Flask kiểm origin, quota 60 POST/phút theo địa chỉ ở chế độ thường, và đầu vào tối đa 2.000 ký tự. Chào/reset chính xác có nhánh sớm. Các lượt còn lại tách self/other và tính Safety theo báo cáo của từng người. [Kiểm request](app.py#L92) · [Nhánh chat](app.py#L151)
2. **[VERIFIED-CODE]** Backend định tuyến ý định, tách tình trạng bệnh tự báo, giải câu đáp theo câu hỏi đang chờ, trích triệu chứng và tạo bản sao state để kiểm an toàn trước khi gọi provider. Câu mơ hồ mới chuyển sang từ vựng/TF-IDF/provider. Ứng viên không được ghi trực tiếp thành fact. [State](app.py#L208) · [Ứng viên](chatbot.py#L350)
3. **[VERIFIED-CODE]** Ghép facts/profile, đánh giá Safety lại, rồi chọn cảnh báo, phản hồi theo ngữ cảnh, nguồn tri thức và câu hỏi. Chẩn đoán ưu tiên và cảnh báo thuộc hai cơ chế khác nhau. SQLite lưu JSON trạng thái và tối đa 60 message. TTL mặc định hai giờ, dọn phiên hết hạn khi đọc. JavaScript phân giải event, cập nhật thẻ dữ kiện và tải tóm tắt. [Kết xuất](app.py#L242) · [Giới hạn message](chatbot.py#L625) · [SQLite](storage.py#L27) · [JS](static/app.js#L124)

## 6. Đánh giá kỹ thuật NLP v3

**[VERIFIED-TEST]** Biên bản 3.0.3 ghi 52/52 unittest. Chrome ghi 329/329 lượt hồi quy, 21/21 lượt NLP v2, 45/45 lượt development v3, 14/14 lượt tập khóa và 4.832/4.832 hàng đối chiếu dữ kiện nguồn. Phiên Sylhet riêng có 32 lượt và 170 kiểm tra đạt. Mỗi kết quả có mẫu số riêng. [Unit](artifacts/nlp_v3/phase2-release-20261205-v303/unittest.log) · [Tổng hợp từng lượt](docs/NLP_V3_EVALUATION.md)

| Nhiệm vụ | Bằng chứng và khoảng trống |
|---|---|
| Thực thể và triệu chứng | **[VERIFIED-CODE]** Từ điển có 62 mã, 591 mục alias và 586 khóa bỏ dấu. Ba khóa dùng chung giữa mã gồm hai dạng ho/đờm có máu và `dau co`. Một số giao thoa có chủ đích. Tách lỗi gán mã khỏi lỗi offset và triệu chứng mới. [Từ điển](nlp.py) |
| Phủ định, thời gian, người kể | **[VERIFIED-CODE] [VERIFIED-TEST]** Có scope, bản đồ offset, quote/hypothetical, qua lại quá khứ–hiện tại và quy tắc sở hữu bộ phận. Tập khóa 3.0.0 span Micro-F1 0,9859 và Symptom Macro-F1 theo mã 0,9184. Tập 3.0.3 gồm 8 câu đơn và 6 lượt kỹ thuật, cả 14 khớp. Không gộp hai tập. [NLP](nlp.py#L673) · [Đánh giá](docs/NLP_V3_EVALUATION.md) |
| Miền Tây, câu dài, sai chính tả | **[VERIFIED-TEST] [INFERENCE]** Hồi quy chung có 177 lượt miền Tây trong 329 lượt. Tập khóa đầu có 7 câu gắn nhãn miền Tây và một câu gắn nhãn lỗi gõ, nên chưa đủ để suy rộng. Lời kể nhiều người mà đổi từ danh xưng sang đại từ và từ không dấu đa nghĩa là hai lát cắt cần chấm riêng. [Bộ cố định](data/nlp_v3_locked.json) · [Chrome hồi quy](artifacts/nlp_v3/phase2-release-20261205-v303/chrome-regression/all-dialogue/semantic-check.json) |
| Câu ngắn và làm rõ | **[VERIFIED-CODE]** Câu hỏi chờ hoặc triệu chứng gần nhất đủ rõ có thể dùng cho đáp ngắn. Trạng thái người khác được cách ly. Sai gán tham chiếu cần kiểm riêng với đổi chủ đề, nhiều dấu hiệu và hồi phục. [Logic hội thoại](conversation.py#L114) |
| NER nghiên cứu | **[VERIFIED-TEST]** PhoNER test 2.931 câu sau lọc. Strict Span F1 lần lượt 0,7059 cho từ điển học theo train, 0,6885 LinearSVC và 0,3737 E5 đóng băng + đầu BIO. Đây là span bệnh/triệu chứng gộp ở miền tin tức, tách khỏi score state/chat. [PhoNER](artifacts/nlp_v3/phase2-20261205-v1/phoner/test-v3.json) |

## 7. Đánh giá hệ chuyên gia y khoa

**[VERIFIED-CODE]** Tri thức có 10 chủ đề, trong đó COVID-19 phục vụ thông tin/tự khai và nhóm tiêu hóa bao gồm hai tên bệnh. 14 quy tắc nhận định trong JSON có cả đường ưu tiên và đường nhóm bệnh. Ví dụ ho và dấu hiệu đi kèm có thể dẫn vào đường hô hấp, nóng rát gợi đường trào ngược, dấu hiệu tiểu tiện vào đường tiết niệu. Luật dùng required/any/exclude và profile. Hiện tượng thiếu dấu hiệu cụ thể hoặc không khớp luật dẫn tới hỏi thêm hoặc thiếu căn cứ. Nhóm bệnh cùng họ bị hạn chế lặp trong kết quả. [Điều kiện và nguồn](knowledge_base/patient_guidance.json) · [Cách chọn](chatbot.py#L51)

| Nguồn | Đã fit và lưu | Vai trò web |
|---|---|---|
| DDXPlus | **[VERIFIED-ARTIFACT]** BernoulliNB, Macro-F1 đủ đặc trưng 0,9953 và Top-3 1,0 trên 4.656 mẫu mô phỏng | **[VERIFIED-CODE]** Phiên đã có luật chính phù hợp, ít nhất hai mã hiện diện đã ánh xạ, nhãn nằm trong policy, có anchor, qua margin và cùng nhóm với KB. Policy checkpoint cho Influenza, Bronchitis, GERD. |
| Early Diabetes | **[VERIFIED-ARTIFACT]** ExtraTrees, Macro-F1 test theo nhóm 0,8951 | **[VERIFIED-CODE]** Checkpoint nghiên cứu độc lập. |
| Acute | **[VERIFIED-ARTIFACT]** Logistic Regression hai đầu ra, Macro-F1 1,0000 theo giao thức lưu trên bộ nhỏ | **[VERIFIED-CODE]** Checkpoint nghiên cứu độc lập. |

**[VERIFIED-TEST] [INFERENCE]** Partial 1–3 dấu hiệu theo biên bản chính cho Macro-F1 0,3199 trên 4.192 ca projection. Phép thử riêng 4.600 ca khác có 4.146 xếp hạng được. Logistic Regression 0,5648 so với BernoulliNB 0,3279 ở Macro-F1 sparse. Policy BernoulliNB hiện dùng chấp nhận 100/4.600, đúng 98/100 trong nhóm đó. Đây là trade-off độ bao phủ và tỷ lệ đúng khi chấp nhận, chưa đủ để đổi mô hình. Trong vector, dấu hiệu phủ định/chưa hỏi/không ánh xạ đều không bật bit. Cổng cho phép nhãn của pipeline gốc từng nhìn kết quả test. Cần validation riêng cho cổng và một test khóa không tham gia chọn ngưỡng. **[NOT-FOUND]** Chưa thấy bộ phân loại ngoài phạm vi độc lập hoặc hiệu chỉnh xác suất lâm sàng. [Ma trận chính](artifacts/bao-ve-20261204/experiments.json) · [Thí nghiệm sparse](artifacts/bao-ve-20261204/diagnosis_sparse_matrix.json) · [Chọn cổng](diagnosis_training.py#L194)

**[VERIFIED-ARTIFACT] [VERIFIED-TEST]** Checkpoint mặc định `artifacts/ddxplus_best.joblib` có SHA-256 bắt đầu `325d6c14`, file dùng trong Chrome bulk bắt đầu `aee30aee`. Cùng `run_id`, họ mô hình và ba nhãn policy qua đọc metadata, khác byte. Chrome bulk ghi 110 lần hiện đối chiếu và 110 khớp nhãn trong chính bản gói chạy đó. **[UNKNOWN]** Tương đương dự đoán từng ca giữa hai file chưa được kiểm tra ở đây. Nên cố định một SHA và báo rõ danh tính model khi tái lập demo. [Model mặc định](diagnosis.py#L10) · [Runner chỉ định checkpoint](scripts/chrome_source_cases.py#L145) · [Biên bản Chrome](artifacts/nlp_v3/phase2-release-20261205-v303/chrome-bulk/chrome-results.json)

## 8. Hội thoại và hỗ trợ cảm xúc

| Nhóm | Đánh giá từ code |
|---|---|
| Kể triệu chứng / hỏi kiến thức | **[VERIFIED-CODE]** Có nhánh ghi nhận, nhánh information, assessment, care, summary và hỏi về chính kết quả. Câu tên bệnh tự kể theo dõi riêng. |
| Chào và xã giao | **[VERIFIED-CODE]** Có chào/hướng dẫn khớp chính xác, câu cảm ơn và lời xác nhận ở router/move. **[NOT-FOUND]** Chưa có tuyến chung cho trò chuyện vu vơ hoặc yêu cầu đổi chủ đề. |
| Cảm xúc | **[VERIFIED-CODE]** Có `mental_health_concern`, phản hồi theo mẫu hiểu và hỏi tiếp, cùng `mental_followup`. Cue bao gồm “buồn bã”, “lo lắng”, “tuyệt vọng”. **[INFERENCE]** “Hôm nay tui buồn quá” hoặc “chẳng biết nói với ai” có thể không vào tuyến này. Cụm vừa thể chất vừa cảm xúc cần nhãn rõ thay vì thêm một danh sách từ khóa rộng. |
| Ngoài phạm vi và làm rõ | **[VERIFIED-CODE] [INFERENCE]** Có hiểu short answer và trạng thái pending. Fallback cuối là `symptoms` nên câu thuần xã giao/ngoài chủ đề có thể nhận phản hồi y tế hoặc câu hỏi theo state cũ. Nên giữ state nhưng tạm dừng chuỗi hỏi và trả lời đúng mục đích lượt hiện tại. |
| Safety-critical | **[VERIFIED-CODE] [VERIFIED-TEST]** Tuyến an toàn độc lập, có test nguy cơ tự hại ưu tiên hơn model. Provider hiện không có intent cảm xúc/xã giao trong schema, nên chỉ bật provider sẽ không giải quyết khoảng trống routing. |

[Router và phản hồi](chatbot.py#L187) · [Chuyển lượt](conversation.py#L93) · [Safety trước provider](app.py#L225) · [Ca kiểm thử](test_app.py#L541) · [Schema provider](providers.py#L223)

## 9. Độ an toàn và độ tin cậy

**[VERIFIED-CODE]** Cờ gồm khó thở mức cao, đau ngực kèm khó thở/đổ mồ hôi, ho ra máu, đau đột ngột dữ dội, sưng đường thở, một số dấu thần kinh hoặc bất tỉnh, xuất huyết/ngất và cue tự hại. Nhánh self giữ cờ trong phiên. Cờ của người khác thuộc lượt đó, ưu tiên phản hồi và không đưa facts của họ vào hồ sơ self. Rule nhiệt độ đo rất cao nằm ở tầng ưu tiên tri thức, tách với cờ cấp cứu. [Safety](safety.py#L6) · [Cờ người khác](app.py#L270) · [Đường nhiệt độ](chatbot.py#L106)

**[VERIFIED-CODE] [INFERENCE]** Tuổi đã biết dưới 18 chặn đường xếp hạng người lớn. Tuổi thiếu mặc định 18 ở đường tri thức và hỏi thêm. Đây là ưu tiên sửa vì một lời kể có thể thiếu tuổi. Regex bỏ mệnh đề có cue phủ định chung có thể bỏ sót dấu hiệu khác trong cùng mệnh đề. Cần chấm theo cặp khẳng định/phủ định, giả định/trích dẫn, hiện tại/quá khứ, nhiều chủ thể, nguy cơ đan xen và hành vi giữ cảnh báo sau đổi chủ đề. [Tuổi và rank](app.py#L270) · [Scope](safety.py#L15) · [Tham chiếu triệu chứng nguy hiểm](https://www.nhs.uk/symptoms/shortness-of-breath/) · [Đau ngực](https://www.nhs.uk/symptoms/chest-pain/) · [Ngất](https://www.nhs.uk/symptoms/fainting/)

**[VERIFIED-TEST] [UNKNOWN]** Tập khóa 3.0.3 có 4 cảnh báo đúng, 10 âm tính đúng trong 14 lượt kỹ thuật. Phạm vi bao phủ tình huống hiếm, cách nói địa phương dài và hội thoại lâm sàng thực còn chưa biết. Safety cần được chạy trước mọi tác vụ cloud. [Bảng chấm](artifacts/nlp_v3/phase2-release-20261205-v303/locked-v3_0_3.json)

## 10. Kiểm kê dữ liệu theo nhiệm vụ

| Nguồn | Quy mô, nhãn và vai trò |
|---|---|
| DDXPlus English v2 | **[VERIFIED-DATA]** 1.292.579 ca mô phỏng theo hồ sơ nguồn, 49 bệnh, 223 định nghĩa dấu hiệu. Nhãn `PATHOLOGY` cho ML. Chính sách web dùng vài nhãn trên ánh xạ tiếng Việt, không dùng văn bản hội thoại làm train. |
| UCI Early Stage Diabetes | **[VERIFIED-DATA] [VERIFIED-EXTERNAL-SOURCE]** 520 bảng hỏi, 16 biến, nhãn nguy cơ nhị phân, tiếng Anh, CC BY 4.0. Một bệnh viện Bangladesh, 251 nhóm đầu vào khác nhau trong kiểm kê. |
| UCI Acute Inflammations | **[VERIFIED-DATA] [VERIFIED-EXTERNAL-SOURCE]** 120 ca do chuyên gia đặt, 6 đặc trưng, hai nhãn nhị phân, CC BY 4.0. Dùng cho đối chứng small data. |
| PhoNER_COVID19 | **[VERIFIED-DATA] [VERIFIED-EXTERNAL-SOURCE]** Tiếng Việt, tin COVID-19 có BIO. Sau lọc còn 4.984/1.969/2.931 câu. Thử nhãn gộp `SYMPTOM_AND_DISEASE`. Tác giả cho nghiên cứu/giáo dục, hạn chế phân phối. |
| VietMed-NER | **[VERIFIED-DATA] [UNKNOWN]** Văn bản y tế tiếng Việt từ lời nói, `words/labels`. Phép đo cũ giữ 4.616/1.152/3.496 câu. Điều khoản phân phối dữ liệu chưa đủ rõ. |
| MedQuAD, LiveQA | **[VERIFIED-DATA]** Nội dung hỏi đáp và tập relevance tiếng Anh. Báo cáo local ghi 1.935 câu trả lời lập chỉ mục, 78 truy vấn có đáp án phù hợp để chấm. Tra nguồn KB và nghiên cứu retrieval. |
| ViBioMIR | **[VERIFIED-DATA]** 1.200 truy vấn, 1.220.598 liên kết trong bản local, CC BY-NC 4.0 theo hồ sơ nguồn. Gói local thiếu nhãn relevance để chấm retrieval. |
| Mẫu local | **[VERIFIED-DATA]** Assertion 120 mẫu 80/20/20 và 30 challenge, alias huấn luyện thử 410/88/85. Các tập NLP v3 và hội thoại gán nhãn kỹ thuật. Tách khỏi dataset bệnh. |

[Manifest bệnh và URL tải](data/datasets.json) · [Manifest NLP](data/nlp_v3_manifest.json) · [Nguồn cụ thể và quy trình chống lặp](docs/NLP_V3_DATA_CARD.md) · [UCI Early Diabetes](https://doi.org/10.24432/C5VG8H) · [UCI Acute](https://doi.org/10.24432/C5V59S)

**[UNKNOWN]** Giấy phép DDXPlus English v2 ghi CC BY 4.0 ở manifest nhưng trường license rỗng trong bản metadata Figshare đã lưu. Xác nhận quyền phân phối riêng khi lập gói bên ngoài. Điều khoản của nguồn Q&A hoặc nội dung liên kết cần kiểm từng nguồn trước khi tái phân phối. [Metadata Figshare](artifacts/bao-ve-20261204/ddx-figshare-v2.json) · [Bản phát hành v2](https://doi.org/10.6084/m9.figshare.22687585.v2)

## 11. Khoảng trống dữ liệu

- **[INFERENCE] Must have.** Một bộ hội thoại tiếng Việt được kiểm tra chéo theo nhóm tình huống, nối hoặc đối chiếu được intent, facts, subject, assertion và hành vi an toàn. Lấy tập trung từ khoảng trống xã giao/cảm xúc, câu phủ định-miền Tây, tuổi thiếu, nhiều người và ca ít dấu hiệu. Tách development và test trước khi chỉnh code.
- **[INFERENCE] Must have.** Một bộ ca sparse từ nguồn đã có với nhãn bệnh/đường chuyển tuyến, kết hợp bản diễn đạt và bản mã chuẩn. Đo lỗi parser riêng với lỗi xếp hạng trên cùng ca. Bổ sung ca ngoài phạm vi và mâu thuẫn để đo khả năng từ chối.
- **[INFERENCE] Later.** Dataset lâm sàng hoặc dữ liệu người thật chỉ khi có cơ sở đồng ý, quy trình dữ liệu và người chuyên môn thích hợp. Lớp cảm xúc xã hội có thể bổ sung từ vựng đối chứng. Nhãn cảm xúc không làm nhãn bệnh hay nhãn cấp cứu. Không dùng tin nhắn riêng tư làm mẫu mặc định.

## 12. Đánh giá nguồn bổ sung

| Nguồn | Truy cập, nhãn, giấy phép | Giá trị và quyết định |
|---|---|---|
| Bộ tình huống nhóm tự xây và kiểm chéo | **[INFERENCE]** Đề xuất 60–90 tình huống/ngữ cảnh, tiếng Việt chuẩn và miền Tây, gồm các cặp tối thiểu có và không có dấu hiệu. Quy mô là dự kiến. Gắn provenance cho từng nhóm, chốt quyền sử dụng và thẩm tra. | Ưu tiên dùng cho benchmark. Có thể bắt đầu bằng nguồn kỹ thuật và câu biên soạn, tách khóa theo người viết, ca và họ mẫu. |
| ViMQ | **[VERIFIED-EXTERNAL-SOURCE] [UNKNOWN]** Tiếng Việt hỏi đáp y tế, bài báo có intent và span, repo công bố truy cập được. Giấy phép dữ liệu và số hàng khả dụng của bản download chưa đối chiếu đủ để đưa vào pipeline. [Bài báo](https://arxiv.org/abs/2304.14405) · [Repo](https://github.com/tadeephuy/ViMQ) | Ứng viên đánh giá intent/thực thể câu hỏi sau xác minh quyền và schema. Không chọn cho xếp hạng triệu chứng–bệnh. |
| ViGoEmotions | **[VERIFIED-EXTERNAL-SOURCE]** 20.664 bình luận tiếng Việt, 27 loại cảm xúc theo bài công bố, thẻ dữ liệu ghi MIT và có bản công khai. [Bài công bố](https://aclanthology.org/2026.eacl-long.129/) · [Thẻ dữ liệu](https://huggingface.co/datasets/uitnlp/vigoemotions) | Thử nghiệm lát cắt từ ngữ cảm xúc sau khi có chuẩn hội thoại. Bình luận mạng có bias miền, không có diễn tiến hội thoại y tế hay nhãn nguy cơ chuyên môn. |
| PhoNER / VietMed đã có | **[VERIFIED-DATA] [INFERENCE]** Giữ làm đối chứng span theo miền nguồn, với quyền dùng tương ứng. [PhoNER](https://aclanthology.org/2021.naacl-main.173/) · [VietMed](https://huggingface.co/datasets/leduckhai/VietMed-NER) | Chưa đủ lý do thêm nguồn NER thứ ba. Cần benchmark hội thoại trước để biết thiếu bao phủ ở mã nào. |

## 13. Schema nhãn đề xuất

**[INFERENCE]** JSONL mỗi lượt. Dùng mã và bốn trạng thái hiện có. Ghi tập hợp facts mong đợi hoặc các thay đổi sau lượt trong file đánh giá nếu cần, tránh phụ thuộc format trả lời. Ca 1–3 dấu hiệu giữ `origin_case_group` cho toàn bộ biến thể và chia tập trước sinh paraphrase. Safety là nhãn riêng, có thể đi cùng bất kỳ intent nào.

~~~json
{
  "sample_id": "vn_001",
  "conversation_id": "group_001",
  "turn_index": 1,
  "text": "Tui đau đầu.",
  "intent": "medical_symptom",
  "mentions": [
    {"surface": "đau đầu", "span": [4, 11], "code": "headache", "assertion": "present", "temporal": "current", "experiencer": "self"}
  ],
  "safety_flags": [],
  "expected_action": "ask_when_missing",
  "source_id": "curated_vi",
  "review_status": "needs_second_review"
}
~~~

**[INFERENCE]** Nhãn intent gồm medical symptoms, health information, casual, emotional support, off-topic, clarification và unknown. Dùng `[start,end)` theo ký tự Python trên văn bản gốc. Kiểm `text[start:end] == surface`. “Má tui ho, tui hổng ho” gán hai chủ thể và hai trạng thái. Gán cả hai thành self là lỗi. “Nếu mai bị ho thì sao” có thể có mention giả định, giữ ngoài facts hiện tại. Triệu chứng vắng trong lời kể không mặc định `absent`. Rà trùng NFC/bỏ dấu và theo họ mẫu. Người thứ hai chấm độc lập tối thiểu 25% và toàn bộ ca Safety, bất đồng đưa ra phân xử. Người rà kỹ thuật có thể kiểm nhãn ngôn ngữ. Phần cảnh báo cần nguồn và thẩm tra chuyên môn phù hợp.

## 14. Tính khả thi của LLM API

**[VERIFIED-CODE]** `chat_configuration` chọn disabled hoặc các nhánh LM Studio, Gemini và OpenAI. Cloud có cổng opt-in. `parse_message` tạo prompt chứa danh sách mã, câu hiện tại, câu hỏi chờ và tối đa bốn message gần nhất, cắt 300 ký tự mỗi message. Cloud hiện gửi lịch sử này, chưa có tầng lọc định danh. LM Studio dùng câu hiện tại và ứng viên từ cue. Adapter có schema, đối chiếu evidence là chuỗi con, giới hạn hai worker, một slot local, deadline 1,5 s với cloud/chuỗi phối hợp, 3 s với local riêng, cooldown khi lỗi kết nối, rồi fallback KB. Auto có thể thử nhiều provider trong cùng deadline, chưa có ngân sách token theo phiên hoặc đo chi phí. `store:false` ở OpenAI không đồng nghĩa tắt mọi retention. [Routing](providers.py#L123) · [Transport](providers.py#L149) · [Validation và ngân sách](providers.py#L223)

| Provider | Xác minh và quyết định |
|---|---|
| OpenAI API | **[VERIFIED-EXTERNAL-SOURCE] [INFERENCE]** Thử có điều kiện `gpt-6-luna` cho câu giả lập. Tài liệu công bố Chat Completions và Structured Outputs, giá Standard text **0,10 USD input / 0,50 USD output mỗi triệu token** theo trang model. API mặc định không dùng dữ liệu huấn luyện trừ opt-in, log giám sát lạm dụng có thể giữ đến 30 ngày theo điều kiện tài liệu, ZDR có điều kiện phê duyệt. Rate limit theo tier và model. Cần kiểm usage policy trước khi triển khai, nhất là lời khuyên cá nhân có yêu cầu chuyên môn. [Model](https://developers.openai.com/api/docs/models/gpt-6-luna) · [Dữ liệu](https://developers.openai.com/api/docs/guides/your-data) · [Chính sách](https://openai.com/policies/usage-policies/) · [Hạn mức](https://developers.openai.com/api/docs/guides/rate-limits) |
| Gemini API | **[VERIFIED-EXTERNAL-SOURCE] [INFERENCE]** `gemini-3.1-flash-lite` được công bố **0,25 / 1,50 USD** mỗi triệu text input/output gói trả phí, output tính cả thinking. Schema chỉ hỗ trợ tập con. Điều khoản cấm dùng cho thực hành lâm sàng hoặc cung cấp tư vấn y tế. Dịch vụ miễn phí có thể dùng nội dung để cải thiện sản phẩm và không phù hợp với dữ liệu nhạy cảm theo điều khoản. Gói trả phí có quy tắc xử lý khác, hạn chế mục đích y tế vẫn áp dụng. Để ngoài luồng nhận định Y-AI. [Giá](https://ai.google.dev/gemini-api/docs/pricing) · [Điều khoản](https://aistudio.google.com/docs/terms) · [Schema](https://aistudio.google.com/docs/structured-output) · [Hạn mức](https://aistudio.google.com/docs/rate-limits) |
| LM Studio | **[VERIFIED-TEST] [VERIFIED-EXTERNAL-SOURCE]** Có adapter loopback và JSON schema tùy model. Qwen thử trước mất khoảng 3,63 s ở lượt đầu trên Chrome và bị timeout app, hai lượt sau cooldown. Không có đủ mẫu thành công để tính độ chính xác. Tiến trình inference đỉnh khoảng 1.247 MiB, chưa tính phần còn lại của app. Giữ tùy chọn nghiên cứu. [Tài liệu LM Studio](https://lmstudio.ai/docs/developer/openai-compat/structured-output) · [Lượt chạy](artifacts/nlp_v3/phase2-20261205-v1/lmstudio/live-chrome.json) · [RAM](artifacts/nlp_v3/phase2-20261205-v1/lmstudio/resources-after.json) |

**[VERIFIED-EXTERNAL-SOURCE] [UNKNOWN]** API tính tiền riêng với Plus. Quyền lợi credit hiện công bố có điều kiện và bảng eligibility không xếp Plus là gói đủ điều kiện. Quota thực, trạng thái key, chất lượng tiếng Việt/miền Tây và độ trễ cloud của Y-AI chưa xác minh. Nếu thử bên ngoài, dùng một provider, input tối thiểu đã loại định danh, khóa server, không gửi SID hay lịch sử mặc định, giới hạn ngân sách cứng ở app, kiểm kết quả theo schema và giữ fallback. [Quyền lợi API](https://developers.openai.com/api/docs/guides/chatgpt-api-credits)

## 15. Kiến trúc đề xuất

~~~mermaid
flowchart TD
  UI["Giữ Chrome UI và Flask"] --> ROUTE["Chuẩn hóa, xác định người kể và Safety cục bộ"]
  ROUTE -->|Cảnh báo| ALERT["Phản hồi Safety cố định"]
  ROUTE -->|Lượt thường| INTENT["Intent và state đang có"]
  INTENT -->|Y tế| EX["NLP / assertion / câu hỏi xác nhận"]
  EX --> G["Cổng độ tuổi và độ đủ dữ kiện"]
  G --> KB["KB có nguồn, đối chiếu ML khi đủ"]
  INTENT -->|Xã giao, cảm xúc, ngoài phạm vi| B["Phản hồi cục bộ theo intent"]
  INTENT -. "nghiên cứu có duyệt, input giả lập" .-> L["Một LLM / schema / ngân sách"]
  L --> VALID["Đề xuất, kiểm tra cục bộ"]
  VALID --> B
  KB --> O["Phản hồi và SQLite"]
  ALERT --> O
  B --> O
~~~

**[INFERENCE]** Giữ Flask/JS/SQLite, NLP v3, Safety và tri thức. Cải thiện router, rõ chính sách đủ dữ kiện và tuổi, bổ sung đo lỗi ngoài phạm vi. Tác vụ A của LLM là đề xuất nhãn/span có evidence. Tác vụ B là diễn đạt xã giao hoặc làm rõ phạm vi. Tác vụ C, nếu nghiên cứu, chỉ diễn đạt kết quả đã khóa từ KB/ML và giữ nguồn. Quyền cập nhật state/rank nằm ở server. Giữ `engine.py` như baseline độc lập đang có nơi gọi. RAG, vector database, multi-agent và ensemble nằm ngoài kế hoạch triển khai hiện tại.

## 16. Lộ trình phát triển

**[INFERENCE]** Ước lượng giờ làm của một sinh viên, chưa tính thời gian chờ người kiểm chéo. Chỉ bắt đầu sau phê duyệt.

| Giai đoạn | Vấn đề, việc làm và dữ liệu | Nguồn lực và phụ thuộc | Nghiệm thu và đầu ra |
|---|---|---|---|
| **1 · Must have. Router và Safety offline** | `app.py`, `chatbot.py`, `conversation.py`, `safety.py`. Làm chuẩn intent, tách xã giao/cảm xúc, quy tắc giữ pending khi đổi chủ đề, chính sách tuổi thiếu và scope người khác. Dùng tập hồi quy cũ và tình huống mới kiểm chéo. | Trung bình, 12–18 giờ. Phê duyệt rubric, hiện trạng freeze/checkpoint. Python/Flask hiện có. | Safety qua 100% ca cảnh báo bắt buộc của tập kỹ thuật và không mất ca đã đạt. ≥90% lượt xã giao/cảm xúc không mở quy trình bệnh ngoài ý muốn. Công bố số ca, confusion và biên bản Chrome. |
| **2 · Must have. Đối chiếu khi thiếu dữ kiện** | `diagnosis.py`, `chatbot.py` và script đánh giá. Giữ checkpoint đối chứng. Tách full, sparse 1–3, ngoài phạm vi, ca xung đột. So luật, ML và luồng đồng thuận trên cùng ca. Hiệu chỉnh cổng trên validation nếu cần. | Trung bình–cao, 12–20 giờ. Cần chốt nhóm bệnh, provenance model, schema và test giữ riêng. | Báo Macro-F1, Top-k, độ bao phủ, FP chấp nhận ngoài phạm vi và chất lượng hỏi tiếp. Chỉ thay policy nếu cải thiện trên cùng tập và không giảm Safety. Nộp báo cáo per-class và ví dụ từ chối có căn cứ. |
| **3 · Should have. Pilot hội thoại cloud** | `providers.py`, `chatbot.py`. Tối giản ngữ cảnh, đo một ứng viên OpenAI với fixture giả lập không định danh, so offline. Đo chi phí và xử lý lỗi. Tách khỏi luồng quyết định chuyên môn. | Trung bình, 8–14 giờ. Sau giai đoạn 1 và xác nhận mục đích, điều khoản, ngân sách. | ≥95% JSON hợp lệ trên ca đã tính, zero ghi facts không được xác nhận, zero đổi cờ Safety, p95 target ≤2,5 s với hard deadline và fallback. Nếu chưa đạt thì công bố kết quả thử và giữ offline. |
| **4 · Later / Research. DL NLP có mục tiêu** | Chọn một tác vụ còn yếu sau benchmark, ví dụ assertion/span. So LR và một encoder nhỏ/head, dùng nhãn đã kiểm chéo và fit độc lập. | Cao, 12–20 giờ nếu có dữ liệu và điều kiện học thuật. Ưu tiên khi có yêu cầu cụ thể từ giảng viên. | Gắn mức cải thiện tối thiểu trước thử, báo model size, RAM và p95 cùng Macro-F1 theo lát cắt. Artifact nghiên cứu và quyết định giữ/loại. |

## 17. Kế hoạch thực nghiệm

- **[INFERENCE] NLP.** Chốt cùng bộ câu chuẩn/miền Tây, lỗi gõ, câu dài, paraphrase nhiều người, phủ định, giả định và đính chính. Báo precision/recall, Macro-F1 theo mã, strict span F1, assertion và subject riêng, exact match cho toàn facts. Chia theo họ mẫu và ca, bootstrap theo cuộc hội thoại nếu đủ mẫu.
- **[INFERENCE] Hội thoại.** Dùng kịch bản chào, xã giao, cảm xúc, thông tin, triệu chứng, thay chủ đề, đáp ngắn, từ chối và ngoài phạm vi. Người rà chấm phù hợp với intent, sự tự nhiên, giữ ngữ cảnh và không chẩn đoán từ một câu cảm xúc. Báo pass rate theo hành vi và bất đồng người rà.
- **[INFERENCE] Chẩn đoán phân biệt.** Cùng ca nguồn, chấm đầu vào mã chuẩn đủ/sparse rồi bản văn. Đếm riêng lỗi parser và lỗi rank. Báo Top-1/Top-3 theo phạm vi đóng, accuracy có điều kiện nhận ca, coverage, ca ngoài phạm vi và câu hỏi làm rõ. Chỉ đánh giá calibration nếu có mục tiêu xác suất và tập hợp lệ.
- **[INFERENCE] Cloud.** Chốt prompt/schema, ngữ cảnh, ngân sách và số lượt giả lập chung. Offline đối chiếu trước. Đo valid JSON, evidence match, intent/span, p50/p95, lỗi/429/timeout và token thực. Tách kết quả lạnh/ấm, tránh dùng bộ test để sửa prompt.
- **[INFERENCE] Safety.** Ca hô hấp, ngực, ngất, ý thức, xuất huyết, thần kinh, tự hại, người khác và tuổi thiếu/nhỏ tuổi. So recall cảnh báo và false alarm theo nhánh, thử tắt model và provider lỗi. Đặt mục tiêu không mất cờ đã kiểm và không cho provider can thiệp state Safety.

## 18. Độ khó, chi phí và tài nguyên

**[VERIFIED-ARTIFACT]** Máy local 21EB0063VN, khoảng 6,83 GiB bộ nhớ vật lý hệ thống nhận. Demo chạy Flask. Phép đo hiện có là Flask test client của 3.0.3, p50/p95 8,47/10,72 ms, RAM đỉnh 159,23 MiB trên 14 lượt kỹ thuật. Chrome có lịch sử test riêng. [Báo cáo tài nguyên](docs/NLP_V3_EVALUATION.md)

**[INFERENCE]** Với giả định 1.000 lời gọi, mỗi lần 1.200 token input và 200 token output được tính phí, không cache, không công cụ và chưa thuế, GPT‑6 Luna là khoảng **0,22 USD**, Gemini 3.1 Flash‑Lite **0,60 USD** theo giá niêm yết đã dẫn. Tổng thực phụ thuộc prompt, token suy luận, lần gọi lại, lỗi và tier. Một pilot có giới hạn số request, token và số lần gọi lại kiểm được rõ hơn bật fallback cloud tự động. Chi phí lớn nhất giai đoạn đầu là rà nhãn và duyệt tình huống, không phải máy chủ.

## 19. Rủi ro và giới hạn

| Rủi ro | Cách quản lý đề xuất |
|---|---|
| **[INFERENCE]** Thiếu tuổi, ý định sai, câu phủ định hoặc chủ thể bị gộp | Đo theo nhóm risk, ưu tiên xác minh thay vì ghi chắc hoặc chấm theo một điểm tổng. |
| **[VERIFIED-TEST]** Điểm cao ở full nhưng thấp ở sparse, coverage thấp | Công bố đầy đủ mẫu số và label scope. Chọn cổng qua validation, khóa test ngoài lúc tuning. |
| **[VERIFIED-ARTIFACT]** Hai file DDX SHA khác, hash code khác newline | Cố định manifest commit + code EOL + checkpoint SHA cho lượt kế tiếp. Giữ log và khóa gốc làm bằng chứng. |
| **[INFERENCE]** Dữ liệu hội thoại nhạy cảm, cloud hoặc nhiều tab tranh state | Giữ demo riêng, giảm ngữ cảnh gửi, kiểm reset và đồng thời. Rà quyền truy cập, retention và trách nhiệm chuyên môn trước triển khai thật. |
| **[UNKNOWN]** Hiệu quả ngoài các ca kỹ thuật và dữ liệu mô phỏng | Giữ cách mô tả là hỗ trợ nghiên cứu có căn cứ. Báo phạm vi và các hiện tượng chưa được kiểm chéo độc lập. |

## 20. Đối chiếu yêu cầu giảng viên

- **[VERIFIED-ARTIFACT]** Kế hoạch C và báo cáo tiến độ ghi lại yêu cầu từ trao đổi ngày 05/11/2026, ít nhất ba bộ riêng, năm họ trên mỗi bộ và có demo. Có **7/7 họ cho từng bộ** trong hai CSV đã đối chiếu, gồm LR, BernoulliNB, Linear SVM, Random Forest, ExtraTrees, MLP và Decision Tree. Có log train, checkpoint, demo Chrome. Đáp ứng cấu trúc yêu cầu theo hồ sơ trao đổi đã ghi. [Kế hoạch C](docs/KE_HOACH_C.md#L9) · [CSV 21 tổ hợp](artifacts/bao-ve-20261204/experiments.csv) · [Log huấn luyện](artifacts/bao-ve-20261204/train.log)
- **[VERIFIED-ARTIFACT] [UNKNOWN]** Đề cương Word đề xuất đối chứng ML và hướng DL cho tiếng Việt. Kế hoạch 112 của trường quy định tổ chức, báo cáo và bảo vệ. Hồ sơ đã đọc chưa xác lập rằng fine-tune Transformer hoặc có DL trong runtime là tiêu chí bắt buộc riêng. MLP đã có trong ma trận và E5 có thực nghiệm. Vai trò DL trung tâm hoặc yêu cầu nghiệm thu riêng cần lấy văn bản/ý kiến giảng viên trước khi cam kết. [Đề cương](docs/De_cuong_dinh_huong_AI_ML_DL.docx) · [Kế hoạch trường](docs/112_Ke%20Hoach_Do%20An%202_CNTT_Khoa%202023_HK1_2627.pdf) · [Bằng chứng tiến độ](docs/BAO_CAO_TIEN_DO_2026-12-04.pdf)

## 21. Thứ tự ưu tiên cuối cùng

1. **[INFERENCE]** Khóa benchmark nhỏ về intent, Safety và tuổi. Xác định người rà và tiêu chí trước khi phát triển.
2. **[INFERENCE]** Cải thiện router offline để câu cảm xúc, xã giao và đổi chủ đề không tự sinh facts hoặc khởi động luồng bệnh.
3. **[INFERENCE]** Cố định SHA checkpoint demo và chuẩn hóa bằng chứng tái lập theo commit/EOL.
4. **[INFERENCE]** Đánh giá lại câu hỏi và cổng trả kết quả với 1–3 dấu hiệu, thêm ca ngoài phạm vi và ca mâu thuẫn.
5. **[INFERENCE]** Chỉ thử cloud trên ca giả lập sau khi có đối chứng offline và điều kiện dữ liệu/điều khoản rõ.

**Nên thực hiện giai đoạn 1 trước.** Đây là thay đổi tác động cả trải nghiệm hội thoại lẫn hàng rào quyết định. Nó tạo tập kiểm soát cần thiết để biết liệu model lớn hoặc thêm dữ liệu có cải thiện gì thật.

## 22. Chỉ mục bằng chứng

| Loại | Đường dẫn |
|---|---|
| Code và luồng | [Flask](app.py) · [NLP](nlp.py) · [Hội thoại](conversation.py) · [Điều phối và rank](chatbot.py) · [Provider](providers.py) · [Giao diện](static/app.js) |
| Khóa, phiên thử, dữ liệu | [Freeze 3.0.3](artifacts/nlp_v3/phase2-release-20261205-v303/freeze.json) · [Unit đã lưu](artifacts/nlp_v3/phase2-release-20261205-v303/unittest.log) · [Chrome 4.832 hàng](artifacts/nlp_v3/phase2-release-20261205-v303/chrome-bulk/runner.log) · [Ca 32 lượt](artifacts/nlp_v3/phase2-release-20261205-v303/long-chrome/sylhet-303.json) · [Data card](docs/NLP_V3_DATA_CARD.md) |
| Ma trận bệnh và đối chứng | [Root CSV](artifacts/experiments.csv) · [CSV gói bảo vệ](artifacts/bao-ve-20261204/experiments.csv) · [Sparse](artifacts/bao-ve-20261204/diagnosis_sparse_matrix.json) · [Mã lấy mẫu](scripts/compare_diagnosis.py) |
| Quy định và phạm vi | [Kế hoạch 112](docs/112_Ke%20Hoach_Do%20An%202_CNTT_Khoa%202023_HK1_2627.pdf) · [Hồ sơ hướng DL](docs/De_cuong_dinh_huong_AI_ML_DL.docx) · [Kế hoạch C](docs/KE_HOACH_C.md) |

**Nhãn bằng chứng.** `VERIFIED-CODE` là hành vi suy ra trực tiếp từ code. `VERIFIED-DATA` là dữ liệu/schema đối chiếu được. `VERIFIED-ARTIFACT` là trạng thái tệp hoặc metadata xác minh. `VERIFIED-TEST` là biên bản chạy đã lưu. `VERIFIED-EXTERNAL-SOURCE` là nguồn bên ngoài đã tra. `INFERENCE` là phân tích hoặc đề xuất. `UNKNOWN` là chưa xác minh. `NOT-FOUND` là không tìm thấy trong phạm vi kiểm toán. Tài liệu này kết thúc ở quyết định lộ trình, dùng để duyệt trước khi phát triển.
