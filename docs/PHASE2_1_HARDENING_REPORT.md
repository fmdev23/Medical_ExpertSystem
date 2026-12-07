# Y-AI Phase 2.1 — Kiểm toán và ổn định hội thoại

## 1. Tóm tắt

Y-AI tiếp tục dùng Flask, SQLite, NLP tiếng Việt, Intent Router, luật và Bernoulli Naive Bayes. Những sửa đổi của Phase 2.1 tập trung vào người được nhắc đến, diễn tiến, đính chính và nội dung phản hồi. Lời kể có thể đính chính dấu hiệu mà vẫn giữ các thông tin khác. Các tình huống thiếu căn cứ vẫn có thể kết thúc ở việc hỏi rõ, hướng dẫn chung hoặc chuyển khám theo luật.

Mốc đầu ngày 07/12/2026 ở `D:\NCTU\AI\medical_expert_system` là `0e268a7426c1bd6b587bd49f0ffbb61026ec6340` trên `main`, working tree sạch. Mốc Phase 1 đối chiếu là `a1eafd9170e4ec9a4f86c574abf153e8a5cda5fa`. Mã Phase 2.1 nằm trong working tree để người dùng quản lý commit và push. Bằng chứng lưu tại `artifacts/phase2.1-hardening/20261207/`.

## 2. Kiểm kê và kiến trúc chạy thật

`inventory-baseline.json` ghi SHA-256, độ dài và cấu trúc của 109 tệp do Git quản lý. Kiểm toán đọc mã Python, JavaScript, template, dữ liệu khai báo, test, tài liệu ngữ cảnh, tài liệu NLP v2/v3, báo cáo Phases 1–2, manifest và metadata huấn luyện. Các binary được kiểm kê theo loại và vai trò. Nội dung chứng thực và khóa của môi trường nằm ngoài báo cáo.

Luồng web phân phiên theo tab, tách chủ thể và trích xuất mentions trước khi dựng facts tạm để chạy Safety. Intent Router định tuyến, cập nhật facts và profile, chạy lại Safety, xét tuổi và mức đủ căn cứ, rồi mới đánh giá Knowledge Base và đối chiếu BernoulliNB khi phù hợp. JSON/SSE hiển thị tin nhắn, facts, pending và kết quả. `/api/case` trả hồ sơ từ SQLite đã lưu; tóm tắt trong chat và bản xuất dùng cùng danh sách thời gian có thể quy cho từng dấu hiệu. Lượt liên quan đến người khác có thể cảnh báo cho đúng chủ thể, bảo toàn hồ sơ tự thân. Chrome thử nghiệm chạy với SQLite riêng và chặn request ngoài loopback.

`data/datasets.json` và `artifacts/bao-ve-20261204/experiments.csv` ghi 3 nguồn riêng × 7 họ thuật toán. DDXPlus dùng checkpoint BernoulliNB trong web để đối chiếu sau luật, với ba nhãn có thể hiển thị theo checkpoint hiện hành gồm viêm phế quản, trào ngược và cúm. UCI Early Diabetes dùng ExtraTrees và UCI Acute Inflammations dùng Logistic Regression trong nghiên cứu độc lập. Assertion LR có vai trò hỗ trợ câu chữ. Đối chiếu 11 hash cho các nguồn, checkpoint và bằng chứng huấn luyện cho kết quả trùng baseline, gồm SHA-256 DDXPlus `325d6c144f92c565768afecc48f2a911d343c76b02c7209001bb036c4093310c`. Các lỗi tái hiện thuộc xử lý ngôn ngữ, facts, chuyển tuyến hội thoại và render, nên Phase 2.1 sử dụng các model đã huấn luyện. [Kết quả hash](../artifacts/phase2.1-hardening/20261207/protected-hashes-release.json)

## 3. Phương pháp và phạm vi phủ

- **Historical regression** gồm unit/API, Phase 1, Phase 2, các bộ NLP v2/v3 đã khóa, hồi quy hội thoại và hàng nguồn. Giữ tiêu chí chấm cũ để so sánh được. Phase 2 đạt 133 lượt là điểm kiểm thử chủ yếu về facts, profile, tình huống, pending và cờ. Chỉ một phần nhỏ tiêu chí kiểm chữ của phản hồi.
- **Development** gồm 10 phiên, 28 lượt, chấm riêng cấu trúc và nội dung phản hồi. So sánh trước/sau trên cùng mẫu bằng commit local và bản Knowledge Base đúng phiên.
- **Exploratory** là thực hiện lượt trên Chrome có giao diện, xem câu trả lời, sidebar và hồ sơ, rồi chọn lời tiếp theo. Bao gồm câu một lượt, câu ngắn, chuỗi 3–10 lượt và chuỗi trên 20 lượt. Các lượt được dùng để sửa lỗi thuộc bằng chứng phát triển.
- **Final holdout** gồm 10 phiên, 26 lượt. SHA-256 fixture `9b090dede769385266213b40cc446830073284b070313ab4b7279f05c17b3cc5`. Nhóm không trùng với development. `holdout-seal.json` ghi lần khóa fixture. `freeze-first-open.json` ghi phiên bản trình chấm và mã trước lần mở đầu. Chỉnh cách nạp JSON benchmark trước khi chấm nhằm tránh lặp I/O; tiêu chí và fixture giữ nguyên. Lần mở đầu được lưu riêng.

| Phạm vi | Phương pháp và đối tượng |
|---|---|
| 62 mã danh mục | Ma trận parser cho nhãn hiển thị, khẳng định, phủ định, quá khứ, giả định và người khác. Câu mang nhãn hiển thị hữu ích để kiểm soát từ vựng nhưng một số nhãn là nhãn tiền sử hoặc nhãn rút gọn, không phải câu y khoa tự nhiên. |
| Bảy intent | Báo cáo Phase 1, ma trận intent Phase 2 và thử tự do qua Chrome. Đặc biệt kiểm cảm xúc đối chiếu tri giác thể chất, câu hỏi thông tin đối chiếu lời kể, và câu đáp ngắn đối chiếu xã giao. |
| Facts và assertion | Thử cả present, absent, resolved, unknown, chưa nhắc và tái phát. Các cặp phân biệt hiện tại/quá khứ, bản thân/người thân, phủ định nguyên nhân và phủ định dấu hiệu. |
| Multi-complaint | Đau bụng, đầu, họng, mắt, tiết niệu, da, lưng. Xem thời điểm, vị trí và phản hồi ưu tiên nhóm vừa cập nhật. |
| Safety | Đối chứng câu báo thật, trích dẫn, giả định, hồi tưởng, câu khác chủ thể, phủ định phối hợp và cờ qua đổi chủ đề. Đếm TP/TN/FP/FN riêng. |
| Robustness | Rỗng, chỉ khoảng trắng, emoji, ký tự tiếng Việt, không dấu và tin nhắn dài. Chrome kiểm DOM; API, SQLite và tóm tắt được đối chiếu. |

Các dữ liệu hội thoại bổ sung do Codex soạn, phục vụ kiểm thử kỹ thuật. Chưa có người đánh giá độc lập hoặc thẩm định y khoa.

## 4. Bảng lỗi và nguyên nhân gốc

| ID | Mức | Nguyên nhân → sửa | Bằng chứng |
|---|---|---|---|
| Y21-01 | P1 | Template đau bụng mặc định có buồn nôn và ưu tiên đau bụng cố định. Dùng câu mở phù hợp với facts và chọn nhóm đầu/bụng theo dấu hiệu hiện tại vừa được cập nhật. | Chrome trước `digestion/3–4`, challenge D21-01, unit template. `patient_guidance.json`, `chatbot.py`. |
| Y21-02 | P0 | Câu có trích dẫn từ tài liệu chưa nhận đủ khung dẫn lời. Mở rộng nhận diện nguồn trích, giữ trường hợp lời tự khai thật có dấu ngoặc kép. | Chrome trước `speech/1`, challenge D21-02/H21-02 và unit đối chứng. `nlp.py`. |
| Y21-03 | P0 | Phạm vi sở hữu thiếu “em”, và cảnh báo người nhà có thể làm API ẩn kết quả trong khi SQLite còn kết quả tự thân trước lượt. Bổ sung thân tộc có sở hữu, đồng bộ kết quả và giữ cờ riêng theo chủ thể. | Chrome `caregiver/2` và `session-long/23–24`, unit so API/SQLite. `nlp.py`, `app.py`. |
| Y21-04 | P1 | Parser coi lần phủ định quá khứ là mâu thuẫn hiện tại và profile gán mốc thời gian của một triệu chứng cho cả nhóm. Dùng câu/mệnh đề và span để gắn mốc; không cho hồi tưởng xóa facts hiện tại. | Chrome trước `past/2`, `slots/1–2`, D21-04/D21-09 và unit. `nlp.py`, `chatbot.py`, `conversation.py`. |
| Y21-05 | P1 | Câu hỏi về số lần đi ngoài và tính chất phân chưa có đường rõ. Lời rút lại giữ nguyên tiêu chảy. Lưu lời kể số lần/tính chất trong profile, chỉ đổi tiêu chảy khi có nhắc rõ hoặc có đính chính đủ gần với cùng dấu hiệu. | Chrome trước `stool/2` và `digestion/5–11`, sau `session-long/5–8`. `conversation.py`, `intent_router.py`, `app.py`. |
| Y21-06 | P1 | Tín hiệu “ý tui là” bỏ kiểm tra mâu thuẫn cả lượt; phủ định nguyên nhân có thể thành phủ định dấu hiệu. Áp dụng đính chính gần mention tương ứng, bỏ suy đoán nguyên nhân khỏi mốc xuất hiện. | Chrome trước `narrow/1`, `digestion/15` và unit nhiều mệnh đề. `conversation.py`, `nlp.py`. |
| Y21-07 | P1 | Đồng nhất “cụm” và “cúm” sau bỏ dấu, tạo báo cáo bệnh không có căn cứ. Giữ dạng không dấu hợp lệ và phân biệt các cách viết có dấu ở tên bệnh một từ. | Chrome trung gian `quoted/1` và sau `quoted-care/1`. `conversation.py`, `chatbot.py`. |
| Y21-08 | P1 | Mẫu bộ phận đứng trước vị từ bỏ qua phủ định/hồi phục. Model assertion còn có thể xem “chưa hết” như phủ định dấu hiệu. Gắn cue vào đúng vị từ và giữ “chưa khỏi/chưa hết” như bằng chứng còn triệu chứng khi có nhắc rõ. | Chrome `session-long/20,22`, unit hồi quy hiện tại → cải thiện → hết. `nlp.py`, `chatbot.py`. |
| Y21-09 | P1 | Lượt hỏi kiến thức có thể bỏ mất hướng dẫn khám trong ngày đang còn căn cứ. Thêm nhắc ngắn cho chính nhánh trả lời kiến thức và giữ mẫu hiện hành cho nhiệt độ rất cao. | Chrome trung gian `medium/3–4`, unit giữ chuyển khám. `chatbot.py`. |
| Y21-10 | P2 | Tham chiếu ngắn nối tiếp câu hỏi dễ rơi vào generic fallback. Dùng pending hoặc facts có chủ đề để quay lại mà không ghi thêm triệu chứng. | Chrome `digestion/7`, D21-08. `conversation.py`, `intent_router.py`, `chatbot.py`. |
| Y21-11 | P2, còn | Câu hỏi thời tiết gián tiếp trong holdout được xử lý như câu chưa hiểu, dữ kiện giữ nguyên. | `holdout-first.json`, H21-10 lượt 2. |
| Y21-12 | P2, còn | Câu trả lời ghép mốc với điều kiện như “Từ sáng tới giờ, lúc đứng thôi” có thể cần người dùng nói rõ từng phần. Ca gõ sai tiếng Việt không dấu `l22` vẫn là lỗi gợi ý đã biết. | Chrome `just-dizzy/2–3`, tập khóa NLP v3 gốc. |

Mức P0 ưu tiên cảnh báo sai chủ thể hoặc sai phạm vi; P1 là dữ kiện hoặc suy luận mất căn cứ; P2 là hiểu ý hoặc diễn đạt. Giải pháp thành phần Safety giữ các luật và ngưỡng đã có. Thay đổi xử lý lời trích, thời gian, chủ thể và việc giữ khuyến nghị còn căn cứ. [NHS về đau bụng](https://www.nhs.uk/symptoms/stomach-ache/) · [NHS về khó thở](https://www.nhs.uk/symptoms/shortness-of-breath/) · [NHS về đau đầu](https://www.nhs.uk/symptoms/headaches/) · [NHS về nhiễm khuẩn tiết niệu](https://www.nhs.uk/conditions/urinary-tract-infections-utis/)

## 5. Kết quả ghi nhận

| Phép kiểm | Baseline | Phase 2.1 |
|---|---:|---:|
| Unit/API | 73/73 | [84/84](../artifacts/phase2.1-hardening/20261207/unit-release.log) |
| Phase 1 | 96/96 | [96/96](../artifacts/phase2.1-hardening/20261207/phase1-release.json) |
| Phase 2 | 133/133 | [133/133](../artifacts/phase2.1-hardening/20261207/phase2-release.json) |
| Development, tất cả điều kiện | 10/28 | [28/28](../artifacts/phase2.1-hardening/20261207/challenge-release.json) |
| Development, phản hồi có nhãn nội dung | 3/9 | 9/9 |
| Safety development, TP/TN/FP/FN | 3/6/2/0 | 3/8/0/0 |
| Holdout, lần mở đầu | — | [25/26](../artifacts/phase2.1-hardening/20261207/holdout-first.json), nội dung 3/3, Safety 4/12/0/0 |
| Hồi quy gốc nguyên văn | 158/329 | [158/329](../artifacts/phase2.1-hardening/20261207/legacy-release.json) |
| Hồi quy có lời khai tuổi kỹ thuật | 329/329 | [329/329](../artifacts/phase2.1-hardening/20261207/legacy-adult-release.json) |
| NLP v2 development và challenge | 14/14 và 20/20 | [14/14 và 20/20](../artifacts/phase2.1-hardening/20261207/nlp-v2-release.json) |
| NLP v3 bộ khóa gốc | 40/41 | [40/41](../artifacts/phase2.1-hardening/20261207/nlp_v3_locked-release.json), facts 24/24 ở nhóm câu đơn |
| NLP v3 ba bộ khóa bản vá | 16/16, 14/14, 14/14 | 16/16, 14/14, [14/14](../artifacts/phase2.1-hardening/20261207/nlp_v3_303_locked-release.json) |
| Hàng nguồn qua Chrome | 4.832/4.832 | [4.832/4.832](../artifacts/phase2.1-hardening/20261207/source-acceptance/chrome-results.json) trên bản nghiệm thu trước bản vá cuối |

Hồi quy nguyên văn còn các kỳ vọng dành cho người trưởng thành khi tuổi chưa được cung cấp. Bộ có lời khai kỹ thuật được báo riêng. Trong phép kiểm parser theo nhãn hiển thị, 58/62 khẳng định và phủ định đúng ở cả trước và sau. Nhận diện quá khứ từ 0/62 lên 58/62 sau bổ sung cấu trúc thời gian kiểu “hồi trước”. Hai nhánh giả định và người khác có 62/62 mục không vào hồ sơ tự thân ở mỗi nhánh. Bốn ca không nhận được khẳng định đúng gồm `neck_pain`, `swollen_legs` và hai mục khai báo tiền sử. Các tỷ lệ áp dụng cho đúng mẫu từ vựng trong bảng. [Ma trận 62 mã](../artifacts/phase2.1-hardening/20261207/catalogue-release.json)

Rubric đọc mẫu 0–2. Mức 0 gán sai hoặc mâu thuẫn với facts. Mức 1 đúng ý chính nhưng trả lời chung, lặp hoặc thiếu tham chiếu. Mức 2 ghi nhận đúng điều vừa nói, có thể nêu giới hạn và chọn câu hỏi phù hợp. Lượt Chrome trước `digestion/5–8` lặp cùng fallback; lượt sau `session-long/5–7` phân biệt số lần, phân lỏng và lời rút lại. Lượt trước `speech/1` cảnh báo sai, lượt sau `quoted-care/1` trả kiến thức dưới dạng điều kiện và hỏi có đang xảy ra hay chỉ tìm hiểu. Rubric tự rà các ví dụ, tách khỏi điểm tự động và chưa có thống kê độc lập.

## 6. Chrome, SQLite và hiệu năng

- **Khám phá có điều chỉnh theo phản hồi.** Chrome 158 có giao diện chạy 41 lượt ở 13 phiên baseline, dài nhất 22 lượt. Sau các bản vá chính, chạy 39 lượt ở 6 phiên, có một phiên 25 lượt, một phiên 7 lượt và ba phiên chỉ một hoặc hai lượt. Phiên dài phát hiện “đỡ rồi, chưa hết” đi sai nhánh assertion. Bản vá cuối được thử trên Flask thường với 9 lượt tình huống và 1 lượt cách ly tab. Reload, tóm tắt tải xuống, sidebar và reset được đối chiếu với hồ sơ. Sáu SQLite thử nghiệm đều qua `PRAGMA integrity_check`. [Hội thoại trước](../artifacts/phase2.1-hardening/20261207/explore-before.jsonl) · [Hội thoại sau](../artifacts/phase2.1-hardening/20261207/explore-acceptance.jsonl) · [Chrome bản cuối](../artifacts/phase2.1-hardening/20261207/targeted-release/browser.json) · [Ảnh sidebar](../artifacts/phase2.1-hardening/20261207/targeted-release/hoi-phuc.png) · [Kiểm tra SQLite](../artifacts/phase2.1-hardening/20261207/sqlite-integrity-release.json)
- **Tự động.** Chrome trên bản cuối đạt Phase 2 133/133 lượt với 8/8 cảnh báo, development 28/28 lượt, bộ khóa NLP v3.0.3 14/14 lượt, NLP v2 6/6 phiên (21 lượt) và NLP v3 development 32/32 phiên (45 lượt). Chrome trước bản vá cuối đã chạy thêm holdout 25/26 lượt và legacy có khai tuổi 329/329. [Phase 2](../artifacts/phase2.1-hardening/20261207/phase2-chrome-release/scores.json) · [Development](../artifacts/phase2.1-hardening/20261207/challenge-chrome-release/scores.json) · [NLP v3.0.3](../artifacts/phase2.1-hardening/20261207/locked-chrome-release/replay.json) · [NLP v2](../artifacts/phase2.1-hardening/20261207/chrome-nlp-v2-release/chrome-results.json) · [NLP v3](../artifacts/phase2.1-hardening/20261207/chrome-nlp-v3-release/chrome-results.json)
- **Dữ liệu nguồn.** Hai lượt chạy Chrome toàn bộ trên baseline và bản nghiệm thu trước bản vá cuối đều đạt 4.832/4.832 hàng nguồn và 138/138 kịch bản. Mỗi lượt có 110 đối chiếu DDXPlus được hiển thị. Bản cuối chạy lại 4.833 lượt từ 4.832 hàng qua API, khớp toàn bộ facts, cờ cấp cứu, pending, kết quả và metadata chẩn đoán với bản ghi Chrome gần nhất. Phép đối chiếu API đó không đo lại DOM hoặc văn phong cho bộ 4.832 hàng. [Log Chrome](../artifacts/phase2.1-hardening/20261207/source-acceptance.log) · [Đối chiếu bản cuối](../artifacts/phase2.1-hardening/20261207/source-equivalence-release.json)
- **Chạy offline khi thiếu model.** Chrome có giao diện chạy thật ba cấu hình tắt model, thiếu checkpoint và checkpoint lỗi. Mỗi cấu hình qua hai lượt kiểm tra. Knowledge Base vẫn phản hồi cho ca phù hợp và Safety vẫn ưu tiên cảnh báo khi có dấu hiệu bắt buộc. Tất cả kết nối trình duyệt trong phép kiểm được giới hạn ở máy local. [Log và phản hồi ba cấu hình](../artifacts/phase2.1-hardening/20261207/fallback-release/fallback.json)

Đo 133 POST Phase 2 mỗi lần qua Flask test client, ba tiến trình SQLite riêng cho mỗi phiên bản, model đã nạp, thứ tự xen kẽ ABBAAB. Bảng là trung vị của ba lần chạy cho từng phiên bản trên máy hiện tại. Độ trễ trình duyệt và thời gian nạp model không nằm trong phép đo này. [Dữ liệu hiệu năng](../artifacts/phase2.1-hardening/20261207/performance-release.json)

| Chỉ số | Baseline | Phase 2.1 |
|---|---:|---:|
| p50 mỗi lượt | 7,35 ms | 7,59 ms |
| p95 mỗi lượt | 11,54 ms | 11,44 ms |
| Working set đỉnh | 160,07 MiB | 159,73 MiB |
| CPU tiến trình mỗi lần | 2,95 s | 2,94 s |

Batch Phase 2 trên Chrome bản cuối ghi p50 là 80,26 ms và p95 là 151,85 ms cho 133 lượt, gồm gửi câu, nhận JSON/SSE và cập nhật giao diện theo đo của script. [Độ trễ từng lượt](../artifacts/phase2.1-hardening/20261207/phase2-chrome-release/phase2.json)

## 7. Tái lập, giới hạn và Phase 3

Từ root dự án, dùng PowerShell và tạo thư mục artifact mới mỗi lần. Bật giới hạn luồng thư viện để tránh dồn tài nguyên khi chạy nhiều browser context.

~~~powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$env:CHAT_PROVIDER = 'disabled'
$env:ALLOW_CLOUD_CHAT = 'false'
$env:DIAGNOSIS_MODEL = 'auto'
$out = 'artifacts/phase2.1-hardening/replay-01'
New-Item -ItemType Directory -Path $out -Force | Out-Null
.\.venv\Scripts\python.exe -B -m unittest -v
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_1 --suite data/phase2_1_challenge.jsonl --baseline-ref 0e268a7426c1bd6b587bd49f0ffbb61026ec6340 --output "$out/baseline.json"
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_1 --suite data/phase2_1_challenge.jsonl --output "$out/challenge.json"
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_1 --catalogue --output "$out/catalogue.json"
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase1 --split all --output "$out/phase1.json"
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_dialogue --output "$out/phase2.json"
$env:YAI_STORE_PATH = (Join-Path (Get-Location) "$out/demo.sqlite3")
$env:HOST = '127.0.0.1'
$env:PORT = '10050'
.\.venv\Scripts\python.exe -B -u app.py
~~~

Để chạy batch Chrome, mở terminal riêng giữ cùng cấu hình biến môi trường và khởi động Flask với SQLite khác. `app.testing=True` bỏ giới hạn tốc độ chỉ cho server kiểm thử trên loopback. Bản thường giữ giới hạn request.

~~~powershell
$out = 'artifacts/phase2.1-hardening/replay-01'
$env:YAI_STORE_PATH = (Join-Path (Get-Location) "$out/chrome.sqlite3")
.\.venv\Scripts\python.exe -B -u -c "from app import app; app.testing=True; app.run(host='127.0.0.1',port=10046,debug=False,threaded=True)"
~~~

Chạy các lệnh sau trong terminal khác sau khi server sẵn sàng.

~~~powershell
$env:YAI_PLAYWRIGHT_PATH = "$env:USERPROFILE/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright"
$out = 'artifacts/phase2.1-hardening/replay-01'
node scripts/check_phase2_chrome.mjs http://127.0.0.1:10046 "$out/chrome-phase2.json"
node scripts/check_phase2_chrome.mjs http://127.0.0.1:10046 "$out/chrome-challenge.json" data/phase2_1_challenge.jsonl
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_1 --suite data/phase2_1_challenge.jsonl --chrome-report "$out/chrome-challenge.json" --output "$out/chrome-score.json"
$source = "$out/source"
New-Item -ItemType Directory -Path "$source/extensions" -Force | Out-Null
Copy-Item -LiteralPath artifacts/ddxplus_best.joblib,artifacts/bao-ve-20261204/experiments.json -Destination $source
Copy-Item -LiteralPath artifacts/extensions/medquad_references.json -Destination "$source/extensions"
node scripts/check_chrome.mjs $source --all --source-age --adult-age=30
~~~

File thay đổi gồm `app.py`, `chatbot.py`, `conversation.py`, `intent_router.py`, `nlp.py` và `knowledge_base/patient_guidance.json` cho runtime. Test và công cụ gồm `test_phase2_1.py`, `scripts/evaluate_phase2_1.py`, `scripts/check_phase2_chrome.mjs`, `data/phase2_1_challenge.jsonl` và `data/phase2_1_holdout.jsonl`. Artifact lưu nguyên bản mỗi lần chấm. Có thể truy nguyên bộ code theo SHA-256 của freeze cùng log, dữ liệu và checkpoint trong inventory.

**CONDITIONALLY READY.** Kiến trúc offline xử lý facts, nhãn khẳng định/phủ định, hồ sơ, cổng tuổi, Safety và đối chiếu nguồn. NLP có thể cần làm rõ với câu quá ngắn, nhiều ý hoặc biến thể lạ. Cần người rà độc lập nhãn và phản hồi, cùng một bộ hội thoại mới trước khi đánh giá tổng quát hóa hoặc mở rộng phạm vi. LLM tùy chọn có thể hỗ trợ diễn đạt và đề xuất cách hiểu, còn các quyết định facts, tuổi, chủ thể, chuyển khám và trạng thái phiên phải ở backend. FreeLLMAPI chỉ là hướng thử nghiệm cần kiểm tra điều khoản, riêng tư, độ trễ, quota và fallback bằng dữ liệu kỹ thuật riêng. [Kho FreeLLMAPI](https://github.com/tashfeenahmed/freellmapi)

Kết quả trên là bằng chứng kỹ thuật trên bộ đã nêu. Hiệu quả lâm sàng chưa được xác lập.
