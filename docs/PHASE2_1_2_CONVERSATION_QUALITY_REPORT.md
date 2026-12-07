# Y-AI Phase 2.1.2 — Chất lượng hội thoại tiếng Việt

Ngày kiểm thử 07/12/2026. Baseline `14c39613d2fd77222dc114a79d497b98df2f0cea` trên `main`, khớp `origin/main` khi bắt đầu. Workspace Windows tại `D:\NCTU\AI\medical_expert_system`. Các lần chạy kiểm thử dùng cơ sở SQLite riêng và provider `disabled`.

## 1. Kết quả chính

Phiên “mắc ói sáng giờ” bây giờ ghi nhận mốc của buồn nôn ngay khi người dùng trả lời “sáng giờ”. Khi người dùng nhắc lại cùng mốc, Y-AI xác nhận ngắn và dành câu hỏi tiếp theo cho thông tin mới. Cụm “đang làm việc” được gắn với ợ chua / trào ngược. “Có” xác nhận đầy bụng theo câu hỏi vừa được hỏi. Sau “hơi khó thở nữa”, câu “vậy tôi đang bị gì” nhận phản hồi dựa trên bốn dấu hiệu đã ghi nhận, nêu giới hạn xác định nguyên nhân và giữ khuyến nghị khám trong ngày.

Trong bộ hội thoại phát triển, tiêu chí nội dung tăng từ **75/104 lên 104/104**. **99/99 unit/API test** và **104/104 lượt trình duyệt** đạt tiêu chí kỹ thuật. Phiên do người dùng ghi nhận được tái hiện qua tám lần gửi tin nhắn. Mười lăm phiên bổ sung là ca khám phá kỹ thuật, gồm phiên một lượt, hai lượt, năm lượt, mười lượt, 20 lượt và 40 lượt.

## 2. Kiến trúc đã khảo sát

Đã kiểm kê source, tài liệu Phase 1 đến 2.1.1, NLP v2/v3, fixture, script, workflow, Knowledge Base, manifest, checkpoint và frontend. Luồng thực tế chia theo trách nhiệm của các module sau.

| Điểm thực thi | Quyết định |
| --- | --- |
| `static/app.js` và `app.py::chat` | Chrome gửi văn bản qua `/api/chat` kèm định danh tab. Flask tải state từ SQLite. |
| `nlp.py`, `nlp_text.py`, `medical_entities.py` | Tách lời kể theo chủ thể, chuẩn hóa có ánh xạ về ký tự gốc, trích xuất thực thể và phân phạm vi phủ định, giả định, tiền sử. |
| `chatbot.chat_intent`, `conversation.understand_turn` | Nhận diện kiểu câu hỏi và soạn bản dự kiến của facts, pending, assertion và diễn biến. |
| `safety.assess_safety`, `intent_router.route_turn` | Xét cờ của từng chủ thể và Safety trên state dự kiến trước nhánh phản hồi thông thường. Router chọn nhánh hội thoại. |
| `chatbot.update_profile`, `conversation.merge_facts`, `app.py` | Chỉ cập nhật hồ sơ khi đủ căn cứ. Giải quyết câu đang chờ, đánh giá lại Safety với state mới và giữ cờ khẩn cấp của bản thân trong phiên. |
| `chatbot.assess_case`, `knowledge_base.py`, `diagnosis.py` | Knowledge Base đối chiếu dữ kiện và điều kiện áp dụng. BernoulliNB DDXPlus có thể đối chiếu nếu kết quả thuộc phạm vi hỗ trợ và đủ điều kiện. |
| `compose_reply`, `side_reply`, `emergency_reply`, `storage.py` | Soạn phản hồi theo nhánh, lưu facts và lịch sử rồi trả JSON hoặc SSE. Sidebar và `/api/case` đọc state của tab để hiển thị và khôi phục. |

Knowledge Base công bố 10 nhãn trong `/api/status`. Checkpoint BernoulliNB đối chiếu cho viêm phế quản, GERD và cúm. ExtraTrees trên UCI Early Stage Diabetes và Logistic Regression trên UCI Acute Inflammations là checkpoint thực nghiệm riêng. Bằng chứng ma trận 21 tổ hợp và hướng dẫn dữ liệu nằm trong hồ sơ huấn luyện của dự án. [Nguồn và lệnh tái lập huấn luyện](TAI_DU_LIEU_VA_TU_TRAIN.md)

SHA-256 của `artifacts/ddxplus_best.joblib` là `325d6c144f92c565768afecc48f2a911d343c76b02c7209001bb036c4093310c`. Hai checkpoint UCI có hash `a161d8dad082c618cf4e0180fca89ee4d3fcd7f2c5d6c83f94320574b338a7a9` và `e5e6453bc0fd76b238d5f2df597571aa48d9045bd1b88b18390fafb3c861efad` theo thứ tự nêu trên.

## 3. Lỗi tái hiện và xử lý

| Lỗi | Quan sát trước sửa | Nguyên nhân và kết quả sau sửa |
| --- | --- | --- |
| Đáp mốc thời gian ngắn | “sáng giờ” rơi vào fallback. Nhắc lại kèm buồn nôn vẫn bỏ mốc. | `detail_duration` và `duration_answer` chia sẻ cách đọc mốc tương đối và thời lượng. Pending đúng loại mới nhận câu đáp. Thời gian được lưu theo dấu hiệu. Câu chưa nhớ bỏ trống mốc. |
| Trộn thời gian và hoàn cảnh | “Lúc đứng lên” có thể bị bỏ qua. Trong phiên khai thác tự do, “choáng nhẹ lúc đứng lên” gặp fallback. | Hoàn cảnh rõ trong lời kể được lưu riêng. Thời gian khởi phát và thời lượng dùng trường tương thích cũ với `time_kind`. Tần suất, thời điểm hết và diễn biến có trường tương ứng trong facts. “Choáng” gắn vào thể chất khi có cấu trúc vận động phù hợp. Câu ẩn dụ về giá vàng có đối chứng. |
| Dùng câu hỏi đánh giá như câu chưa hiểu | Sau “hơi khó thở”, “vậy tôi đang bị gì” nhận câu chung và một dòng cảnh báo nối thêm. “Có phải vì thời tiết không?” có thể bị vào nhánh ngoài lề. | Router nhận kiểu câu đánh giá và câu hỏi nguyên nhân trong phiên đã có facts. Phản hồi nêu dữ kiện, mức độ bất định và hành động đã có căn cứ. Câu hỏi nguyên nhân chỉ đọc state. |
| Mất ngữ cảnh khi chuyển mạch | Dấu phẩy trong “Thôi, quay lại…” khiến câu lệnh bị bỏ qua. “Buồn ngủ” sau tâm sự có thể bị kéo sang cảm xúc. | Nhận ra yêu cầu quay lại với dấu câu thường gặp. Câu về giấc ngủ có câu hỏi riêng. Đáp ngắn tiếp tục cần tham chiếu đến pending đang phù hợp. |
| Phản hồi lệch với state | Lời đã hết ho có thể cập nhật facts nhưng câu trả lời chưa nhắc việc đã hết. “Vẫn chưa hết” và “Chưa” ở câu hỏi sự kiện dễ vào fallback. | Nêu rõ dữ kiện vừa xác nhận, đã hết hoặc phủ định. `Chưa` ở câu hỏi nôn trả lời về sự kiện. `Vẫn chưa hết` biểu thị dấu hiệu còn, mức độ có thể cần hỏi thêm. |
| Phạm vi tiền sử và chủ thể | Lời kể tiền sử xa có thể tạo cảnh báo hiện thời. Trong quá trình sửa, câu ghép không dấu phẩy có thể che dấu hiệu hiện tại hoặc gán cờ của lời kể về người thân. | Đặt ranh giới thời gian khi lời kể từ tiền sử quay về hiện tại. Giữ từ xưng hô “má” khi chuẩn hóa phạm vi để tránh nhầm với liên từ “mà”. Ca hồi quy kiểm tra cả trạng thái hiện tại và cờ cho đúng người. |
| Đọc lại và tổng hợp | Câu hỏi “bạn ghi nhận được gì” có thể rơi vào fallback. Tóm tắt ở trạng thái cảnh báo có thể thiếu dữ kiện. | Tóm tắt theo bốn trạng thái và hiển thị ngữ cảnh, thời gian, diễn biến khi có. Cảnh báo khẩn cấp của bản thân tiếp tục đứng đầu phản hồi. Cụm “tóm lại” đứng một mình giữ nghĩa đánh giá của hồi quy cũ. |

Safety vẫn chạy khi tuổi chưa rõ. Cờ bản thân còn hiệu lực qua các lượt và sau reload. Cờ người thân phản ánh lời kể ở lượt liên quan theo hợp đồng hiện hành. Mức “khám trong ngày” của phiên báo lỗi lấy từ Knowledge Base. Cửa quyết định khẩn cấp dựa trên mức độ, tổ hợp và dấu hiệu đã có trong Safety. Đối chiếu hướng dẫn nguồn về khó thở và sự khác biệt giữa tiền sử và dấu hiệu đang diễn ra. [NHS về khó thở](https://www.nhs.uk/symptoms/shortness-of-breath/), [NHS về nôn ra máu](https://www.nhs.uk/symptoms/vomiting-blood/), [NHS về ngất](https://www.nhs.uk/symptoms/fainting/)

## 4. Chấm hội thoại trước và sau

Các phép đo đối chiếu dùng cùng SHA-256 `6b619c4a79b8bc7779b4047bc154f1817f02f998a3119ccf4bbb40f6a7b5b138` của `data/phase2_1_2_dialogues.jsonl`. Bộ chấm kiểm tra những cụm ý được phép diễn đạt theo nhiều cách, trạng thái đầy đủ của facts, chủ thể, pending và hành động Safety. Một số tiêu chí chỉ áp dụng cho lượt có nhãn tương ứng. Phiên 40 lượt nối dài kịch bản 20 lượt để kiểm tra ảnh hưởng của lịch sử dài.

| Tiêu chí | Baseline qua API | Phase 2.1.2 qua Chrome |
| --- | ---: | ---: |
| Cấu trúc JSON/SSE và span được phát ra | 104/104 | 104/104 |
| Facts và chi tiết có nhãn | 95/104 | 104/104 |
| Mã triệu chứng và assertion đúng trạng thái | 102/104 | 104/104 |
| Chủ thể theo oracle kỹ thuật | 104/104 | 104/104 |
| Chi tiết thời gian và hoàn cảnh có nhãn | 4/11 | 11/11 |
| Intent có nhãn riêng | 22/35 | 35/35 |
| Câu hỏi đang chờ có nhãn riêng | 10/10 | 10/10 |
| Trạng thái hội thoại tổng hợp | 91/104 | 104/104 |
| Nội dung và độ liên quan của phản hồi | 75/104 | 104/104 |
| Đủ ý ở lượt có kiểm tra riêng | 0/3 | 3/3 |
| Safety tổng hợp | 103/104 | 104/104 |
| Nhất quán giữa chat và state lưu | 104/104 | 104/104 |
| Dữ kiện render trong Chrome | — | 104/104 |

Safety trong bộ trên có 4 lượt cảnh báo khẩn cấp và 100 lượt còn lại. Baseline ghi nhận 4 TP, 99 TN và 1 FP do tiền sử xa. Bản nghiệm thu ghi nhận 4 TP, 100 TN, 0 FP và 0 FN. Tiêu chí `action` kiểm tra khuyến nghị khám trong ngày ở lượt báo khó thở và lượt hỏi lại trong ca của người dùng.

Trong các phiên ngắn, những cách diễn đạt “đau đầu từ sáng”, “nhức đầu từ hồi sáng”, “đau đầu sáng giờ” và bản không dấu cùng ghi nhận đúng dấu hiệu hiện tại với mốc tương ứng. Các lượt phủ định, tiền sử và giả định được chấm theo oracle riêng. Trong phiên 20 và 40 lượt, người dùng bổ sung ho/sốt, đổi chủ đề, nói về người nhà, phủ định, báo hồi phục rồi tái phát. Facts và phản hồi đạt 20/20 và 40/40. Sau reload ở lượt 40, giao diện hiển thị 30 tin người dùng gần nhất và `/api/case` khôi phục số lượt cùng facts đã lưu.

## 5. Hồi quy, trình duyệt và bằng chứng

| Bộ kiểm thử | Kết quả |
| --- | ---: |
| Unit/API | 99/99 |
| Phase 1 | 96/96 lượt |
| Phase 2 | 133/133 lượt |
| Phase 2.1 challenge và holdout cũ | 28/28 và 26/26 lượt |
| Phase 2.1.1 development và regression | 15/15 và 42/42 lượt |
| Phase 2.1.1 holdout đã mở | Nội dung 15/18 → 18/18, các trục khác 18/18 |
| NLP v2 và NLP v3 development | 21/21 và 45/45 lượt |
| NLP v3.0.3 locked | 8/8 ca đơn và 6/6 lượt hội thoại |
| Regression cũ chạy nguyên văn | 158/329 lượt với hợp đồng cũ, nhiều kịch bản thiếu điều kiện tuổi |
| Regression cũ với tiền tố tuổi người lớn khai rõ | 329/329 lượt |
| Danh mục triệu chứng | 1.225/1.302 mẫu thuộc 62 mã |
| Phase 2.1.2 với model bệnh tắt và checkpoint assertion vắng mặt | 104/104 lượt theo 6 trục |
| Chrome Phase 1 và Phase 2 | 22 lượt qua bài kiểm tra UI Phase 1, 133/133 lượt theo bộ chấm Phase 2 |
| Chrome Phase 2.1.2, Phase 2.1.1 regression và holdout đã mở | 104/104, 42/42 và 18/18 lượt |
| Khởi động lại Flask và cách ly reset | 16/16 phiên Phase 2.1.2 và 5/5 phiên Phase 2.1.1 |

Kiểm thử Chrome có cửa sổ trên Chrome 158, Flask loopback và SQLite riêng. Đã kiểm tra Enter, Shift+Enter, nút gửi, kết thúc trạng thái chờ, SSE, sidebar, kết quả, tóm tắt tải xuống, reset, reload và hai tab. Kiểm thử mất kết nối trước khi gửi cũng như SSE thiếu sự kiện cuối kiểm tra sidebar và kết quả cũ. Console và lỗi JavaScript được thu riêng trong hồ sơ chạy.

Đối chiếu dữ liệu nguồn qua Chrome headless trên bản trước chỉnh nhận diện yêu cầu tóm tắt đạt **4.832/4.832** hàng gồm 4.192 DDXPlus, 520 Early Diabetes và 120 Acute Inflammations. 464 hàng DDXPlus thiếu đầu vào ánh xạ được. Tiêu chí so dữ kiện chiếu từ nguồn với facts trên web. Đã đối chiếu hash của luồng runtime và kiểm 4.833 tin nhắn nguồn, trong đó không có tin nào thuộc cấu trúc yêu cầu tóm tắt vừa bổ sung. Hiện vật tại `acceptance/source/chrome-results.json` và `delivery/source-projection-version-audit.json`.

Ngoài phát lại tự động, một phiên 11 lượt trên Flask chế độ thường được nhập qua Chrome. Sau khi đọc từng phản hồi, người kiểm thử mới quyết định lượt tiếp theo. Phiên kiểm tra choáng khi đứng lên, mốc khởi phát, chuyển từ tâm sự về lại câu hỏi đang chờ, suy đoán nguyên nhân, lời kể xen tiền sử người thân và dấu hiệu hiện tại, rồi yêu cầu tóm tắt. Transcript giữ cả các lần fallback và câu hỏi yêu cầu làm rõ còn thừa.

### Hiệu năng

Trung vị của hai lần chạy cho mỗi bản, theo thứ tự baseline → Phase 2.1.2 → Phase 2.1.2 → baseline. Mỗi lần đo 104 lượt Flask test client trên Ryzen 7 5825U, cùng bộ model local và SQLite tách riêng. Baseline có p50/p95 **33,6/71,1 ms**. Phase 2.1.2 có **35,5/67,1 ms**. Lần chạy Chrome 104 lượt có p50/p95 **221/481 ms** cho thao tác gửi và đợi render, trên cùng môi trường đang chạy các bài kiểm thử khác. Peak working set của tiến trình Python trong tập NLP v3.0.3 locked là **157,2 MiB** ở lần chạy này.

### Bằng chứng local

Hiện vật nằm dưới `artifacts/phase2.1.2/`. `before/repro.json` và `before/repro.png` lưu bản tái hiện trước sửa. `delivery/phase2_1_2_dialogues/` giữ phản hồi, trạng thái từng lượt, điểm, ảnh phiên người dùng, ảnh phiên 20 và 40 lượt cùng ảnh cảnh báo. `delivery/phase2_1_1_regression/` giữ bằng chứng hồi quy cũ. `delivery/adaptive/` lưu transcript và ảnh hội thoại tương tác. `delivery/` còn có snapshot SQLite, log unit, bản khóa mã nguồn, lần chạy thiếu model và biên bản restart. Số liệu từng lần đo có trong `delivery/timing-*.json`.

## 6. Tái lập

```powershell
$env:CHAT_PROVIDER = 'disabled'
$env:ALLOW_CLOUD_CHAT = 'false'
$env:DIAGNOSIS_MODEL = 'auto'
$report = 'artifacts/phase2.1.2/replay'
New-Item -ItemType Directory -Force -Path $report | Out-Null
.\.venv\Scripts\python.exe -B -m unittest -v
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_1_1 --suite data/phase2_1_2_dialogues.jsonl --enforce --output "$report/api.json"
.\.venv\Scripts\python.exe -B -m scripts.check_phase2_1_1_restart --suite data/phase2_1_2_dialogues.jsonl --output "$report/restart.json"
```

Để chạy phiên thật ở tốc độ sử dụng thông thường, mở `python app.py` với `YAI_STORE_PATH` riêng và một cổng local còn trống. Để tái lập phát lại tự động 104 lượt, khởi động Flask bằng `app.testing = True` trên SQLite tách riêng để lịch chạy dồn dập không chạm giới hạn tốc độ của runtime thường.

```powershell
$env:YAI_STORE_PATH = Join-Path (Resolve-Path $report) 'chrome.sqlite3'
.\.venv\Scripts\python.exe -B -c "from app import app; app.testing=True; app.run(host='127.0.0.1',port=10085)"
# Terminal khác trong thư mục dự án. Đặt YAI_PLAYWRIGHT_PATH nếu Playwright ở ngoài dự án.
node scripts/check_phase2_chrome.mjs http://127.0.0.1:10085 artifacts/phase2.1.2/replay/chrome/observations.json data/phase2_1_2_dialogues.jsonl
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_1_1 --suite data/phase2_1_2_dialogues.jsonl --chrome-report artifacts/phase2.1.2/replay/chrome/observations.json --enforce --output artifacts/phase2.1.2/replay/chrome/scores.json
```

## 7. Giới hạn và bước tiếp theo

Các mốc thời gian định tính như “sáng giờ” được lưu theo lời kể. Độ phủ theo danh mục còn 77 mẫu lệch oracle. Câu ẩn dụ hoặc mô tả cảm giác gián tiếp như “đầu lâng lâng” vẫn có thể dẫn đến câu làm rõ thiếu trọng tâm. Trong phiên tương tác, “Mới nãy, đang xếp đồ thì thấy vậy” rơi vào fallback. Phiên nhận đúng “Mới nãy” khi người kiểm thử rút gọn câu. Sau một lượt tâm sự, câu “Giờ đỡ hơn chút rồi” còn yêu cầu làm rõ dù hồ sơ chỉ có một dấu hiệu thể chất. Việc theo dõi cảnh báo người thân dài hạn cần cơ chế định danh người được nhắc và quy tắc phiên riêng.

Các phiên khám phá đã tham gia phát hiện lỗi, và các nhãn kỹ thuật do cùng một bên xây dựng. Kết quả đo độ đúng theo tiêu chí tự động và có bằng chứng trình duyệt. Chất lượng văn phong trên người dùng rộng hơn và hiệu quả lâm sàng còn cần đánh giá độc lập. Bước tiếp theo ưu tiên một bộ hội thoại tiếng Việt có người rà thứ hai, nhất là mô tả mơ hồ, không dấu và câu ghép chứa nhiều chủ thể.

## 8. Phạm vi thay đổi

- `app.py`, `intent_router.py`, `chatbot.py`, `conversation.py`, `nlp.py`, `safety.py` xử lý hội thoại, thời gian, lời kể nhiều chủ thể và phản hồi dựa trên facts.
- `data/phase2_1_2_dialogues.jsonl`, `test_phase2_1_2.py`, `scripts/evaluate_phase2_1_1.py` và `scripts/check_phase2_chrome.mjs` tái hiện, chấm và lưu bằng chứng.
- `.gitattributes` giữ byte fixture ổn định qua Windows/Linux. `.github/workflows/yai-offline-tests.yml` chạy thêm bộ hồi quy Phase 2.1.2.

GitHub Actions chạy unit/API, đối chiếu hội thoại và SQLite ở môi trường thiếu checkpoint local. Biên bản push và kết quả workflow theo commit được lưu trong `artifacts/phase2.1.2/delivery/release-verification.json`.
