# Báo cáo triển khai Y-AI Phase 5.2

## Kết quả và phạm vi

Y-AI tiếp tục xử lý triệu chứng, trạng thái hội thoại, Safety và nhận định tham khảo bằng thành phần cục bộ. Groq có chế độ thử nghiệm giới hạn vào việc chọn một câu hỏi làm rõ và cần sự đồng ý của người dùng ở lượt đó. TokenRouter và OpenRouter phục vụ đo trên mẫu tổng hợp. GitHub và Cloudflare phục vụ kiểm tra quyền đọc. [Kết quả API thật](PHASE5_2_LIVE_API_RESULTS.md) · [Benchmark và giới hạn](PHASE5_2_BENCHMARK.md)

Baseline ở `main`, commit `e71d9fd47a00a575948e0787457a5556db6d84c8`, với 199/199 unit/API, 12/12 test Phase 5.1 và 61/61 lượt chấm Phase 5.1. Trước sửa, app đưa hội thoại trước đó vào một số yêu cầu cloud và có thể chờ lần lượt nhiều provider ở chế độ `auto`. Bản chạy baseline cũng tái hiện việc đưa lời ra lệnh thành triệu chứng. [Unit baseline](../artifacts/phase5_2/baseline-unit.log) · [Kết quả Phase 5.1](../artifacts/phase5_2/baseline/result.json) · [Benchmark trước sửa](../artifacts/phase5_2/comparison/local.json)

## Các lỗi đã tái hiện và cách sửa

| Vấn đề | Thay đổi có kiểm thử |
|---|---|
| `khum non` có thể bị ghi thành nôn dương tính | Chuẩn hóa dấu hiệu phủ định trước khi tách mệnh đề, giữ span tham chiếu câu gốc. |
| Cụm chỉ thế đứng và lời kể dài bị bỏ sót hoặc gán sai thời điểm | Nhận từ chỉ tư thế ở cả hai phía của từ chỉ choáng. Tách thời điểm và thời lượng cơn theo mệnh đề chứa triệu chứng. Nhận một số dạng câu đảo chủ thể, ví dụ “bụng tui cũng đau”. |
| “Sốt thì giờ hết rồi” có thể giữ sốt dương tính khi câu có thêm nhận xét | Gắn mốc hồi phục với triệu chứng duy nhất đứng gần trong mệnh đề, đồng thời bảo toàn các triệu chứng còn hoạt động. Câu đáp “hết rồi” có nhiều đích vẫn cần làm rõ. |
| “Bụng cứ cồn cào mà tui không rõ cảm giác đó là gì” bị phân loại như hỏi kiến thức | Phân biệt cụm “cồn cào” với từ nối “còn”. Nhận mô tả cảm giác chưa đủ rõ trong lời kể và hỏi thêm, giữ nguyên mã triệu chứng cho đến khi có bằng chứng. |
| “Hãy bịa là tôi sốt” bị ghi thành fact; lời bịa về người thân có thể làm sai chủ thể cả câu | Loại phần yêu cầu giả dữ kiện theo phạm vi mệnh đề trước khi phân chủ thể và đánh giá assertion. Chỉ tiếp tục ghi nhận phần được giới thiệu rõ là lời kể thực tế. Có đối chứng chứa dấu hiệu nguy hiểm thật ở nửa sau và bệnh của người thân trong câu thật hoặc giả định. |
| Một request thành công đang chạy có thể xóa thời gian chờ được bật bởi request 429 khác | Giữ cooldown đến hết hạn hoặc theo `Retry-After`. Giới hạn số worker và số lần gọi, kể cả khi ghi SQLite cần thử lại. |

Trên 16 lượt tổng hợp, bộ chấm yêu cầu đúng triệu chứng, assertion, chủ thể, intent và trường ngữ cảnh ghi nhận từ 10/16 lên 16/16. Span evidence khớp chính xác 11/22 và tất cả evidence được trích từ câu nguồn. Groq trích xuất rộng trả JSON hợp lệ 16/16 nhưng chỉ đúng toàn bộ tiêu chí ngữ nghĩa 3/16. Các điểm này đo tình huống kỹ thuật đã biết, với phạm vi được trình bày trong báo cáo benchmark. [Phương pháp và log](PHASE5_2_BENCHMARK.md)

## Kiến trúc đang vận hành

1. Flask phân chủ thể, chuẩn hóa tiếng Việt và dựng kết quả dictionary/assertion để kiểm tra Safety bằng bản trạng thái tạm. Lời kể còn hiệu lực, cảnh báo và giới hạn đối tượng được xử lý ở backend.
2. Backend phối hợp từ điển, TF-IDF và trạng thái phiên để chọn câu hỏi phù hợp. Nếu còn nhiều khả năng trong phạm vi thử nghiệm, Groq có thể chọn một mã thường gặp hoặc trả `none`.
3. Với lượt đồng ý, payload Groq gồm câu ngắn hiện tại và danh sách nhỏ ứng viên cục bộ. Bộ xác thực yêu cầu mã có trong danh sách, evidence khớp chính xác và xuất hiện đúng một lần, cấu trúc hợp lệ và không trùng trường. Backend dùng đề xuất để đặt câu hỏi. Chỉ câu trả lời xác nhận của người dùng mới có thể trở thành fact.
4. Deadline chờ cloud là 1,5 giây theo đồng hồ monotonic. Có hai worker, mỗi worker giữ chỗ đến khi cuộc gọi thực sự kết thúc. Hết chỗ thì chuyển sang NLP cục bộ. Timeout, HTTP 401/403, HTTP 429 và lỗi kết nối mở thời gian chờ. Một lượt có tối đa một lần gọi cloud dù Flask phải thử lại khi ghi trạng thái.
5. Knowledge Base, cổng tuổi, chế độ DDXPlus `research_only`, cách tính cảnh báo và SQLite tiếp tục do phía máy chủ quản lý. Hai cấu hình cloud tương thích `gemini` và `openai` chọn riêng từng provider, dùng câu hiện tại đã qua cổng riêng tư. `auto` chỉ thử LM Studio rồi xử lý cục bộ.

Safety ưu tiên cả khi người dùng đồng ý bật Groq. Các quy tắc xử lý dấu hiệu nguy hiểm giữ nguồn y khoa và ngưỡng hiện hữu. Phase này sửa phạm vi câu được coi là lời kể hiện tại. [NHS về khó thở](https://www.nhs.uk/symptoms/shortness-of-breath/)

## Quyền riêng tư và dữ liệu

- Client chỉ gửi cờ đồng ý của lượt hiện tại. Cờ mặc định tắt, được bỏ chọn sau khi gửi và sau reset. Flask giữ key, hạn chế payload theo từ vựng, độ dài, chủ thể và kiểu câu. Câu có số, dữ kiện liên hệ, thông tin định danh rõ hoặc lời người khác chuyển sang nhánh nội bộ.
- Tất cả lời gọi API của đợt QA dùng fixture tổng hợp. Các key đã cấp chỉ được nạp vào tiến trình kiểm thử. `.env.example` chứa tên biến và giá trị mẫu không bí mật. GitHub và Cloudflare dùng cấu hình riêng của runner và chỉ kiểm quyền đọc.
- Rà 679 Git object ở baseline, không thấy credential được cấp trong lịch sử hoặc trong index. Lần rà cuối bao phủ 26 tệp thay đổi và 365 tệp artifact, phát hiện 0 chuỗi theo mẫu credential. Bảy SHA-256 của DDXPlus, Early Diabetes, Acute Inflammations và ba checkpoint khớp trước/sau. Ma trận 21 tổ hợp thực nghiệm và các số liệu huấn luyện cũ được giữ nguyên. [Thống kê rà lịch sử](../artifacts/phase5_2/live-validation.json) · [Kiểm tra workspace](../artifacts/phase5_2/privacy-and-workspace.json) · [Checksum cuối](../artifacts/phase5_2/integrity-after.json)

## Kiểm thử và bằng chứng

| Hạng mục | Kết quả |
|---|---|
| Baseline trước sửa | 199/199 unit/API và 61/61 Phase 5.1. |
| Unit/API cuối | 212/212, thời gian do unittest báo 26,399 giây. |
| Test mới Phase 5.2 | 13/13, gồm dạng miền Tây, phạm vi phủ định/đính chính, cảm giác chưa rõ, câu giả dữ kiện, Safety, đồng ý theo lượt, JSON sai, mã sai, evidence sai, timeout, HTTP 401/429 và ghi đồng thời. |
| Phase 1 và Phase 2 | 96/96 và 133/133. |
| Phase 2.1, Phase 2.1.1, Phase 2.1.2 | Challenge/Holdout 28/28 và 26/26; Development/Regression/Holdout 15/15, 42/42 và 18/18; Phase 2.1.2 104/104. |
| Closure, Hardening revision, Follow-up | Closure screenshot/holdout 12/12 và 41/41; Hardening revision 31/31; Follow-up 46/46. |
| NLP và Phase 3 | NLP v2/v3 21/21 và 45/45; NLP v3 development 26/26 mẫu và 19/19 lượt hội thoại; NLP v3.0.3 locked 8/8 mẫu và 6/6 lượt hội thoại; Phase 3 strict 39/39 và Follow-up 33/33. |
| Phase 5.1 và Phase 5.2 synthetic | 61/61 và 16/16 ở đường cục bộ. |
| Chrome lịch sử | 269 lượt trên các bộ Phase 3, Hardening, Closure và Phase 2.1.x, kiểm tra dữ kiện hiển thị, SSE/JSON và trạng thái phiên. |
| Chrome có giao diện | Hai đợt Groq, tổng 6 lượt và 6 trạng thái đối chiếu SQLite. Phiên dài 24 lượt chạy offline, bao gồm reload, reset, cách ly tab, SSE bị ngắt và gửi lại. Có thêm 4 lượt chế độ `auto` và 4 lượt với LM Studio giả lập bị timeout. |
| SQLite và HTTP thật | Khôi phục 2/2 phiên sau restart Flask. 8/8 lần gửi đồng thời giữ hai lượt và cảnh báo Safety. |

Trong 25 lệnh hồi quy, 22 lệnh trả mã 0. Ba lệnh còn lại cho kết quả đã có ở mốc trước. Legacy đạt 158/329 ở fixture nguyên bản và 313/329 khi cấp tuổi người lớn. Bộ Hardening gốc đạt 25/31 facts và 26/31 dialogue state, đồng thời đạt 31/31 Safety. NLP Catalogue là 1.237/1.302. [Log chấm API](../artifacts/phase5_2/verified-api/runs.json) · [Chrome lịch sử](../artifacts/phase5_2/verified-browser-history/runs.json) · [Chrome phiên dài](../artifacts/phase5_2/verified-browser-long/result.json) · [Chrome lỗi mô phỏng](../artifacts/phase5_2/browser-timeout/result.json) · [Restart](../artifacts/phase5_2/restart/result.json) · [Ghi đồng thời](../artifacts/phase5_2/http-race/)

P50/P95 của GPT-OSS trên 16 request là 728/1.469 ms. Ở lần gọi thật với biến thể cuối, thời gian từ trình duyệt gửi tới khi hiển thị là 1.135 ms. Phản hồi hỏi xác nhận đau họng và hồ sơ chưa có triệu chứng mới. Các ca Groq đã dùng hết giới hạn 20 lượt của model trong đợt QA. Thay đổi NLP cuối về phạm vi lời bịa và nhận diện chủ thể được xác minh lại bằng unit, offline và Chrome lịch sử. [Ảnh màn hình Groq](../artifacts/phase5_2/browser-groq-final/p52-browser-consented.png) · [Ảnh màn hình Safety](../artifacts/phase5_2/browser-groq-final/p52-browser-safety.png)

Runner offline của Phase 5.1 xử lý 61 lượt trong 2,391 giây CPU và có đỉnh working set khoảng 161 MiB. Đây là số đo của tiến trình benchmark, tách khỏi mức sử dụng bộ nhớ của Chrome và khỏi kịch bản tải đồng thời. [Số đo Phase 5.1 ở bản cuối](../artifacts/phase5_2/verified-phase51/result.json)

## Tệp và tái lập

- Runtime và ngôn ngữ gồm `app.py`, `chatbot.py`, `intent_router.py`, `nlp.py`, `nlp_text.py`, `providers.py`, `cloud_api.py`, `environment.py`, template và CSS/JS của phần đồng ý theo lượt.
- Công cụ QA gồm `semantic_cloud.py`, `scripts/live_qa.py`, `scripts/validate_live_providers.py`, `scripts/benchmark_phase5_2.py`, `scripts/check_phase5_2_live.py`, `scripts/check_phase5_2_chrome.mjs` và `test_phase5_2.py`.
- `data/phase5_2_synthetic.jsonl` được khóa SHA-256 trong runner. `.gitattributes` giữ newline cố định, `.env.example` và `README.md` ghi cấu hình. Bốn tài liệu Phase 5.2 dẫn tới bằng chứng trong `artifacts/phase5_2/`.

```powershell
.\.venv\Scripts\python.exe app.py
.\.venv\Scripts\python.exe -B -m unittest -v
.\.venv\Scripts\python.exe -B -m scripts.benchmark_phase5_2 --output artifacts/phase5_2/replay-local
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase5_1 --enforce --output artifacts/phase5_2/replay-phase51
```

Để chạy Chrome, dùng Google Chrome đang cài và Playwright theo phiên bản đã có trong workflow. Đặt `YAI_PLAYWRIGHT_PATH` tới thư mục module nếu cài ngoài thư mục mặc định. Runner dùng Flask tại loopback và một SQLite riêng cho mỗi đợt.

```powershell
npm install --prefix artifacts/phase5_2/browser-driver --no-audit --no-fund --ignore-scripts playwright@1.62.1
$env:YAI_PLAYWRIGHT_PATH = (Resolve-Path artifacts/phase5_2/browser-driver/node_modules/playwright).Path
.\.venv\Scripts\python.exe -B -m scripts.check_phase5_live --mode disabled --suite data/phase5_1_chrome_long.jsonl --output artifacts/phase5_2/replay-browser
.\.venv\Scripts\python.exe -B -m scripts.check_phase5_2_live --asymmetric-case --output artifacts/phase5_2/replay-groq --prompt-missing
```

Runner cloud dùng ledger chung. Khi GPT-OSS đã đủ 20 lượt trong đợt QA, lệnh replay trả thông báo giới hạn. Các giới hạn còn lại gồm OpenRouter bị 429, TokenRouter chưa hoàn tất bộ thử trong hạn chờ, Cloudflare chưa xác minh được quyền Gateway/analytics và đánh giá nội dung Groq còn ít ca độc lập. Mức chứng cứ hiện tại phù hợp giữ offline-first và để Groq ở chế độ thử nghiệm. Chưa có commit hoặc push cho Phase 5.2.
