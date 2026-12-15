# Báo cáo Y-AI Phase 5.3

## Baseline và nguyên nhân

Workspace gốc ở `main`, commit `e4cf181`, sạch khi tiếp quản. Baseline đạt 212/212 unit/API. Phase 5.2 dùng Groq sau intent router, sau từ điển/TF-IDF và chỉ khi có nhiều ứng viên từ một danh sách từ vựng hẹp. Các lượt xã giao, lời đáp ngắn, báo cáo của người thân và nhiều câu không khớp từ khóa đi qua các nhánh trả lời trước bước gọi Groq. Điều này giải thích vì sao có cấu hình cloud mà câu tự nhiên vẫn rơi về phản hồi chung. [Log baseline](../artifacts/phase5_3/baseline-unit.log) · [Bản chụp các tình huống trước sửa](../artifacts/phase5_3/baseline-cases.json)

## Triển khai

- `CHAT_PROVIDER=semantic` là chế độ riêng với lựa chọn đồng ý trong cuộc trò chuyện. Khi cấu hình hợp lệ và người dùng đã chọn, các lượt văn bản được gửi trước khi chọn nhánh trả lời. Đường này bao gồm cảm xúc, xã giao, từ lóng, câu ngắn và câu không có từ khóa. Backend kiểm tra Safety trước. Reset, lượt lặp đã lưu và cảnh báo cần xử lý ngay có nhánh riêng.
- Một yêu cầu nhận câu hiện tại và tối đa tám mã có trạng thái cùng câu hỏi đang chờ dưới dạng mã/trường. Câu hỏi đang tạm dừng không đi vào prompt. Dữ liệu nhận dạng thông dụng được che, lịch sử chat, hồ sơ riêng và SQLite ở phía server. Việc nhận dạng dữ liệu cá nhân trong câu tự do có giới hạn. Lời gọi kiểm thử chỉ dùng câu tổng hợp.
- Schema mô hình biểu diễn `present`, `absent`, `unknown`, `resolved`, `historical` và `recurrent`. Backend giữ schema facts hiện có. Trích xuất cục bộ quyết định assertion và chủ thể. Với cách diễn đạt mới, đề xuất chỉ tạo một câu hỏi xác nhận cho mã thường gặp. Slot do model đề xuất cần evidence nguyên văn, một đích cục bộ và kiểm tra kiểu, phạm vi thời gian và phủ định. Dữ kiện cũ và các trường chưa chắc chắn được bảo toàn.
- Thời gian chờ API mặc định 4 giây, giới hạn cấu hình 1–6 giây, dùng deadline monotonic. Hai worker và cơ chế mở thời gian chờ Phase 5.2 được tái sử dụng. Lượt ghi SQLite phải thử lại dùng kết quả đã có khi ngữ cảnh còn phù hợp. Mất kết nối, 401/403/404/429/5xx, quá hạn và JSON hỏng được kiểm tra bằng mô phỏng để xác minh đường cục bộ.
- Bổ sung fact mô tả **khó chịu vùng bụng** riêng với đau bụng. “Cồn cào ở bụng sau khi ăn” lưu bối cảnh được kể, không suy diễn nguyên nhân. “Đỡ chóng mặt” cập nhật diễn biến và vẫn giữ trạng thái đang có. Với lời đính chính chủ thể có đích rõ, fact self đã bị gán nhầm chuyển về chưa xác định. Khi đích còn mơ hồ, hệ thống hỏi lại. Lời muốn tâm sự được chuyển sang câu hỏi một lượt về ảnh hưởng đến sức khỏe hoặc sinh hoạt.
- ML, Knowledge Base, cổng tuổi và quy tắc Safety tiếp tục quyết định nội dung y tế phía backend. DDXPlus chỉ nhận các mã có trong danh mục đặc trưng của checkpoint. Chrome chạy `auto` với trạng thái checkpoint `research_only`. [NHS về khó thở](https://www.nhs.uk/symptoms/shortness-of-breath/) · [Checksum trước/sau](../artifacts/phase5_3/integrity.json)

## API thật và lựa chọn provider

Tập 21 lượt tổng hợp gồm bảy nhóm, ba lượt mỗi nhóm. Các provider nhận cùng câu và hint đã chốt. Tập được tạo trong Phase 5.3 và chưa qua gán nhãn độc lập. [Fixture](../data/phase5_3_semantic.jsonl) · [SHA-256 và cỡ mẫu](../artifacts/phase5_3/live/manifest.json)

| Provider và model | HTTP, JSON và số mẫu | P50 / P95 |
|---|---|---:|
| Groq `openai/gpt-oss-20b` | Danh mục truy cập được. 21/21 completion HTTP thành công và hợp lệ qua schema/evidence. | 820 / 1.031 ms |
| OpenRouter `google/gemma-4-26b-a4b-it:free` | Xác thực key HTTP 200 và đọc 434 model. Lượt inference đầu trả HTTP 429, 20 lượt còn lại dừng theo quota. Route được giới hạn giá 0 và tắt fallback chuyển nhà cung cấp. | 551 ms ở lần thử duy nhất |
| TokenRouter `deepseek/deepseek-v4.1-flash-1017-free` | Danh mục HTTP 200 với 172 model. 21 lượt đã thử, 1 trả JSON hợp lệ, 20 timeout với socket 4 giây. Lượt hợp lệ không đạt toàn bộ tiêu chí. | 4.647 / 4.925 ms |
| Cloudflare Workers AI `@cf/meta/llama-3.1-8b-instruct` | Token và catalogue HTTP 200. Inference trực tiếp qua `/accounts/{account}/ai/run/{model}` HTTP 200. Nội dung của lượt thử bị bộ giải mã schema loại. | 1.253 ms ở một lượt smoke |

Khóa được tái sử dụng từ thông tin người dùng đã cung cấp và nạp vào tiến trình thử riêng. `.env` giữ cấu hình local. Không dùng PAT làm NLP. Groq là provider thử nghiệm chính nhờ độ tin cậy giao tiếp và latency đo được. Chất lượng trích xuất độc lập của Groq chưa đạt mục tiêu, nên backend chỉ sử dụng kết quả đã đối chiếu và câu hỏi xác nhận. Dự phòng hiện thời là NLP/ML cục bộ. Chưa có provider cloud thứ hai đạt yêu cầu để dùng làm dự phòng. [Groq model và giá](https://console.groq.com/docs/model/openai/gpt-oss-20b) · [Giới hạn OpenRouter](https://openrouter.ai/docs/api_reference/limits) · [TokenRouter DeepSeek](https://www.tokenrouter.com/models/deepseek/deepseek-v4.1-flash-1017-free/) · [API Cloudflare Workers AI](https://developers.cloudflare.com/api/ai/methods/run-model/)

| Chỉ số trên 21 tình huống | Groq độc lập | Đối chiếu NLP cục bộ qua Flask |
|---|---:|---:|
| TP / FP / FN theo mã và chủ thể | 24 / 4 / 9 | 30 / 1 / 3 |
| Precision / Recall / Micro-F1 | 85,71% / 72,73% / 78,69% | 96,77% / 90,91% / 93,75% |
| Chủ thể đúng | 19/21 | 20/21 |
| Assertion đúng trên 33 nhãn | 24/33 | 30/33 |
| Nhãn phủ định đúng | 4/8 | 7/8 |
| Khởi phát đúng theo giá trị nguyên văn | 1/4 | 2/4 |
| Slot đúng trên tất cả trường đã chấm | 2/12 | 6/12 |
| Intent đúng | 18/21 | 20/21 |
| Đạt toàn bộ tiêu chí | 7/21 | 14/21 |

Một ca đối chiếu cục bộ diễn giải “hơi nôn nao” thành buồn nôn, trong khi nhãn kỹ thuật của ca đó chỉ xác nhận khó chịu vùng bụng. Ca có giả lập câu hỏi chờ về nôn truyền hint cho provider, còn phép đối chiếu cục bộ chỉ phát lại hội thoại có trong fixture. Không dùng cột local để suy ra mức cải thiện của Hybrid. Groq có 28/28 evidence nguyên văn và vẫn có bốn mã dư. Chi phí ước tính của 21 lượt giao thức Groq là 0,00611 USD theo 27.365 token input và 4.050 token output. [Groq](../artifacts/phase5_3/live/groq.json) · [TokenRouter](../artifacts/phase5_3/live/tokenrouter.json) · [OpenRouter](../artifacts/phase5_3/live-access/openrouter.json) · [Cloudflare](../artifacts/phase5_3/live-access/cloudflare.json) · [Đối chiếu cục bộ](../artifacts/phase5_3/local-comparison.json)

## Kiểm thử và bằng chứng

- Google Chrome 158 chạy cùng Flask thật, SQLite riêng và checkpoint `auto`. Phiên offline 14 lượt kiểm tra câu nhiều triệu chứng, câu miền Tây/không dấu, cảm xúc, thiếu ngữ cảnh, phủ định, hồi phục, chuyển chủ thể, Safety, refresh và reset. Kiểm tra sidebar khớp facts, nội dung SSE/JSON, tải tóm tắt và lỗi JavaScript. P50/P95 từ gửi tới hiển thị là 167/1.020 ms. [Kết quả](../artifacts/phase5_3/browser-offline-final/result.json) · [Ảnh hội thoại](../artifacts/phase5_3/browser-offline-final/hoi-thoai.png)
- Lần kiểm tra thật cuối qua Groq trả schema hợp lệ 5/5 lượt gửi, gồm cảm xúc, câu mơ hồ, nhiều triệu chứng và lời đáp ngắn. Một lượt Safety đi thẳng qua backend. P50/P95 trình duyệt là 858/1.402 ms trên sáu lượt. Câu ví von “Yết hầu như giấy nhám” vẫn nhận lời làm rõ chung, dù API trả cấu trúc hợp lệ. Test mô phỏng xác minh khi proposal có mã và evidence phù hợp, Y-AI đặt câu hỏi xác nhận và chỉ cập nhật fact sau câu trả lời của người dùng. [Chrome thật](../artifacts/phase5_3/browser-cloud-final/result.json) · [Transcript](../artifacts/phase5_3/browser-cloud-final/browser.json)
- Restart Flask kiểm được 2/2 phiên giữ nguyên facts/cảnh báo và reset cách ly. Phase 5.1 đạt 61/61. Bộ Phase 5.2 cục bộ đạt 16/16. Bảy SHA dữ liệu và checkpoint khớp. [Restart](../artifacts/phase5_3/restart/result.json) · [Phase 5.1](../artifacts/phase5_3/phase51-final/result.json) · [Phase 5.2](../artifacts/phase5_3/phase52-final/local.json)
- Unit/API cuối đạt **219/219**. Chrome hồi quy đạt **269/269**. Phase 1 đạt 96/96, Phase 2 đạt 133/133. NLP v3.0.3 locked đạt 8/8 ca và 6/6 lượt hội thoại sau khi chạy lại với snapshot mã cuối. Lần tổng hợp đầu phát hiện hash `chatbot.py` thay đổi vì mã đang được chỉnh trong lúc chạy. Các sai lệch đã có gồm Legacy 158/329, Legacy Adult 313/329 và Hardening gốc 25/31 facts. Catalogue giữ 1.237/1.302. [Unit/API](../artifacts/phase5_3/final-unit.log) · [Hồi quy API](../artifacts/phase5_3/regression-api/runs.json) · [Hồi quy Chrome](../artifacts/phase5_3/regression-chrome/runs.json) · [NLP locked](../artifacts/phase5_3/locked-result.json)

## Vận hành và giới hạn nghiệm thu

Chạy offline với cấu hình hiện có. Để sử dụng thử nghiệm Semantic NLU, đặt `CHAT_PROVIDER=semantic`, `ALLOW_CLOUD_CHAT=true`, `GROQ_MODEL=openai/gpt-oss-20b` và cấp `GROQ_API_KEY` qua biến môi trường hoặc cơ chế `.env` sẵn có. Sau khi khởi động Flask, người dùng bật ô đồng ý trước khi gửi. Cuộc trò chuyện mới hoặc tải lại trang yêu cầu bật lại. API gửi `cloud_consent: true` ở mỗi lượt được đồng ý. Chế độ Groq làm rõ ở Phase 5.2 vẫn có cấu hình `CHAT_PROVIDER=groq`.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v
.\.venv\Scripts\python.exe -B -m scripts.benchmark_phase5_3 --prompt-missing --output artifacts/phase5_3/replay-api
$env:YAI_PLAYWRIGHT_PATH = (Resolve-Path artifacts/phase5_2/browser-driver/node_modules/playwright).Path
.\.venv\Scripts\python.exe -B -m scripts.check_phase5_3_live --output artifacts/phase5_3/replay-chrome
.\.venv\Scripts\python.exe -B -m scripts.check_phase5_3_live --cloud --prompt-missing --output artifacts/phase5_3/replay-chrome-cloud
.\.venv\Scripts\python.exe -B -m scripts.check_phase5_live --mode restart --output artifacts/phase5_3/replay-restart
```

Các thay đổi runtime ở `app.py`, `chatbot.py`, `conversation.py`, `intent_router.py`, `nlp.py`, `providers.py`, `semantic_cloud.py`, `shadow_mode.py` và giao diện đồng ý. QA bổ sung fixture, runner benchmark/browser và `test_phase5_3.py`. **Nghiệm thu một phần.** Điều kiện chạy đủ 21 lượt cho từng provider bị chặn ở OpenRouter, còn TokenRouter và Cloudflare chưa đủ bằng chứng chất lượng để làm dự phòng. Mục tiêu chất lượng của Groq độc lập chưa đạt và tập kỹ thuật còn nhỏ. Bước tiếp theo là chấm song song trên tập độc lập lớn hơn, ưu tiên phủ định miền Tây, chủ thể, thời gian và nhãn bất định. Thay đổi Phase 5.3 nằm trong working tree, chưa commit hay push.
