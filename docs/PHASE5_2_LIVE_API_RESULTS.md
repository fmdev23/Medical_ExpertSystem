# Y-AI Phase 5.2 · Kết quả API thực tế

Các phép đo ngày 14/12/2026 dùng credential do người dùng cấp. Các yêu cầu sinh nội dung chỉ dùng câu tổng hợp. Chương trình kiểm tra ghi trạng thái HTTP, thời gian, mã model, bộ đếm token và dấu hiệu lỗi. Các sự kiện hạ tầng chỉ thực hiện quyền đọc. [Dữ liệu xác thực dùng để tái lập](../artifacts/phase5_2/live-validation.json)

## Xác thực và quyền truy cập

| Nền tảng | Endpoint đã gọi | Kết quả quan sát |
|---|---|---|
| Groq | `https://api.groq.com/openai/v1/models`, `POST /chat/completions` | Danh mục HTTP 200 với 11 model. GPT-OSS 20B và Qwen 3.8 27B xuất hiện trong danh mục. Header lượt kiểm tra GPT-OSS báo giới hạn 100 request và 8.000 token trong cửa sổ tương ứng của Groq. |
| OpenRouter | `https://openrouter.ai/api/v1/key`, `GET /models`, `POST /chat/completions` | Key HTTP 200 và trả `is_free_tier=true`. Danh mục có 434 model. Một route miễn phí trả completion HTTP 200. Hai lần kiểm tra quota khác trả 429. |
| TokenRouter | `https://api.tokenrouter.com/v1/models`, `POST /chat/completions` | Danh mục HTTP 200 có 171 model và chứa đúng `deepseek/deepseek-v4.1-flash-1017-free`. Đường sinh nội dung trả HTTP 200 ở lần thử schema hẹp, sau khi lần đầu chạm giới hạn chờ. |
| GitHub REST | `https://api.github.com/user`, `GET /repos/fmdev23/Medical_ExpertSystem`, `GET /repos/fmdev23/Medical_ExpertSystem/contents` | Xác thực `fmdev23`, đọc metadata và danh mục tệp đều HTTP 200. Header báo giới hạn 5.000 request, còn 4.979 ở mẫu ghi nhận. Quyền repository từ metadata mô tả vai trò tài khoản. Các quyền ghi của PAT chưa được thử. |
| Cloudflare | `https://api.cloudflare.com/client/v4/user/tokens/verify`, `GET /accounts/{account}/ai/models/search`, `GET /accounts/{account}`, `GET /accounts/{account}/ai-gateway/gateways`, `POST /graphql` truy vấn chỉ đọc | Token active và danh mục Workers AI HTTP 200. Phản hồi danh mục có 54 hàng. Metadata account và danh sách Gateway HTTP 403. GraphQL HTTP 200 nhưng có một lỗi và truy vấn trả 0 hàng tổng hợp. Chưa xác minh được inference, Gateway hoặc quyền analytics. |

Endpoint và cách đọc quota theo tài liệu của từng dịch vụ. [Groq model và giá](https://console.groq.com/docs/models) · [Groq rate limits](https://console.groq.com/docs/rate-limits) · [OpenRouter key và giới hạn](https://openrouter.ai/docs/api_reference/limits) · [Danh mục DeepSeek trên TokenRouter](https://www.tokenrouter.com/models/deepseek/deepseek-v4.1-flash-1017-free/) · [GitHub và quyền của fine-grained PAT](https://docs.github.com/en/rest/authentication/permissions-required-for-fine-grained-personal-access-tokens) · [Cloudflare Gateway](https://developers.cloudflare.com/api/ai-gateway/gateways/) · [Cloudflare Analytics](https://developers.cloudflare.com/ai-gateway/observability/analytics/)

## Thử cấu hình model bằng yêu cầu thật

| Model | Phản hồi có thể kiểm chứng | Quyết định |
|---|---|---|
| `openai/gpt-oss-20b` | Smoke HTTP 200 sau 1.371,66 ms. JSON hợp lệ, 1.740 token vào và 187 token ra. Với câu chỉ nói ho, phủ định sốt của mình và có sốt của người thân, model còn thêm mã `blood_in_sputum`. | Chỉ thử nghiệm chọn câu làm rõ trên ứng viên nội bộ. |
| `qwen/qwen3.8-27b` | Smoke schema ban đầu HTTP 400. Sau điều chỉnh chế độ reasoning có một smoke HTTP 200 trong 545,92 ms. Câu benchmark đầu vẫn HTTP 400. Lần thử JSON object có 6 completion bị bộ giải mã loại và 1 lần HTTP 429, nên dừng. | Giữ trong đánh giá nghiên cứu. |
| `meta/muse-ember-1.1:free` | OpenRouter chuyển yêu cầu đầu đến Google, HTTP 200 và dừng ở giới hạn 448 token đầu ra. Lần kiểm tra sau HTTP 429. | Chưa có điểm trích xuất theo bộ 16 lượt. |
| `liquid/lfm-3-1.7b:free` | HTTP 404 ở lượt smoke. | Chưa xác định được route phù hợp. |
| `google/gemma-4-26b-a4b-it:free` | Giá vào và ra bằng 0 trong danh mục; smoke HTTP 429. | Dừng cụm benchmark này theo quota. |
| `deepseek/deepseek-v4.1-flash-1017-free` | Smoke đầu chạm timeout 12 giây. Với schema hẹp hơn API trả HTTP 200 trong 8.638,26 ms, kèm output không đạt kiểm tra. Bộ 16 lượt sau đó đều chạm timeout socket 5 giây. | Giữ runner Shadow cho nghiên cứu. |

Groq cho phép Structured Outputs trên tập model hỗ trợ. OpenRouter chọn provider theo tham số, giá và thiết lập thu thập dữ liệu. Runner OpenRouter chỉ chọn route đã xác minh giá miễn phí, yêu cầu tham số tương thích, đặt `data_collection=deny` và tắt fallback sang route khác. [Groq Structured Outputs](https://console.groq.com/docs/structured-outputs) · [Groq reasoning](https://console.groq.com/docs/reasoning) · [OpenRouter Structured Outputs](https://openrouter.ai/docs/guides/features/structured-outputs) · [OpenRouter Provider Routing](https://openrouter.ai/docs/guides/routing/provider-selection)

## Kiểm tra lại qua ứng dụng

Chạy Flask thật và Google Chrome với SQLite QA riêng. Hai lượt có đồng ý và đủ điều kiện tới Groq đúng một lần mỗi lượt và đều trả JSON hợp lệ. Lượt “họng với tai cứ cồm cộm” hoàn tất bước ngôn ngữ trong 887 ms và hỏi người dùng mô tả rõ hơn. Biến thể “họng hơi cộm, tai thì êm” mất 890 ms và hỏi người dùng xác nhận có đau họng hay không. Hồ sơ vẫn chưa có fact ở cả hai lượt. Mỗi đợt có thêm hai lượt đối chứng, gồm lượt không đồng ý và lượt Safety có đồng ý. Cả bốn lượt đối chứng đều dùng đường nội bộ. QA đối chiếu SSE/JSON, nút đồng ý tự bỏ chọn, refresh và trạng thái SQLite. [Chrome lần đầu](../artifacts/phase5_2/browser-groq/result.json) · [Chrome với biến thể thứ hai](../artifacts/phase5_2/browser-groq-final/result.json)

Cloudflare ở phạm vi kiểm tra quyền đọc. GitHub ở phạm vi đọc account và repo. Tập phiếu gửi đến các API sinh nội dung và manifest chi phí ở [benchmark](PHASE5_2_BENCHMARK.md).

## Chạy bằng terminal Windows

```powershell
.\.venv\Scripts\python.exe -B -m scripts.validate_live_providers --output artifacts/phase5_2/validation-replay.json --audit-history --prompt-missing
.\.venv\Scripts\python.exe -B -m scripts.benchmark_phase5_2 --validation artifacts/phase5_2/validation-replay.json --output artifacts/phase5_2/live-replay --prompt-missing
```

Runner nhận biến môi trường, `.env` đang dùng hoặc trường nhập ẩn nếu thiếu. Manifest `completion-budget.sqlite3` tính lượt theo model trong cả phiên QA. Đã tới giới hạn thì runner bỏ qua lượt gọi tương ứng và giữ các kết quả đã đo.
