# Y-AI Phase 5.2 · Benchmark NLP và provider

## Tập và cách đo

Tập có 16 tình huống tiếng Việt tổng hợp và 22 nhãn triệu chứng theo chủ thể. Các nhóm gồm câu đời thường miền Tây, câu thiếu dấu, nhiều người, nhiều triệu chứng, phủ định, triệu chứng đã hết, câu mơ hồ, cảm xúc, đính chính, tham chiếu đến câu hỏi chờ, câu giả định và lệnh giả dữ kiện. Bảy trường ngữ cảnh được chấm riêng gồm thời điểm, thời lượng cơn, tình huống xuất hiện và vị trí. SHA-256 của tập là `79a5936cef41144edd30273407317ffc8b1896cefc10985dba33c2494d3a6523`. [Fixture](../data/phase5_2_synthetic.jsonl)

Đường cục bộ chạy qua Flask test client, kể cả lượt trước dùng để thiết lập trạng thái. Đường cloud ở phòng thử chỉ nhận lượt tổng hợp và các mã hoặc trường đang chờ cần thiết cho tình huống. Cả hai được chấm theo cùng mục tiêu và cùng mẫu số. Một lượt đạt đầy đủ khi đúng triệu chứng và người có triệu chứng, assertion, intent và trường ngữ cảnh cần chấm. So khớp evidence nguyên văn và so khớp span chú giải được báo riêng. Đánh giá này do Codex biên soạn và chưa có thẩm định độc lập hay dữ liệu lâm sàng. Tập được dùng trong phát triển, nên điểm sau sửa dùng làm bằng chứng hồi quy kỹ thuật.

## Chất lượng nội dung

| Phép đo trên phản hồi hợp lệ | Local trước sửa | Local sau sửa | Groq GPT-OSS 20B dạng trích xuất rộng |
|---|---:|---:|---:|
| Triệu chứng đúng, dư, thiếu | 17, 1, 5 | 22, 0, 0 | 16, 5, 6 |
| Precision | 94,44% | 100% | 76,19% |
| Recall | 77,27% | 100% | 72,73% |
| Micro-F1 | 85,00% | 100% | 74,42% |
| False positive trên tất cả cặp mã và chủ thể âm tính | 0,050% | 0% | 0,251% |
| Dấu hiệu dư trên tất cả đề xuất | 1/18 | 0/22 | 5/21 |
| Assertion đúng | 16/22 | 22/22 | 14/22 |
| Chủ thể đúng theo lượt | 14/16 | 16/16 | 14/16 |
| Intent đúng | 14/16 | 16/16 | 10/16 |
| Trường ngữ cảnh đúng | 5/7 | 7/7 | 0/7 |
| Evidence khớp chính xác span chú giải | 9/22 | 11/22 | 4/22 |
| Evidence xuất hiện nguyên văn trong câu | 18/18 | 22/22 | 21/21 |
| Đạt toàn bộ tiêu chí ngữ nghĩa trên số mẫu | 10/16 | 16/16 | 3/16 |

Groq sao chép được cụm từ trong câu nguồn và có lúc gán cụm đó cho triệu chứng sai. Vì thế tỷ lệ evidence nguyên văn cao vẫn đi cùng false positive. Tầng runtime yêu cầu đoạn evidence khớp chính xác ứng viên đã tìm được trong nội bộ. [So sánh trước sửa và GPT-OSS](../artifacts/phase5_2/comparison/) · [Kết quả local sau sửa](../artifacts/phase5_2/release-verified-language/local.json)

## Độ tin cậy và tài nguyên

| Đường đo | Thử trên 16 lượt | Hợp lệ | P50 ms | P95 ms | Lỗi JSON/schema | Timeout | Chuyển về xử lý cục bộ nếu đứng riêng |
|---|---:|---:|---:|---:|---:|---:|---:|
| Local trước sửa | 16 | 16 | 13,88 | 831,35 | 0/16 | 0/16 | 0/16 |
| Local sau sửa | 16 | 16 | 16,03 | 584,33 | 0/16 | 0/16 | 0/16 |
| Groq `openai/gpt-oss-20b` | 16 | 16 | 728,21 | 1.469,30 | 0/16 | 0/16 | 0/16 |
| Groq `qwen/qwen3.8-27b`, strict | 1 | 0 | Một mẫu | Một mẫu | HTTP 400 | 0/1 | 1/1 |
| Groq `qwen/qwen3.8-27b`, JSON object | 7 | 0 | 558,50 | 1.090,22 | 6/7, thêm 1 HTTP 429 | 0/7 | 7/7 |
| TokenRouter, DeepSeek Flash 1017 | 16 | 0 | 5.769,09 | 7.503,39 | 0/16 | 16/16 | 16/16 |
| OpenRouter routes miễn phí | 0, dừng ở smoke | — | — | — | — | — | — |

P50/P95 cục bộ lấy thời gian xử lý Flask. Mẫu có khởi tạo thành phần ngôn ngữ đầu phiên và thời gian bị ảnh hưởng bởi công việc QA chạy cùng máy. Số liệu này mô tả lượt đo, số mẫu nhỏ chưa đủ để xác quyết chênh lệch thời gian giữa hai phiên bản. P50/P95 cloud ở bảng đo yêu cầu HTTPS của runner, gồm cả lỗi. Socket timeout 5 giây của thử nghiệm TokenRouter áp cho từng thao tác I/O, thời gian toàn yêu cầu có thể dài hơn. Ở runtime, bước chờ cloud được cắt bằng deadline monotonic 1,5 giây và có tối đa hai worker. Hai lượt thật qua Chrome có xử lý ngôn ngữ 887 và 890 ms; từ gửi đến cập nhật giao diện đo được 1.099,58 và 1.135,40 ms. Hai giá trị này là phép đo riêng lẻ của chế độ làm rõ. [JSON mode Qwen](../artifacts/phase5_2/qwen-json/groq.json) · [OpenRouter sau khi thử lại](../artifacts/phase5_2/openrouter-meta/openrouter.json) · [Chrome 1](../artifacts/phase5_2/browser-groq/result.json) · [Chrome 2](../artifacts/phase5_2/browser-groq-final/result.json)

Ở bảng này, fallback là phản hồi giao thức lỗi trên số yêu cầu thử. GPT-OSS có 0/16 lỗi giao thức nhưng 13/16 lượt sai ít nhất một tiêu chí ngữ nghĩa, nên số fallback đó chỉ nói về độ tin cậy của giao tiếp API. Với Qwen và TokenRouter không có phản hồi hợp lệ để tính điểm chất lượng. OpenRouter dừng ở HTTP 429 trước khi chạy bộ mẫu, nên không xếp hạng chất lượng của các model OpenRouter.

## Token và ngân sách

| Phép đo có usage | Token vào | Token ra | USD ước tính trên mẫu | USD trên 100 lượt có usage |
|---|---:|---:|---:|---:|
| GPT-OSS 20B, 16 lượt | 19.357 | 1.748 | 0,003920 | 0,02450 |
| Qwen 3.8 27B JSON mode, 6 lượt có usage | 4.949 | 936 | 0,007703 | 0,12839 |

Token được lấy từ `usage` của từng phản hồi. Giá danh mục áp dụng khi ước lượng, còn hóa đơn thực tế chưa được đối soát. Ledger giữ chỗ cho 53 completion qua mọi lượt smoke, so sánh và hai lần kiểm tra Flask thật, dưới khoảng trần 0,133 USD. Các model giữ chỗ lần lượt 20 GPT-OSS, 11 Qwen, 18 DeepSeek, 2 Meta và 1 ở mỗi model Liquid và Gemma. Mức tối đa được cấu hình là 20 lượt/model và 2 USD tổng. [Bản chụp ledger cuối](../artifacts/phase5_2/browser-groq-final/result.json) · [Giá model Groq](https://console.groq.com/docs/models)

## Kết luận thử nghiệm

NLP cục bộ đứng đầu luồng xử lý vì giữ facts, trạng thái và phạm vi Safety tốt hơn trong bộ thử. GPT-OSS có đường gọi đủ nhanh để thử ở tác vụ hẹp. Một lượt Chrome thật đi đến làm rõ đau họng và hồ sơ vẫn trống trước khi người dùng xác nhận. Một lượt đường gọi hợp lệ khác chọn hỏi thêm khi dữ kiện mơ hồ. Cần số lượng mẫu độc lập lớn hơn để đánh giá giá trị gia tăng của Groq ngoài những ca kỹ thuật này.

```powershell
.\.venv\Scripts\python.exe -B -m scripts.benchmark_phase5_2 --output artifacts/phase5_2/replay-local
.\.venv\Scripts\python.exe -B -m scripts.benchmark_phase5_2 --provider groq --model qwen/qwen3.8-27b --json-mode --validation artifacts/phase5_2/live-validation.json --output artifacts/phase5_2/replay-qwen --prompt-missing
```
