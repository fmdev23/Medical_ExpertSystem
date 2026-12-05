# Y-AI — Kiểm thử LM Studio trên ThinkPad E14 Gen 4

Flask chạy tại [localhost:10000](http://localhost:10000/) và gọi LM Studio qua `127.0.0.1:1234`. Máy 21EB0063VN có Ryzen 7 5825U, Radeon tích hợp và RAM 8 GB. Bản chính dùng **Qwen2.5-1.5B-Instruct GGUF Q4_K_M** 1.117.320.736 byte, đã đối chiếu SHA-256 với bản của Qwen. Model được nạp trên CPU, context 2.048, một lượt sinh và identifier `yai-qwen-1.5b`. [Thông số máy](../artifacts/lmstudio-20261204/hardware.json) · [Cấu hình Qwen đã nạp](../artifacts/lmstudio-20261204/qwen-config.json) · [SHA-256](../artifacts/lmstudio-20261204/qwen-verified.json) · [Tệp GGUF chính thức](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/main/qwen2.5-1.5b-instruct-q4_k_m.gguf)

## So sánh và lỗi phát hiện

| Thử trên máy này | Quan sát |
|---|---|
| Gemma 4 E2B Q4_K_M, 4,41 GB, context 8.192, 4 lượt song song | Gọi trực tiếp prompt cũ hết thời hạn 28,31 giây. Với cùng câu qua Flask, giao diện có đường trả lời nội bộ và bước ngôn ngữ chuyển về dự phòng. |
| Gemma E2B, context 2.048, 1 lượt, CPU | Gọi trực tiếp prompt đã rút gọn vẫn hết thời hạn 20,14 giây. Ba câu khó trên Chrome nhận câu trả lời dự phòng sau 3,79–4,88 giây. |
| Qwen với toàn bộ danh mục dấu hiệu | “Trong họng cứ cồm cộm” trả JSON sau 8,75 giây và gán nhầm mã sổ mũi. Lượt thu hẹp danh mục tiếp theo chọn đúng vùng họng nhưng model tự viết lại trích dẫn nên backend từ chối. |
| Qwen với danh sách mã theo từ trong câu hiện tại | Cùng câu trả mã `sore_throat` sau 2,74 giây khi gọi thẳng API. Số token đầu vào giảm từ 780 xuống 78 ở câu này. Hai cách diễn đạt còn lại trả mã sau 1,37 và 1,46 giây. |

Các mốc hết thời hạn ở trên là thời điểm dừng chờ. Thời gian chạy có thể thay đổi theo tải máy. [Gemma ban đầu](../artifacts/lmstudio-20261204/gemma-before-direct.json) · [Gemma cấu hình gọn](../artifacts/lmstudio-20261204/gemma-compact-recheck-direct.json) · [Qwen trước khi sửa](../artifacts/lmstudio-20261204/qwen-compact-direct.json) · [Lượt bị từ chối vì trích dẫn](../artifacts/lmstudio-20261204/qwen-text-final-direct.json) · [Qwen sau sửa](../artifacts/lmstudio-20261204/qwen-constrained-direct.json)

Flask lấy các từ liên quan trong câu hiện tại, giữ dấu tiếng Việt để phân biệt “họng” và “hông”, rồi giới hạn JSON của model vào các mã có liên quan. Model chọn một mã. Python lấy từ gốc làm căn cứ và hỏi người dùng xác nhận trước khi lưu. LM Studio nhận câu hiện tại cùng danh sách mã ngắn. Nhánh dữ kiện rõ và cảnh báo ưu tiên dùng luồng xử lý cục bộ của ứng dụng. [Mã chọn dấu hiệu](../nlp.py) · [Mã gọi LM Studio](../providers.py) · [Đặc tả JSON của LM Studio](https://lmstudio.ai/docs/developer/openai-compat/structured-output)

## Kết quả trên Chrome 158.0.8127.108 có cửa sổ

| Lượt gửi qua ô chat thật | Thời gian tới lúc thấy câu trả lời |
|---|---:|
| “Tôi ho, nuốt nước bọt thấy như dao cắt” | 3,83 giây |
| “Tui nuốt nước miếng mà cổ cứ xót như bị cào nghen.” | 2,83 giây |
| “Tôi thấy trong họng cứ cồm cộm” | 2,22 giây |
| Năm lượt làm rõ, tóm tắt hoặc có dữ kiện trực tiếp trong cùng phép thử | 77–168 ms |

Cả ba câu khó nhận kết quả từ LM Studio và mở câu hỏi xác nhận về đau họng. Ở ca có ho, dấu hiệu ho được ghi ngay. Dấu hiệu đau họng được lưu sau “Có nghen” và xuất hiện trong tóm tắt. Phép thử tập trung đạt **10/10 điều kiện**. Hai phiên 13 và 7 lượt đạt **10/10 điều kiện** thử hội thoại dài, gồm đính chính, đổi chủ thể, cảnh báo và tải lại phiên. Trung vị thời gian thấy phản hồi của 20 lượt này là **89,5 ms** trên bản chính. [Biên bản 8 lượt chạy thật](../artifacts/lmstudio-20261204/browser-qwen.json) · [Ảnh lượt tiếng miền Tây](../artifacts/lmstudio-20261204/browser-qwen-dialect.png) · [Hai phiên dài](../artifacts/lmstudio-20261204/qwen-long/after-chrome.json)

Chế độ LM Studio cục bộ có ngân sách 3 giây cho bước hiểu câu. Khi Gemma được dỡ khỏi bộ nhớ, Flask phản hồi trong 263 ms và giữ trạng thái chưa nạp model. Với hai phiên gọi đồng thời sau khi Qwen đã hoạt động, một lượt nhận kết quả Qwen sau 1,72 giây và lượt gặp model bận nhận câu trả lời nội bộ sau 100 ms. Khi cố ý giữ kết nối Chrome để thử lỗi mạng, giao diện mở lại nút gửi sau 10,22 giây rồi gửi thành công lượt kế tiếp. [Model chưa nạp](../artifacts/lmstudio-20261204/model-not-loaded.json) · [Hai yêu cầu đồng thời](../artifacts/lmstudio-20261204/concurrent-live.json) · [Lỗi mạng mô phỏng trên Chrome](../artifacts/lmstudio-20261204/browser-transport-timeout.json)

Bộ hồi quy có sẵn đạt **35/35 kiểm thử Python** và **138/138 kịch bản, 329/329 lượt** trên Chrome có cửa sổ khi tắt nhà cung cấp ngôn ngữ để kiểm tra đường xử lý nội bộ. Mô hình Bernoulli Naive Bayes đã huấn luyện vẫn làm đối chứng DDXPlus trong luồng chính. [Log Python](../artifacts/lmstudio-20261204/unittest.log) · [Biên bản 329 lượt Chrome](../artifacts/lmstudio-20261204/dialogue-chrome/semantic-check.json) · [Trạng thái Flask và model](../artifacts/lmstudio-20261204/flask-final-status.json)

## Chạy lại trên Windows

Sau khi nhập tệp GGUF trong LM Studio, nạp model với identifier dưới đây. Cấu hình tương ứng nằm trong `.env.example`.

```powershell
lms server start --bind 127.0.0.1 --port 1234
lms load qwen2.5-1.5b-instruct --context-length 2048 --parallel 1 --gpu off --identifier yai-qwen-1.5b
lms ps
.\start.ps1
```

Mở [web demo](http://localhost:10000/) và gửi “Tôi ho, nuốt nước bọt thấy như dao cắt”. Khi web hỏi về đau họng, trả lời “Có nghen” rồi “Tóm tắt giùm tui nghen”. Đọc `processing.understanding` trong `/api/case` để đối chiếu nhà cung cấp, thời gian và đường xử lý của lượt vừa gửi. [Hướng dẫn CLI LM Studio](https://lmstudio.ai/docs/cli)

