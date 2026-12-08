# Nghiệm thu Y-AI Phase 2.1.2 Closure

**ACCEPTED trong phạm vi nghiệm thu kỹ thuật.** Ngày 08/12/2026. Commit nền `23e3e4a68383f3ebded981fad88c0ebad36ff74e`, nhánh `main`. Cơ chế tiếp nhận lời kể, trạng thái triệu chứng và phản hồi được sửa trực tiếp trong workspace gốc. [Kiểm toán, nguyên nhân và sơ đồ luồng](PHASE2_1_2_CLOSURE_AUDIT.md)

## Kết quả hội thoại nguyên văn

Trong cùng một phiên, Y-AI tiếp nhận lời tâm sự, hỏi rõ cảm giác không khỏe, ghi nhận chóng mặt lúc thức dậy và đau khi nuốt. Lượt làm rõ sau đó gắn “sáng nay” với chóng mặt. “Không ảnh hưởng nhiều” cập nhật mức ảnh hưởng nhẹ. Khi người dùng lặp lại mô tả đau khi nuốt, phản hồi xác nhận ngắn và facts vẫn nhất quán.

Ở lượt sốt cao và ho khan, sidebar hiện một thẻ Sốt cao. Lượt đau bụng và buồn nôn được báo là thông tin bổ sung. Câu cuối dùng toàn bộ dấu hiệu đang có, giải thích vì sao chưa đủ căn cứ xác định bệnh, hỏi số đo nhiệt độ và nêu hướng đi khám có nguồn. [12 tin nhắn nguyên văn](../data/phase2_1_2_closure_screenshot.jsonl)

| Trục kiểm tra nguyên văn qua API | Baseline | Closure |
|---|---:|---:|
| Lượt đạt đồng thời mọi điều kiện | 2/12 | 12/12 |
| Facts và phạm vi chủ thể | 3/12 | 12/12 |
| Trạng thái hội thoại và hồ sơ | 10/12 | 12/12 |
| Nội dung phản hồi theo oracle đã chốt | 5/12 | 12/12 |
| Safety | 12/12 | 12/12 |
| API và SQLite nhất quán | 12/12 | 12/12 |

## Hồi quy và tập giữ riêng

| Bộ kiểm thử | Kết quả | Ghi chú |
|---|---:|---|
| Unit/API | 122/122 | 110 test baseline và các đối chứng Closure |
| Legacy nguyên bản | 158/329 | Cùng 171 lượt lệch tại baseline, tập gốc giữ nguyên |
| Legacy có lượt khai tuổi người lớn | 329/329 | Phép hồi quy riêng, tuổi 30 được khai cho từng phiên thử |
| Phase 1 | 96/96 | Intent và điều kiện theo từng lượt |
| Phase 2 | 133/133 | Gồm 8/8 lượt cảnh báo theo tiêu chí của bộ |
| Phase 2.1 challenge và holdout cũ | 28/28 và 26/26 | Chấm theo oracle lịch sử |
| Phase 2.1.1 development, regression, holdout | 15/15, 42/42, 18/18 | API với DDXPlus tắt |
| Phase 2.1.2 regression | 104/104 | API với DDXPlus tắt |
| NLP v2, v3 development và v3.0.3 locked | 21/21, 45/45, 14/14 | Tập khóa gồm 8 câu riêng và 6 lượt hội thoại |
| Danh mục triệu chứng | 1.225/1.302 | Giữ nguyên số lượt và tập lỗi so với lần đo trước |
| Holdout Phase 2.1.2 Follow-up | Intent 45/46, nội dung 46/46 | Còn khác nhãn intent tại FINAL-11 lượt 13 khi người dùng tự khai tuổi. Tuổi và facts được lưu đúng |
| Holdout Closure lần mở đầu | 41/41 trên từng trục | 3 phiên, dài 5, 16 và 20 lượt |
| Chrome nguyên văn, holdout, Phase 2.1.1, Phase 2.1.2 | 12/12, 41/41, 42/42, 104/104 | Bản cuối, giữ riêng các cấu hình có và không có DDXPlus |
| Đối chiếu bản ghi nguồn qua Chrome | 4.832/4.832 | HTTP/UI và dữ kiện nguồn đều khớp. DDXPlus được dùng để đối chiếu ở 110 bản ghi |
| Legacy có lượt khai tuổi qua Chrome | 329/329 | Chạy thực tế 138 kịch bản |
| Lưu và khởi động lại SQLite | 20/20 phiên, 157 lượt | Dùng cùng dữ liệu và khóa QA qua hai tiến trình Flask, reset một phiên không ảnh hưởng các phiên khác |

Holdout Closure đạt 12/12 nhãn intent được chỉ định, 2/2 điều kiện thời gian, 41/41 chủ thể, 1/1 pending được chỉ định và 41/41 tiêu chí nội dung. Safety ghi 3 lượt cần giữ cảnh báo, 38 lượt không cảnh báo, 0 dương tính giả và 0 âm tính giả theo oracle. Tập khóa NLP v3.0.3 ghi 4 cảnh báo đúng và 10 lượt không cảnh báo đúng. Các con số áp dụng cho những tập kỹ thuật đã chạy. Hash của [holdout Closure](../data/phase2_1_2_closure_holdout.jsonl) là `4e5345bb57a49f51d84d16d31c3250418151b5bfc1b392660db48c72de547c94`.

## Bằng chứng chạy ứng dụng

Kịch bản nguyên văn và holdout được gửi từ ô nhập liệu của Google Chrome 158.0.8127.108 khi Flask chạy từ workspace bằng Python trong `.venv` với lệnh `python -B app.py`. Lần đo nghiệm thu dùng `http://127.0.0.1:10097`, provider chat và DDXPlus tắt. Playwright xác minh phản hồi DOM so với SSE/JSON, dữ kiện ở sidebar, kết quả xét theo từng chủ thể, tải bản tóm tắt, F5, reset và cách ly tab.

Mỗi bộ Chrome trong bảng ghi 0 lỗi trang và 0 lỗi console trên trang kiểm thử. Phiên dài kiểm tra thêm trường hợp mất kết nối và SSE dừng giữa chừng. Một lần thử chạy nối các bộ dài trên server thường gặp HTTP 429 do hạn mức 60 lượt POST mỗi phút. Kịch bản nguyên văn và holdout được chạy lại trên server thường. Hai bộ hồi quy dài dùng một server QA loopback với Flask testing mode và DDXPlus `auto`, giữ cấu hình hạn mức của `app.py` nguyên trạng.

Thời gian từ gửi tới khi giao diện hiện xong phản hồi ở kịch bản 12 lượt có p50/p95 lần lượt là 104,88/1.505,92 ms ở baseline và 57,85/1.281,05 ms ở bản Closure. Holdout Closure đo được 64,55/118,08 ms. Phép đo gồm cả lượt khởi động lạnh và mẫu nhỏ. Trong một lượt đo trước nghiệm thu trên cùng máy, working set của tiến trình Flask tăng từ khoảng 44 lên 160 MiB sau khi chạy các ca Chrome. Số này mô tả lần đo cục bộ, với DDXPlus và provider chat tắt.

Biên bản kỹ thuật, ảnh và SQLite riêng được giữ dưới `artifacts/phase2.1.2-closure/`. Thư mục `baseline/` có kết quả trước sửa. Thư mục `signoff/` giữ unit/API, Chrome, khóa phiên bản và kết quả SQLite của bản cuối. Hội thoại thăm dò sử dụng màn hình chat thật và phản hồi của lượt trước để chọn lượt kế tiếp. Transcript được lưu riêng trong `release/explore.json` và là dữ liệu phát triển.

Biên bản commit, đối chiếu `origin/main` và GitHub Actions được lưu trong `signoff/git-release.json` sau khi hoàn tất đẩy mã.

Đã đối chiếu hash bốn file nguồn của ba bộ dữ liệu cùng ba checkpoint trong `release/sources-integrity.json`. Checkpoint DDXPlus mặc định có SHA-256 `325d6c144f92c565768afecc48f2a911d343c76b02c7209001bb036c4093310c`. `artifacts/experiments.csv` có 21 dòng, gồm bảy thuật toán trên từng bộ riêng biệt. Các số dưới đây là kết quả huấn luyện đã lưu từ trước. [Danh mục nguồn dữ liệu](../data/datasets.json)

| Bộ dữ liệu | Mô hình được chọn | Test Macro-F1 đã lưu | Vai trò |
|---|---|---:|---|
| DDXPlus English v2 | Bernoulli Naive Bayes | 0,9953 | Đối chiếu trong chat khi đủ điều kiện |
| UCI Early Stage Diabetes | ExtraTrees | 0,8951 | Benchmark độc lập |
| UCI Acute Inflammations | Logistic Regression | 1,0000 | Benchmark độc lập |

DDXPlus chứa ca mô phỏng do nhóm phát hành tạo. Early Stage Diabetes dùng bảng hỏi từ bệnh nhân tại Sylhet Diabetes Hospital. Acute Inflammations do chuyên gia xây dựng để thử hệ chuyên gia tiết niệu. Bản ghi dùng qua Chrome là các giá trị lấy từ file nguồn đã đối chiếu hash và diễn đạt lại thành tin nhắn. [DDXPlus](https://github.com/mila-iqia/ddxplus#availability) · [UCI Early Stage Diabetes](https://doi.org/10.24432/C5VG8H) · [UCI Acute Inflammations](https://doi.org/10.24432/C5V59S)

## Tái hiện trên Windows

Tại thư mục dự án, chọn đường dẫn SQLite thử nghiệm mới và cổng loopback đang trống.

```powershell
$env:CHAT_PROVIDER = 'disabled'
$env:ALLOW_CLOUD_CHAT = 'false'
$env:DIAGNOSIS_MODEL = 'disabled'
$env:HOST = '127.0.0.1'
$env:PORT = '10097'
$env:YAI_STORE_PATH = Join-Path $PWD ("artifacts/closure-recheck-" + [guid]::NewGuid() + ".sqlite3")
& .\.venv\Scripts\python.exe -B app.py
```

Trong terminal thứ hai, dùng Chrome đã cài và Playwright. Đặt `YAI_PLAYWRIGHT_PATH` nếu Playwright nằm ngoài đường dẫn tìm gói mặc định của Node. Chọn thư mục kết quả mới cho mỗi lần chạy.

```powershell
$py = '.\.venv\Scripts\python.exe'
$run = Join-Path 'artifacts' ('closure-replay-' + [guid]::NewGuid())
$env:DIAGNOSIS_MODEL = 'disabled'
$suite = 'data/phase2_1_2_closure_screenshot.jsonl'
node scripts/check_phase2_chrome.mjs http://127.0.0.1:10097 "$run/chrome.json" $suite
& $py -B -m scripts.evaluate_phase2_1_1 --suite $suite --chrome-report "$run/chrome.json" --model disabled --enforce --output "$run/grade.json"
& $py -B -m unittest -v
```

## Giới hạn

Độ tự nhiên còn phụ thuộc vào các cấu trúc tiếng Việt đã có và tham chiếu trong phiên. Các mốc đa triệu chứng, thời điểm không có chủ thể rõ và mô tả cảm giác lẫn lộn vẫn có thể cần hỏi thêm. Holdout và hội thoại nhập vai chưa có kiểm định độc lập hoặc thẩm định lâm sàng.

Các file runtime sửa là `app.py`, `chatbot.py`, `conversation.py`, `intent_router.py` và `nlp.py`. Bộ chấm, Chrome runner và workflow CI được cập nhật để kiểm tra dữ kiện chiếu lên giao diện và chạy lại fixture nguyên văn. Hai fixture Closure và `test_phase2_1_2_closure.py` cung cấp các ca đối chứng mới.
