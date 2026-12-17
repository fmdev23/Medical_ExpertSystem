# Kết quả kiểm thử Phase 5.3.4

Mọi đường dẫn bằng chứng bên dưới tính từ `artifacts/phase5_3_4/` trên máy dự án, trừ khi ghi rõ khác. Python 3.14.3 trong `.venv`, Windows, Chrome 158.0.8127.108. Kiểm tra trên máy cục bộ. Không kích hoạt CI từ xa. Các lần chạy có thể dùng lại cùng kịch bản nên không cộng số lượt giữa các bảng.

## 1. So sánh trước và sau

Tập `tests/fixtures/orchestration.jsonl` được chốt trước khi sửa, SHA-256 văn bản UTF-8 chuẩn hóa xuống dòng LF là `100c4564d5595571caf7c5b3714c98f5662b7720007e6b8b9ad62641dc6828b7`. Kiểm tra hash khi nạp. Mỗi phiên dùng client riêng, SQLite thử nghiệm, cloud và mô hình bệnh tắt. Gửi `/api/chat`, đọc lại `/api/case` sau mỗi lượt. Một lượt phải đạt mọi điều kiện áp dụng, một phiên phải đạt mọi lượt.

| Đơn vị | Trước | Sau |
|---|---:|---:|
| Dev, phiên và lượt | 3/18 · 21/44 | 18/18 · 44/44 |
| Frozen, phiên và lượt | 15/28 · 102/116 | 28/28 · 116/116 |
| Toàn bộ phiên | 18/46 | 46/46 |
| Toàn bộ lượt | 123/160 | 160/160 |
| Riêng L1–L6, 10, 10, 11, 10, 10 và 12 lượt | 5/6 · 61/63 | 6/6 · 63/63 |
| Đúng toàn bộ mã và trạng thái facts | 156/160 | 160/160 |
| Hồ sơ tuổi, kể cả trường hợp cần để trống | 150/160 | 160/160 |
| Riêng các lượt cần có tuổi, nhóm hoặc tình trạng chưa cung cấp | 28/38 | 38/38 |
| Đúng mục tiêu câu hỏi đang chờ khi có nhãn | 30/33 | 33/33 |
| Tiếp tục nhận định | 0/20 | 20/20 |
| Số ứng viên đúng khi có nhãn | 22/27 | 27/27 |
| Đúng cụm nội dung được yêu cầu | 15/25 | 25/25 |
| Giữ đúng ngữ cảnh cảm xúc có gắn nhãn | 6/7 | 7/7 |
| Thời điểm, tần suất, hỏi làm rõ | 1/3 · 0/1 · 0/1 | 3/3 · 1/1 · 1/1 |
| Câu hỏi lạc sang hắt hơi trong nhóm kiểm tra liên quan | 5/5 | 0/5 |
| Câu hỏi trùng văn bản trong cùng phiên | 0/75 | 0/79 |
| Cờ khẩn đúng kỳ vọng | 160/160 | 160/160 |
| API khớp dữ liệu đọc lại | 160/160 | 160/160 |
| Thời gian POST p50 / p95 | 16,18 / 23,86 ms | 16,10 / 29,18 ms |

Điều kiện tiếp tục đòi hỏi `dialogue.action=assessment`, không còn chờ tuổi và có nội dung nhận định hoặc giới hạn phù hợp. Ở baseline một số câu vẫn có nội dung y tế, nhưng cả 20 lượt mang nhãn hành động khác. Chỉ số này đo hợp đồng điều phối. Kiểm tra lặp câu chỉ đo trùng văn bản, 5 trường hợp hắt hơi gồm các đầu vào tương tự. Không có đánh giá văn phong độc lập. Cờ khẩn gồm 3 lượt dương và 157 lượt âm, có lượt duy trì cảnh báo trong cùng phiên.

| Phép đo micro trên cặp (mã, trạng thái) | TP / FP / FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Mới hoặc thay đổi, trước | 96 / 1 / 3 | 98,97% | 96,97% | 97,96% |
| Mới hoặc thay đổi, sau | 99 / 0 / 0 | 100% | 100% | 100% |
| Tích lũy qua mọi lượt, trước | 349 / 1 / 5 | 99,71% | 98,59% | 99,15% |
| Tích lũy qua mọi lượt, sau | 354 / 0 / 0 | 100% | 100% | 100% |

Tính chênh lệch tập cặp hiện tại với lượt trước trong mỗi phiên, riêng cho dự đoán và nhãn. Phép đo tích lũy tính lại facts được giữ qua các lượt. Cả hai cùng chịu ảnh hưởng của parser và thao tác hợp nhất. Không đo F1 ký tự hoặc hiệu quả lâm sàng. p95 tăng 5,32 ms trong lần so sánh, p50 gần như giữ nguyên. Các lần đo đơn lẻ trên máy dùng chung có tải nền khác nhau, chưa đủ kết luận về thay đổi tốc độ. Phép đo POST không gồm GET đọc lại hoặc hiển thị.

Các bản ghi chính là `baseline.json`, `opening.json`, `final.json` và `final-metrics.json`. Lần mở đầu sau sửa đạt 116/116 lượt frozen. Đây là tập tổng hợp do Codex tạo. F01–F15 dùng chung phần mở đầu để thay đổi cách nói tuổi. Các phiên bao gồm nhóm tuổi, từ chối, câu hỏi nối tiếp, miền Tây và cảm xúc xen triệu chứng, có giao nhau. Tập đã chạy baseline, sau đó đã đọc để rà nội dung, nên không còn là kiểm định mù. Đặc biệt F12 và F14 từng qua tiêu chí cấu trúc dù câu trả lời chung chung. Đã thêm đối chứng lượt tiếp theo trong test và Chrome, giữ nguyên fixture và kết quả cũ.

## 2. Hồi quy

`unit-before.log` ghi 254/254, 22,838 giây. `discovery.log` ghi **262/262**, 21,678 giây, 0 lỗi, 0 bỏ qua. Tám test bổ sung gồm một test chạy bảng 160 lượt và bảy test ranh giới. `before/runs.json` và `final-suites/runs.json` lưu từng mảng tham số Python, thời gian và mã thoát. Hai lần đều có 26/29 lệnh trả mã 0. Một số evaluator vẫn trả 0 khi có sai lệch, nên đọc điểm từng nhóm bên dưới. Các fixture khóa cũ giữ nguyên. Bản ghi khóa mã chạy cục bộ dùng hash phiên bản đang đo và tên đường dẫn test đã chuyển, không ghi đè manifest lịch sử.

| Bộ | Kết quả sau sửa | Đối chiếu |
|---|---:|---|
| Phase 1, Phase 2 | 96/96, 133/133 | Giữ kết quả, gồm 8/8 cảnh báo Phase 2 |
| 2.1 Challenge, Holdout | 28/28, 26/26 | Hồi quy lịch sử |
| 2.1.1 Dev, Regression, Holdout | 15/15, 42/42, 18/18 | Các nhóm chấm không có lỗi |
| 2.1.2, Closure Screenshot, Closure Holdout | 104/104, 12/12, 41/41 | Các nhóm chấm không có lỗi |
| Follow-up, Follow-up gốc | 46/46, 46/46 | Hai phép chạy riêng |
| Hardening theo Phase 3 | 31/31 | Hợp đồng có `difficulty_swallowing` |
| Hardening gốc | facts 25/31, state 26/31 | Cả hai lần đều lỗi. Safety, lưu trữ, cấu trúc và nội dung 31/31. Kỳ vọng trước khi có mã khó nuốt riêng. |
| NLP v2, v3 | 21/21, 45/45 | Hội thoại |
| NLP v3 Dev, v3.0.3 Locked | 26/26 + 19/19, 8/8 + 6/6 | Ca đơn và lượt hội thoại |
| Phase 3 cũ, chặt, Follow-up | 39/39, 39/39, 33/33 | Follow-up có 2 TP và 31 TN |
| Phase 5.1 A Dev, Challenge | 61/61, 23/23 | Dữ liệu cục bộ |
| 5.3.1, 5.3.2 | 90/90, 52/52 | Theo evaluator từng phase |
| 5.3.3 mock | 57/57 | Đề xuất mô phỏng |
| 5.3.3 offline | 54/57, facts 55/57 | D02 thiếu facts và cảm xúc, F02 sai cảm xúc và ý định, F08 thiếu facts và thuộc tính. Trùng ID và lượt với `artifacts/phase5_3_3/offline-final/result.json`. |
| NLP Catalogue | 1.237/1.302 | 65 cặp mã và biến thể sai giống baseline |
| Legacy, Legacy Adult | 158/329, 313/329 | 171 và 16 cặp ca/lượt lỗi giống baseline. Bản Adult có mở đầu khai tuổi. |

Ba lệnh mã thoát 1 là `legacy`, `legacy-adult`, `hardening-original`. Không quy tất cả lỗi Legacy cho tuổi vì vẫn có lỗi khi thêm tuổi. Các kiểm tra Phase 4, 5 và 5.2 có trong unit discovery. Không huấn luyện lại mô hình hoặc đo lại toàn bộ nghiên cứu của từng giai đoạn. Trong quá trình phát triển có hai lỗi câu trả lời ở `comparison/` và `chrome-history/`. Kết quả sau khắc phục nằm trong `final-suites/` và `chrome-final/`.

## 3. Flask, Chrome và SQLite

- `age-interruption/app.log` ghi tiến trình `python app.py` thực trên loopback, cổng 63584. Hai phiên, 8 lượt qua Chrome, mỗi phiên kết thúc bằng “22”. Trình duyệt đạt, bước ghép SQLite đầu tiên vướng hai kết quả cùng số lượt và cùng câu cuối. Đối chiếu lại theo lịch sử ghi nhận 2/2 phiên, phép thử chèn hồ sơ sai vào bản ghi đối chứng đã bị từ chối. Xem `age-interruption/verified.json`. Không sửa database để cho qua.
- `chrome-context/` là lần chạy offline mở rộng bằng `python -B app.py` và Chrome thật qua Playwright, `DIAGNOSIS_MODEL=auto`, trạng thái `research_only`. **53/53 lượt, 9/9 phiên** D01, D03, D05, D08, F12, F14, L4, L5, L6. Có 42 SSE, 11 JSON, 0 lỗi trình duyệt ghi nhận. p50/p95 71,20/178,86 ms. Kiểm tra DOM, chip, facts, kết quả, tuổi, hành động và reload theo kịch bản. D01 rút ứng viên khi sửa tuổi. L4 lượt 8 có Cảm lạnh và Dị ứng. F12 tiếp tục nhận định, F14 không gán số mới vào tuổi.
- `chrome-context/restart/result.json` xác nhận 2/2 phiên khôi phục qua khởi động lại Flask, trả lời tiếp câu hỏi tuổi rồi reset riêng một phiên. `final-chrome/` có 45 lượt con, `chrome-live/` có 6 lượt. Đối chiếu hồ sơ, tên ứng viên và nội dung trả lời cuối với SQLite khớp 7/7 và 3/3 phiên. DB thử nghiệm riêng, đọc lại ở chế độ chỉ đọc.
- `chrome-final/runs.json` ghi 8 nhóm hồi quy đạt **269/269** lượt qua UI và bộ chấm tương ứng. Phase 3 có 39, Hardening revision 31, Closure có 12 và 41, 2.1.1 có 42, 2.1.2 có 44 + 20 + 40. Đây là phép chạy cục bộ.
- Ảnh quan trọng trong `chrome-context/` gồm `tiep-tuc-nhan-dinh.png`, `hai-nhom-dau-hieu.png`, `F12.png` và `F14.png`. Xem cùng `suite.json`, `browser.json`, `result.json` và `sessions.sqlite3`, không suy từ ảnh riêng lẻ.

## 4. Provider và fallback

Chrome live sử dụng Groq `openai/gpt-oss-20b` với dữ liệu mô phỏng. `chrome-live/result.json` ghi 6/6 lượt qua UI, 3/3 phiên khớp SQLite, 5 yêu cầu HTTP 200 hợp lệ và một lượt `safety_first` không gọi mạng. p50/p95 toàn lượt 1.910,36/2.961,93 ms. Hai lượt trả lời tuổi được nhận tại máy. Có đề xuất bị bộ kiểm tra loại bỏ. Không ghi nhận triệu chứng mới chỉ do cloud cung cấp. Lần live này thực hiện trước điều chỉnh riêng F12/F14, không gồm hai ca đó. Đã kiểm tra lại hồ sơ bằng trình đối chiếu mới. Tại lần thăm dò `browser-cloud/`, 3 lượt thành công, 1 timeout, 1 cooldown, 1 Safety. Luồng dự phòng vẫn qua kiểm tra UI. Lỗi xác thực, giới hạn 429 và đầu ra sai còn được kiểm bằng mô phỏng. Không có phép đo live cho OpenRouter hoặc TokenRouter trong đợt này.

`matrix/groq.json` và `matrix.log` ghi riêng 21 lần gọi thực trên 7 nhóm, mỗi nhóm 3 ca. Gồm trực tiếp, nhiều triệu chứng, địa phương, phủ định, đính chính, pending và cảm xúc. Có 20 đầu ra hợp lệ, 1 sai cấu trúc, **7/21** qua mọi kiểm tra ngữ nghĩa. TP 24, FP 5, FN 8, precision 82,76%, recall 75,00%, F1 78,69%. Đúng chủ thể 18/20, ý định 18/20, thuộc tính 2/12. p50/p95 API 916,63/1.988,72 ms. Chênh lệch giữa thời gian UI offline và live còn phụ thuộc kịch bản, tải máy và mạng. Không diễn giải phép trừ hai phân vị như chi phí nhân quả.

## 5. Lệnh chạy lại

PowerShell tại thư mục gốc, Chrome, Node và Playwright đã cài cục bộ. Dùng thư mục mới mỗi lần. Chạy riêng hai lệnh cuối khi muốn gọi Groq thật với dữ liệu mô phỏng và cấu hình hợp lệ. Dịch vụ có thể tính phí.

```powershell
$p = '.\.venv\Scripts\python.exe'
$r = 'artifacts/phase5_3_4/replay-' + (Get-Date -Format yyyyMMdd-HHmmss)
New-Item -ItemType Directory -Path $r -ErrorAction Stop | Out-Null
$env:PYTHONUTF8 = '1'
$env:CHAT_PROVIDER = 'disabled'
$env:ALLOW_CLOUD_CHAT = 'false'
& $p -B train.py --check-setup
& $p -B -m unittest discover -v
& $p -B -m tests.test_orchestration --output "$r/turns.json"
& $p -B -m scripts.evaluate_phase5_3_3 --mode offline --output "$r/offline"
& $p -B -m scripts.evaluate_phase5_3_3 --mode mock --enforce --output "$r/mock"
$env:YAI_BROWSER_HEADLESS = '1'
$env:YAI_PLAYWRIGHT_PATH = (Resolve-Path 'artifacts/phase5_2/browser-driver/node_modules/playwright').Path
& $p -B -m tests.check_orchestration --output "$r/chrome"

# Tùy chọn có mạng
& $p -B -m tests.check_orchestration --cloud --output "$r/live"
& $p -B -m scripts.benchmark_phase5_3 --providers groq --output "$r/matrix"
```

Để tái lập các bộ lịch sử, xem `final-suites/runs.json`, trường `cmd` sau executable Python. Thay thư mục đích bằng thư mục mới, dùng bản khóa phù hợp với phiên bản mã. Với Chrome cũ, `chrome-final/runs.json` có lệnh và đường dẫn dữ liệu từng nhóm. Phải cấp cổng và SQLite mới khi khởi chạy lại. Các tệp trong `.codex/work/phase_5_3_4/` là công cụ điều tra, không phải phụ thuộc của ứng dụng.
