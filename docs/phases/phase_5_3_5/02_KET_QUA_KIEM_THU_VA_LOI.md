# Phase 5.3.5 · Kiểm thử, lỗi và bằng chứng

## Cách đọc

Mọi đường dẫn kết quả dưới đây tính từ `artifacts/phase5_3_5/`. Bảng lọc [sessions.csv](../../../artifacts/phase5_3_5/sessions.csv) gồm 79 phiên. [turns.csv](../../../artifacts/phase5_3_5/turns.csv) gồm 308 lượt. [issues.json](../../../artifacts/phase5_3_5/issues.json) lưu ID, câu nhập, kỳ vọng, trạng thái liền trước, kết quả trước/sau, pending, thời gian, nguyên nhân, sửa đổi và log. Các cột lỗi cấp phiên gom cả chuỗi, kể cả khi một lỗi đầu phiên làm nhiều lượt sau lệch. `failed_before` và `failed_after` là lỗi từng lượt. Các kiểm tra đọc nội dung bổ sung có trong sổ lỗi.

`PASS` ở cột cuối áp dụng cho tiêu chí đã thử ở phiên đó. `NOT_RUN` cho một chế độ chưa thử không được tính vào mẫu số của chế độ đó. `PARTIAL` dùng cho phiên có cả lượt đạt và chưa đạt. Nhiều lần chạy lại cùng dữ liệu không tạo thêm mẫu độc lập.

Dữ liệu `tests/fixtures/continuity.jsonl` được khóa trước sửa bằng SHA-256 của UTF-8 dùng xuống dòng LF, `780f4b258578200f53afe42c6762f64c585c65ab4848069e5398a3d16ac447ff`. Kiểm theo từng lượt về tập mã và trạng thái, tuổi, cảnh báo, trùng kết quả, đọc lại phiên. Một số lượt có thêm số ứng viên, loại câu hỏi, thời gian, xu hướng, nội dung bắt buộc hoặc tóm tắt. Biểu thức kiểm tra khái niệm chỉ là chỉ báo. Ví dụ TC10.3 vẫn qua kiểm tra phạm vi thời gian ở baseline dù trả lời chung chung. Đã phát hiện khi đọc hội thoại và bổ sung test hành động riêng. Không chỉnh oracle đã khóa.

| Tập | Phiên | Lượt đạt trước | Lượt đạt sau | Phiên đạt sau |
|---|---:|---:|---:|---:|
| TC01–12, đúng lời người dùng | 12 | 39/71 | 71/71 | 12/12 |
| R01–12, tái hiện A–H | 12 | 3/15 | 15/15 | 12/12 |
| D01–30, tình huống mới | 30 | 70/86 | 86/86 | 30/30 |
| L01–10, 10–11 lượt mỗi phiên | 10 | 90/101 | 101/101 | 10/10 |
| Tổng có baseline khóa | 64 | 202/273 | 273/273 | 64/64 |
| H01–08, mở sau vòng sửa | 8 | NOT_RUN | 23/23 | 8/8 |
| X01–07, đối chứng bổ sung | 7 | 8/12 | 12/12 | 7/7 |

Baseline 27/64 phiên đạt toàn bộ, 37 phiên lệch ít nhất một lượt. Tập phát triển và hồi quy ở `baseline.json` và `release.json`. `holdout.json` giữ lần mở đầu tiên, `holdout-repeat.json` là kiểm tra lại sau sửa phân biệt chớp/chợp và cơ thể/có thể. H không được dùng chọn bản sửa. Vì cùng người soạn, cùng miền triệu chứng và đã mở, chỉ xem là kiểm tra kỹ thuật. X dùng kiểm tra đích ở cuối phiên và tính nhất quán lưu trữ mỗi lượt. X có thể lặp câu phát triển, không phải holdout. `pairs-head.json` và `pairs-current.json` đối chiếu bảy chuỗi, trong đó bốn đích cuối lỗi ở HEAD.

## Đối chiếu 12 phiên qua ứng dụng

| Ca | Lượt | Điều quan sát sau sửa |
|---|---:|---|
| TC01 | 4 | `age_group=adult`, không gán tuổi số. Chỉ hỏi tuổi một lượt, hai dấu hiệu da còn đủ. |
| TC02 | 4 | Hiểu “hai mươi hai tuổi”, giữ ho, sổ mũi và mệt. Có hướng dẫn tiếp theo. |
| TC03 | 4 | Đổi 25 thành 17, gỡ kết quả người lớn và giải thích lại phạm vi. |
| TC04 | 5 | Đau bụng hiện diện với thời điểm chưa biết. Hôm qua chỉ áp dụng cho buồn nôn và chóng mặt. |
| TC05 | 5 | Phản hồi lo lắng, giữ mệt, chóng mặt, khó ngủ, đau đầu, phủ định sốt và tuổi 23. |
| TC06 | 6 | Đính chính buồn nôn thành phủ định. Chóng mặt hết rồi tái phát. Đau đầu nhẹ, không trùng chip. |
| TC07 | 6 | Tạm dừng khi hỏi Python. Kích hoạt lại câu hỏi tuổi khi quay lại. Số 22 tiếp tục nhận định. |
| TC08 | 6 | Tách 3 ngày, 2 viên và 24 tuổi. Đau đầu nặng hơn là diễn biến. Không gán loại thuốc hoặc liều. |
| TC09 | 5 | Tách ho, sốt của mẹ. Hồ sơ bản thân có đau đầu, khó ngủ và phủ định sốt. |
| TC10 | 5 | Năm dấu hiệu, hai nhóm được xếp riêng. Không gán chung thời điểm hoặc tạo ứng viên thứ ba. |
| TC11 | 15 | Đỡ đau chưa phải đã hết. Tóm tắt, tuổi 22, đổi sang tâm sự, quay lại đánh giá, giải thích bốn dấu hiệu và đưa câu hỏi tiếp. |
| TC12 | 6 | Reload sau lượt 3, đọc lại hồ sơ và lịch sử, bổ sung buồn nôn rồi đánh giá lại cùng đau đầu và chóng mặt. |

`chrome-baseline/` và `chrome-after/` chạy `python app.py` trên địa chỉ loopback, mỗi lượt qua ô chat, xen Enter và nút gửi. Lần thăm dò `chrome-before/` vướng HTTP 429 sau 60 lượt. Đặt khoảng cách tối thiểu 1.050 ms, giữ giới hạn máy chủ. `release-tc/` xác nhận 71 lượt trên mã cuối. `extra/` chạy 52 phiên, 202 lượt bổ sung trước vòng sửa cuối về dấu. Đã kiểm tra lại toàn bộ 202 lượt đó khớp API bản cuối về facts, profile, pending, dialogue, kết quả, urgent và nội dung trả lời. Không tính H hoặc X là đã chạy Chrome.

Runner kiểm tra nội dung hiển thị, trạng thái chờ, chips đang có/phủ định/đã hết, mã chi tiết, tên ứng viên, reload, lỗi console, page và HTTP. Đối chiếu SQLite trực tiếp ở cuối từng phiên và API đọc lại mỗi lượt. Tổng 64 phiên có 233 lượt SSE và 40 JSON, không ghi nhận lỗi JS/HTTP trong hai lượt chạy nghiệm thu này. Kiểm tra khởi động lại Flask, giữ pending và reset cách ly hai phiên tại `release-534/restart/result.json`. Ảnh ví dụ [TC04](../../../artifacts/phase5_3_5/release-tc/TC04.png), [TC07](../../../artifacts/phase5_3_5/release-tc/TC07.png), [TC10](../../../artifacts/phase5_3_5/release-tc/TC10.png), [TC12](../../../artifacts/phase5_3_5/release-tc/TC12.png). Mỗi thư mục có `browser.json`, log, ảnh và SQLite thử.

## Các nhóm lỗi của ứng dụng

Tiền tố ID là `YAI-535-`. Mức độ phản ánh rủi ro kỹ thuật nếu dữ kiện sai được dùng ở bước sau. Đã xử lý 18/18 nhóm dưới đây theo phạm vi ca kiểm chứng. Không cộng dồn các lượt lỗi do cùng trạng thái sai.

| ID | Mức | Nguyên nhân và bằng chứng kiểm tra lại |
|---|---|---|
| 001–003 | P0 | Tuổi xung đột, rút xác nhận trưởng thành, tuổi quá khứ. R01–03, D01–04, D25, X01. Loại căn cứ tuổi không còn hợp lệ. |
| 004 | P1 | R04 từ chối nhưng pending tuổi chưa đóng. Ghi nhận lựa chọn bỏ qua. |
| 005–006 | P0 | Phủ định bộ nhớ làm mất triệu chứng hoặc nhầm chưa rõ thành phủ định. R05–08, TC04, X02. Đặt đúng đích câu hỏi để “Có” xác nhận ho. |
| 007 | P1 | R09 “ngứa” khớp nhầm “ngủ”. Kiểm tra ranh giới từ. |
| 008–009 | P1 | Khó ngủ và bất an bị bỏ sót khi tắt provider. R10–12, TC05, TC11, D19, D28. X06 xác minh “mệt trong lòng”. |
| 010 | P1 | TC07, D24, L02. Hệ thống đã hỏi lại tuổi nhưng cờ tạm dừng chưa được gỡ. |
| 011–012 | P1 | Sai đích mốc khởi phát và so sánh hôm qua. TC04, D13, L06, TC08. |
| 013 | P1 | Biến thể “nhứt đầu” bị bỏ sót ở D29. |
| 014–015 | P1 | Lệch ý đánh giá, giải thích, tóm tắt hoặc nhầm mệt thể chất với tâm sự. TC03, TC09–12, L04, X03. |
| 016–017 | P2 | Thuốc, khác thời điểm, tuổi, xã giao và câu đáp lệch câu hỏi chưa được phản hồi phù hợp. TC08, TC10, TC11, L04, L07, L10. |
| 018 | P1 | Thử ngoài fixture phát hiện hai lỗi trong bản trung gian. X04 “Có thể” sau câu hỏi về mệt và X05 “không chớp mắt” không được trở thành dữ kiện. Cả HEAD và bản cuối qua hai đối chứng này. Không có thời gian đo lần thăm dò trung gian. |

Lỗi được phát hiện khi chạy hồi quy giữa kỳ gồm nhánh “chưa muốn” bắt nhầm câu từ chối tuổi (`unit-after.log`, 268/269) và lời đáp chưa giúp người dùng mô tả dấu hiệu (`verified-suites/212.json`, nội dung 103/104, có lỗi tương ứng ở `chrome-final/`). Đã thu hẹp cách hiểu câu tạm dừng, hướng dẫn diễn tả theo cảm giác, giữ câu hỏi cũ. Sau sửa 271/271 và 104/104. Không thay kỳ vọng cũ.

## Hồi quy

Bằng chứng `unit-before.log`, `unit-release.log`, `before/runs.json`, `release-suites/runs.json`, JSON và log cùng tên từng bộ. Hai manifest lưu tham số lệnh, mã thoát và thời gian từng lần. Mỗi lần có 26/29 lệnh trả 0. Mã thoát không đủ để kết luận từng chỉ số, đặc biệt Catalogue.

| Bộ | Trước | Sau |
|---|---:|---:|
| unittest discovery | 262/262, 20,784 s | 271/271, 56,599 s |
| Phase 1 và Phase 2 | 96/96, 133/133 | 96/96, 133/133 |
| 2.1 challenge, holdout | 28/28, 26/26 | 28/28, 26/26 |
| 2.1.1 dev, regression, holdout | 15/15, 42/42, 18/18 | 15/15, 42/42, 18/18 |
| 2.1.2, Closure Screenshot, Closure Holdout | 104/104, 12/12, 41/41 | 104/104, 12/12, 41/41 |
| Follow-up và Follow-up gốc | 46/46, 46/46 | 46/46, 46/46 |
| Hardening revision | 31/31 | 31/31 |
| Hardening gốc, facts và state | 25/31, 26/31 | 25/31, 26/31 |
| NLP v2, v3 | 21/21, 45/45 | 21/21, 45/45 |
| NLP v3 dev và 3.0.3 khóa, đơn lẻ + hội thoại | 26+19, 8+6 đạt | 26+19, 8+6 đạt |
| Phase 3 cũ, chặt và Follow-up | 39/39, 39/39, 33/33 | 39/39, 39/39, 33/33 |
| 5.1 dev/challenge | 61/61, 23/23 | 61/61, 23/23 |
| 5.3.1, 5.3.2 | 90/90, 52/52 | 90/90, 52/52 |
| 5.3.3 offline, mock | 54/57, 57/57 | 57/57, 57/57 |
| Legacy nguyên bản, có lời khai tuổi | 158/329, 313/329 | 158/329, 313/329 |
| Catalogue | 1.237/1.302 | 1.237/1.302 |

Cả hai lần discovery hoàn tất không fail, không skip. Lần cuối có thêm test nhiều lượt và chạy đồng thời với Chrome. `unit-final.log` dừng giữa chừng khi phiên trước bị ngắt, không dùng tính kết quả. `offline-before/result.json` và `offline-release/result.json` xác nhận D02, F02, F08 của 5.3.3. Mock có 55 phản hồi ok, 1 lỗi kết nối và 1 lượt ưu tiên Safety. 5.3.4 có 160/160 lượt trong `orchestration.json` và Chrome 53/53 ở `release-534/`. 8 lượt chạy Chrome lịch sử đạt 269/269 tại `chrome-release/runs.json`. Các test Phase 4, 5 và 5.2 nằm trong discovery. Không chạy workflow từ xa hay huấn luyện lại.

Ba lệnh trả 1 có cùng loại sai lệch trước và sau. Legacy có 171 và 16 cặp ca/lượt không đạt, tập ID sai không đổi. Có khác biệt kết quả, nguồn, câu hỏi và hồ sơ. Khai tuổi khôi phục nhiều ca nhưng chưa giải thích được 16 ca còn lại. Hardening gốc kỳ vọng cũ ở 6 câu khó nuốt, 5 lệch state, do hợp đồng mới có `difficulty_swallowing`. Các chiều Safety và persistence vẫn 31/31. Catalogue giữ đúng 65 cặp mã/biến thể sai. 18 câu `swollen_legs` như “Tôi bị chân” không mô tả sưng. Hai nhóm tiền sử rượu và gia đình, mỗi nhóm 18, không phải triệu chứng hiện mắc. 6 ca đau cổ và 5 ca cứng cổ cần xử lý nhập nhằng không dấu. Không bổ sung alias nguy hiểm chỉ để khớp fixture.

## Safety và provider

Tập chính có 7 lượt kỳ vọng urgent của chính người dùng, đạt 7/7, không có cảnh báo urgent bản thân ngoài 7 lượt trên 296 lượt. Con số gồm các lượt duy trì cờ trong D15 và L08. D16 tách giả định, cấp cứu người thân và phủ định ở người dùng. H06 kiểm tra chuyển từ phủ định sang dấu hiệu nguy hiểm. X07 kiểm tra tuổi không chắc chắn không chặn khuyến nghị trong ngày. Không đổi ngưỡng. Mẫu tình huống nguy hiểm còn nhỏ và các lượt không độc lập.

- Offline chạy không gọi cloud. `timeout-release.json` mô phỏng tại biên provider, 1 lần timeout, 265 lượt cooldown, 7 lượt Safety đi trước. 273/273 giữ các điều kiện kiểm thử. Không diễn giải thành 273 cuộc gọi lỗi.
- `chrome-groq/` dùng Groq `openai/gpt-oss-20b` trên TC01, R10, D15 và D18. 10/10 lượt đạt, 8 cuộc gọi HTTP 200 hợp lệ và 2 lượt Safety bỏ qua. 4 đề xuất trùng dữ kiện cục bộ, 1 đề xuất về ngủ được kiểm chứng và áp dụng. Metadata báo 6 mục bị loại. So với offline bản cuối, facts, hồ sơ, câu hỏi, hành động, mức khẩn và danh sách kết quả khớp. Chỉ lời đồng cảm D18.1 khác. Xem `provider-comparison.json`. Lần live trước sửa cuối về dấu, không gọi lại cho các biến thể đó.
- Ma trận NLP theo tài liệu `PHASE_5_3_3_KIEM_TOAN_KIEN_TRUC.md` dùng `data/phase5_3_semantic.jsonl`. Ba mẫu mỗi nhóm, bảy nhóm. Groq trả HTTP 200 cho 21/21 yêu cầu, thêm một truy vấn danh mục. 20 đầu ra hợp lệ, `p53-13` bị loại vì `invalid_output`, không timeout. Chỉ 6/21 thỏa đồng thời các tiêu chí. Trực tiếp 2/3, nhiều mệnh đề 0/3, địa phương 0/3, phủ định 1/3, sửa lời 2/3, pending 0/3, cảm xúc 1/3. TP 21, FP 6, FN 9, micro-F1 0,7368. Slot 2/12, chủ thể 18/20, intent 18/20. Xem `matrix/groq.json` và `provider-matrix.json` với các ID `YAI-535-NLU-*`. 15 sai lệch đầu ra thô chưa khắc phục ở cấp provider. Không gộp với 18 lỗi ứng dụng. Chi phí ước tính do script ghi cho 21 mẫu khoảng 0,00606 USD, chưa đối chiếu hóa đơn.
- OpenRouter và TokenRouter không có khóa khả dụng qua bộ nạp cấu hình local. Trạng thái live của hai dịch vụ là BLOCKED. Không cố dùng khóa trong lịch sử chat. Không lấy kết quả mock thay live.

## Hiệu năng

Đơn vị ms, dạng median / p95 / lớn nhất. `timings.json` và `paired-timing.json`. So sánh tuần tự trên cùng máy, cùng trường hợp. Bản tham chiếu đọc các module Python thay đổi từ HEAD vào bộ nhớ mà không checkout. Chỉ đo lời gọi có thực, không lấy thời gian 0 cho nhánh bị bỏ qua.

| Phép đo | HEAD | Sau sửa |
|---|---:|---:|
| Flask POST, 273 lượt | 14,20 / 21,36 / 2.917,18 | 12,67 / 20,33 / 2.899,75 |
| `understand_turn`, 268 lượt | 1,16 / 2,31 / 40,57 | 1,05 / 2,40 / 60,98 |
| `assess_case`, 183 rồi 213 lượt | 0,033 / 0,077 / 0,150 | 0,027 / 0,080 / 0,235 |
| `save_session`, 273 lượt | 5,87 / 9,41 / 58,66 | 4,93 / 9,09 / 102,76 |
| Chrome, 71 lượt TC, chạy cặp | 115,90 / 216,60 / 1.657,44 | 134,37 / 280,71 / 1.706,08 |
| Sau khi nhận xong tới lúc runner xác nhận DOM | 29,23 / 79,62 / 153,48 | 36,15 / 106,61 / 1.282,59 |

Chrome chậm hơn trong lần đo cặp. p95 tăng 64,11 ms. Số lượt SSE tăng từ 50 lên 64 do nhiều câu trước đây chỉ trả lời ngắn. Ngay trong SSE, p95 tăng từ 240,18 lên 285,91 ms. Chưa xác định được toàn bộ nguyên nhân. Lượt lâu nhất ở cả hai lần là TC01.1. `displayMs` gồm độ trễ lập lịch và tự động hóa, không đo trực tiếp khung hình. Lần đầu `chrome-baseline/` p95 89,60 ms, `serial-tc/` 361,73 ms. Biến thiên lớn nên không tuyên bố cải thiện tốc độ UI. Thời gian chờ giữa các lượt để giữ giới hạn tần suất nằm ngoài phép đo.

Groq trong ứng dụng, 8 lần gọi, 831,97 / 1.201,61 / 1.292,31. Toàn lượt giao diện 10 lượt có cả hai lượt không gọi, 966,95 / 1.380,42 / 1.435,54. Ma trận 21 yêu cầu riêng 822,24 / 1.043,18 / 1.173,23. Fallback provider ở ma trận 1/21, trong app live 0/8. Câu chung chứa “chưa hiểu rõ ý bạn” giảm từ 30/273 xuống 1/273 (D21.3), trong TC từ 15/71 xuống 0/71. Chỉ báo này không bao phủ mọi cách diễn đạt dự phòng.

## Chạy lại

PowerShell tại gốc. Dùng thư mục mới để giữ kết quả cũ. Hai lệnh cloud ở cuối cần cấu hình riêng, gửi câu kiểm thử ra ngoài và có thể tiêu quota. Các lệnh khác chạy cục bộ.

~~~powershell
$p = '.\.venv\Scripts\python.exe'
$out = 'artifacts/phase5_3_5/replay-' + (Get-Date -Format yyyyMMdd-HHmmss)
New-Item -ItemType Directory -Path $out
$env:PYTHONUTF8='1'
$env:YAI_BROWSER_HEADLESS='1'
$env:YAI_PLAYWRIGHT_PATH=(Resolve-Path 'artifacts/phase5_2/browser-driver/node_modules/playwright').Path
& $p -B -m unittest discover -v
& $p -B -m tests.evaluate_continuity "$out/dev.json"
& $p -B -m tests.evaluate_continuity "$out/replay-h.json" --split holdout
& $p -B -m tests.evaluate_continuity "$out/timeout.json" --timeout
& $p -B -m tests.evaluate_continuity "$out/tc" --chrome tc
& $p -B -m tests.evaluate_continuity "$out/extra" --chrome extra
& $p -B -m tests.test_orchestration --output "$out/534.json"
& $p -B -m tests.check_orchestration --output "$out/chrome534"
& $p -B -m scripts.evaluate_phase5_3_3 --mode offline --output "$out/533-off"
& $p -B -m scripts.evaluate_phase5_3_3 --mode mock --output "$out/533-mock"
# Tùy chọn kiểm thử dịch vụ bằng dữ liệu giả lập
& $p -B -m tests.evaluate_continuity "$out/live" --chrome groq
& $p -B -m scripts.benchmark_phase5_3 --providers groq --output "$out/matrix"
~~~

Các runner trình duyệt tự mở Flask ở cổng riêng. `paired-current/` và `chrome-after/` chạy đúng `python app.py`. Runner lâu dài dùng thêm `-B`. Lệnh cho 29 bộ cũ và 8 lượt chạy Chrome ở `release-suites/runs.json` và `chrome-release/runs.json`. Đổi đích xuất trước khi chạy lại. `lock.json` của mỗi đợt ghi dấu mã được đo, không thay thế các khóa dữ liệu lịch sử. Các trợ cụ so sánh bản cũ và tổng hợp nằm trong `.codex/work/phase_5_3_5/`. Chưa chạy CI từ xa.
