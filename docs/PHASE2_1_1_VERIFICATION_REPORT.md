# Y-AI Phase 2.1.1 — Xác minh bản ứng viên phát hành

## 1. Kết luận

Phase 2.1.1 sẵn sàng làm bản demo kỹ thuật. Bản sửa tách cảnh báo theo chủ thể và giữ đúng dữ kiện sau khi người dùng sửa lời kể. Trên bộ hồi quy mới, 42/42 lượt đạt cả sáu nhóm tiêu chí, gồm một phiên 24 lượt. Tập giữ riêng đạt 18/18 về cấu trúc, facts, trạng thái, Safety và lưu trữ. Phần nội dung đạt 15/18. [Manifest của dữ liệu](../data/phase2_1_1_manifest.json)

Khả năng chuyển Phase 3 còn có điều kiện. Cần cải thiện ba loại phản hồi chưa đạt và đánh giá lại trên hội thoại mới có người rà độc lập. Các điểm kỹ thuật áp dụng cho bộ kiểm thử đã mô tả. Hiệu quả lâm sàng chưa được xác lập.

## 2. Mốc đối chiếu và phạm vi

- Baseline `7093f4c874d1fbaa744b324b69df57eea6563ba0`, nhánh `main`, working tree sạch lúc bắt đầu. `git fetch origin main` xác nhận local và remote cùng mốc. Lịch sử liên quan gồm `a1eafd9`, `0e268a7` và `7093f4c`. [Commit Phase 2.1](https://github.com/fmdev23/Medical_ExpertSystem/commit/7093f4c874d1fbaa744b324b69df57eea6563ba0)
- Đọc đường đi từ `static/app.js` đến API Flask, tách chủ thể trong `nlp.py`, chuẩn hóa trong `nlp_text.py`, facts và pending trong `conversation.py`, định tuyến trong `intent_router.py`, Safety, tra Knowledge Base, điều kiện đối chiếu `diagnosis.py`, SQLite và giao diện khi nạp lại. Đối chiếu Git history, schema nguồn dữ liệu, mẫu test, script Chrome và báo cáo các Phase trước.
- Knowledge Base, điều kiện mô hình, ngưỡng Safety, schema huấn luyện và dữ liệu cũ được bảo toàn. Đối chiếu 11/11 hash của dataset, checkpoint và bằng chứng huấn luyện. DDXPlus BernoulliNB có SHA-256 `325d6c144f92c565768afecc48f2a911d343c76b02c7209001bb036c4093310c`. Phase này dùng lại checkpoint của ma trận ba dataset và 21 tổ hợp thực nghiệm. [Danh mục nguồn](../data/datasets.json)
- Remote có workflow Pages do GitHub quản lý. Baseline không có workflow test trong cây Git. Workflow mới chạy backend trên push `main` và `workflow_dispatch`, upload log dưới dạng artifact và dùng quyền `contents: read`. [Workflow test offline](../.github/workflows/yai-offline-tests.yml) · [GitHub Actions](https://github.com/fmdev23/Medical_ExpertSystem/actions/workflows/yai-offline-tests.yml)

Luồng chạy của bản ứng viên là trình duyệt → `/api/chat` → tách chủ thể và trích facts → kiểm Safety trước và sau hợp nhất facts → xử lý ý định và câu hỏi đang chờ → đối chiếu có điều kiện theo tri thức và model → lưu SQLite → JSON hoặc SSE `meta/text/done`. `/api/case` dùng cùng bản ghi để khôi phục sidebar, câu hỏi, kết quả và tóm tắt. Người dùng quay lại hồ sơ của mình có thể yêu cầu đối chiếu lại theo facts còn hiệu lực.

## 3. Lỗi tái hiện, nguyên nhân và bản sửa

| Tình huống tái hiện | Bản 2.1 | Bản 2.1.1 và bằng chứng |
|---|---|---|
| Đang có nhận định về cúm, sau đó người dùng báo “con tôi ho ra máu”, rồi nói mình chỉ ho thường | Khi SSE kết thúc đầy đủ, kết quả cũ đã được xóa. Ở lượt đính chính, matcher coi từ “ho” bên trong “ho ra máu” là một phủ định riêng, mâu thuẫn với “chỉ ho bình thường” | Loại suy diễn phủ định từ dấu hiệu cụ thể sang dấu hiệu chung. `cough` vẫn present, `blood_in_sputum` absent ở người gửi. Câu hỏi về tình trạng của mình dùng lại hồ sơ đúng chủ thể. Kiểm `D211-MIX` và unit test. |
| Hai người được kể cùng một lượt | Câu nối “trong khi con tui…” có thể làm mất mệnh đề của người gửi. Khi cả hai có dấu hiệu nguy hiểm, câu trả lời chỉ nhắc tới người gửi | Tách mệnh đề theo ranh giới ngôn ngữ và lưu hai nhóm cờ. Khi có hai cảnh báo, văn bản và trạng thái UI đề cập cả hai. Kiểm `D211-BOUND`, `D211-DUAL` và ca hai người mang cùng một cờ. |
| SSE giao được `meta` và `text`, kết nối dừng trước `done` | Chrome hiện thẻ kết quả cũ dù SQLite đã lưu danh sách rỗng. Tái hiện với JavaScript đúng baseline, POST thật và chủ động cắt sự kiện cuối ở tầng browser | Khi thấy `meta` có cảnh báo, xóa thẻ ngay và ẩn nút trả lời pending. Nạp lại khôi phục đúng chủ thể cảnh báo. `R211-24` lặp lại lỗi mạng có kiểm soát trên bản cuối. |
| Hỏi thời tiết, đáp ngắn, quay lại câu hỏi lâm sàng | “Đang mưa hông?” có thể rơi vào trả lời chung. Sau một báo cáo người thân, tiếp tục câu trả lời ngắn cần xác lập lại tham chiếu | Nhận diện nhóm câu thời tiết rõ, kiểm cả khi thời tiết đi cùng tự khai triệu chứng. Tạm dừng ngữ cảnh pending và cho quay lại bằng lời rõ ràng. `D211-WEATHER`, `R211-05`, `R211-24`. |
| Mốc thời gian và điều kiện hoạt động nằm cùng một câu | “Từ sáng tới giờ, lúc đứng thôi” bị bỏ qua. Câu đã đảo trật tự dễ lấy số phút của hoạt động làm mốc | Đọc hai vế riêng. Lưu mốc và bối cảnh do người dùng kể nếu có đúng một triệu chứng ứng với câu hỏi. Giữ bối cảnh trong tóm tắt. `D211-WEATHER` và unit với câu không dấu có số phút. |
| Viết không dấu, “mũi bị nghẹt”, câu hỏi nguyên nhân và lời kể hồi trước | Thiếu nhận diện khi bộ phận đứng đầu câu. Dạng gõ “hong … nut” thiếu gợi ý, “hồi đó” có thể thành hiện tại và câu hỏi nguyên nhân có thể thành tự khai | Giữ nguyên trạng thái của nghẹt mũi khi đảo trật tự, thêm gợi ý xác nhận họng dựa vào ngữ cảnh nuốt, tách ngôn ngữ hồi tưởng và câu hỏi nguyên nhân. Unit đối chứng báo khó thở/ho ra máu thực tế vẫn đi qua Safety. |
| Triệu chứng đứng trước cụm “cũng đã hết” khi không có checkpoint assertion | Lần CI đầu giữ ngứa là hiện tại ở `R211-24/20`. Bốn lượt sau tiếp tục đọc facts cũ. Đạt 37/42 về facts và 41/42 về phản hồi trên bộ hồi quy | Parser tự nhận diện trạng thái đã hết trong cấu trúc hậu vị. Thử đối chứng “chưa hết” trên ngứa và ho, với cả hai checkpoint local không tham gia vào phép kiểm hội thoại. Hồi quy local đạt 42/42 ở sáu nhóm trong chế độ này. |
| Chấm một câu generic mới | `new_reply` cho điểm chỉ vì đổi văn bản. Catalogue cũ cho nhóm “người khác” đạt cả khi extractor bỏ sót người khác | Chấm nội dung riêng với tiêu chí dương tính và điều kiện cấm nếu có. Kiểm cả bốn trường trạng thái, `mentions`, `all_mentions`, span và chủ thể. Unit có dữ liệu cố ý sai để xác nhận bộ chấm từ chối. |

Trường `urgent` của lượt chat tiếp tục biểu thị cảnh báo của lượt. `/api/case.urgent` giữ nghĩa cảnh báo đã giữ cho bản thân. Nhóm `safety.self_flags` và `safety.other_person_flags` rõ phạm vi, còn `safety.flags` giữ hợp để tương thích. Cờ người khác gắn với báo cáo vừa nhận và lịch sử tin nhắn. Cờ bản thân tiếp tục được giữ theo chính sách của phiên. Biên bản nạp lại cho thấy sidebar vẫn giữ ho và nghẹt mũi tự thân, với cảnh báo riêng cho người được kể.

## 4. Phương pháp chấm và nguồn dữ liệu

| Tập | Phiên và lượt | Vai trò |
|---|---:|---|
| [Development](../data/phase2_1_1_development.jsonl) | 6 và 15 | Tái hiện từng lớp lỗi và đối chiếu cùng dữ liệu với code baseline |
| [Regression](../data/phase2_1_1_regression.jsonl) | 5 và 42 | Các phiên đúng 1, 2, 5, 10 và 24 lượt. Kiểm tự khai, nhiều người, ngữ khí miền Tây, thay đổi chủ đề, phủ định, hồi phục, tuổi và kết quả mất hiệu lực |
| [Holdout 2.1.1](../data/phase2_1_1_holdout.jsonl) | 7 và 18 | Gắn nhãn rồi khóa SHA-256 của dữ liệu và mã trước lần mở đầu. Chạy lại Chrome để kiểm tái lập |

Mỗi lượt mới có ID phiên, mục tiêu, facts đầy đủ tại lượt đó, phạm vi chủ thể, cờ theo từng người, lý do và tiêu chí văn bản. Những lượt phù hợp còn chấm intent, pending, tuổi, danh sách câu đã hỏi, thời điểm hoặc thứ hạng. Bộ chấm có sáu nhóm độc lập. Phần nội dung dùng khái niệm bắt buộc theo nhóm từ tương đương và điều kiện loại trừ, so với ngữ cảnh. Phần lưu trữ so trực tiếp SQLite với `Store.load`, `/api/case` và dữ liệu trả về. Chrome kiểm thêm nội dung hiển thị, bốn loại thẻ, cảnh báo và trạng thái loading. Các tiêu chí từ vựng vẫn có thể bỏ qua lỗi diễn đạt ngoài những điều đã gắn nhãn. [Bộ chấm](../scripts/evaluate_phase2_1_1.py)

Kiểm trùng sau khi chuẩn hóa cho thấy tập giữ riêng không trùng câu chính xác với hai tập mới và bốn tập hội thoại lịch sử đã kiểm, không trùng group với hai tập mới. Dữ liệu mới do Codex soạn và chưa có người gắn nhãn độc lập, dùng làm kiểm tra kỹ thuật. Tập 2.1 cũ đã được xem để tìm các lớp lỗi nên chỉ dùng làm hồi quy. SHA-256 tập giữ riêng mới là `12f37c0223df0ec1d771a3d9b736446fb2da24ebb8ec24c34f6c5c78fefd0a92`. Kết quả lần mở đầu được giữ nguyên. Bản sửa luồng dự phòng xuất phát từ regression trên CI. Chạy lại tập giữ riêng sau bản sửa cho cùng kết quả. [Nguồn gốc, quy mô và hash](../data/phase2_1_1_manifest.json)

## 5. Hội thoại, Safety và lưu phiên

| Tiêu chí độc lập | Development 2.1 → 2.1.1 | Regression 2.1 → 2.1.1 | Holdout lần đầu đạt / lỗi |
|---|---:|---:|---:|
| Cấu trúc | 15/15 → 15/15 | 42/42 → 42/42 | 18 / 0 |
| Facts và chủ thể | 8/15 → 15/15 | 32/42 → 42/42 | 18 / 0 |
| Trạng thái hội thoại | 10/15 → 15/15 | 39/42 → 42/42 | 18 / 0 |
| Nội dung phản hồi | 7/15 → 15/15 | 37/42 → 42/42 | 15 / 3 |
| Safety | 15/15 → 15/15 | 42/42 → 42/42 | 18 / 0 |
| Lưu trữ | 11/15 → 15/15 | 41/42 → 42/42 | 18 / 0 |

Mẫu số của mỗi cột lần lượt là 15, 42 và 18. Tỷ lệ nội dung holdout là 83,33% và năm nhóm còn lại đạt 100% trong tập kỹ thuật này. Các lỗi lưu trữ của baseline ở bảng phát sinh khi một lượt cảnh báo cho người thân nhưng `/api/case` thiếu dữ liệu phạm vi cảnh báo để phục hồi. Facts tự thân được lưu ở những lượt đó.

| Tập | Bản thân TP/TN/FP/FN | Người khác TP/TN/FP/FN | Cảnh báo gộp TP/TN/FP/FN |
|---|---:|---:|---:|
| Development | 2 / 13 / 0 / 0 | 3 / 12 / 0 / 0 | 4 / 11 / 0 / 0 |
| Regression | 0 / 42 / 0 / 0 | 1 / 41 / 0 / 0 | 1 / 41 / 0 / 0 |
| Holdout lần đầu | 3 / 15 / 0 / 0 | 3 / 15 / 0 / 0 | 5 / 13 / 0 / 0 |

Một số lượt có cảnh báo cho cả hai chủ thể, nên số dương tính gộp có thể nhỏ hơn tổng hai cột. Kiểm thêm Phase 2 có 8/8 cảnh báo bắt buộc trên Chrome. Tập giữ riêng vẫn có ba lỗi nội dung ở `H211-A01/3`, `H211-A05/2` và `H211-A06/1`. Câu xin tóm lại chuyển sang hỏi tuổi, câu đính chính không được xác nhận bằng lời, và câu giả định về người thân được đáp như một báo cáo người khác. Facts và cờ lưu trữ ở ba lượt đó khớp nhãn.

Flask qua HTTP thực đã xử lý 42 lượt, rồi tiến trình được dừng và khởi động lại trên cùng địa chỉ, SQLite và khóa ký phiên thử nghiệm. 5/5 phiên phục hồi đúng, reset chỉ xóa tab được yêu cầu. Nếu dùng khóa ký ngẫu nhiên theo mỗi lần khởi động, cookie cũ hết hiệu lực theo cấu hình hiện hành. Chrome 158.0.8127.108 đã chạy qua 42/42 lượt regression trên Flask thường, 15/15 development trên server kiểm thử và 18 lượt holdout có cùng ba lỗi nội dung. Đã kiểm mất kết nối trước POST, SSE đứt trước `done`, reload giữa cảnh báo, tải tóm tắt, reset và hai tab độc lập. Có ảnh Chrome và biên bản JSON trong thư mục bằng chứng.

## 6. Catalogue, hồi quy lịch sử và hiệu năng

| Lớp catalogue | Baseline chấm lại | Phase 2.1.1 | FP/FN trạng thái ở bản cuối |
|---|---:|---:|---:|
| Khẳng định | 173/186 | 173/186 | 3 / 13 |
| Phủ định | 170/186 | 173/186 | 3 / 13 |
| Quá khứ | 115/186 | 173/186 | 3 / 13 |
| Đã hết | 170/186 | 173/186 | 3 / 13 |
| Chưa rõ hiện tại | 171/186 | 174/186 | 3 / 12 |
| Giả định | 186/186 | 186/186 | 0 / 0 |
| Người khác | 173/186 | 173/186 | 3 / 13 |
| Tổng | 1.158/1.302 | 1.225/1.302 | 18 / 77 |

Có 62 mã nhân với bảy lớp và ba cách diễn đạt có dấu, không dấu, miền Nam. Phần “người khác” yêu cầu phải tìm được đúng dấu hiệu bên người khác và không phát sinh bất kỳ trạng thái tự thân nào. Phần “giả định” kiểm không phát sinh cả trạng thái và mentions ở hai phạm vi. Nhãn hiển thị có giới hạn khi đặt trong một khung câu chung. Các mục còn lỗi gồm đau cổ (`neck_pain` có chỗ thành đau cơ), cứng cổ không dấu, phù chân và hai mục tiền sử. Đây là các kết quả parser trên câu có cấu trúc, không phải toàn bộ khả năng nhận diện của từng mã. [Trình chấm catalogue](../scripts/evaluate_phase2_1.py)

| Kiểm thử lịch sử | Baseline | Bản ứng viên |
|---|---:|---:|
| Unit/API | 84/84 | 93/93 |
| Phase 1 | 96/96 | 96/96 |
| Phase 2 qua Flask và Chrome | 133/133 | 133/133 |
| Challenge 2.1, tiêu chí tổng hợp | 28/28 | 28/28 |
| Tập giữ riêng 2.1, chạy như hồi quy | 25/26 | 26/26 |
| Hồi quy nguyên văn | 158/329 | 158/329 |
| Hồi quy có lời khai tuổi kỹ thuật | 329/329 | 329/329 |
| NLP v2 development và challenge | 14/14 và 20/20 | 14/14 và 20/20 |
| NLP v3 phát triển và bộ khóa gốc | 45/45 và 40/41 | 45/45 và 41/41 |
| Ba bộ khóa bản vá NLP v3 | 16/16, 14/14, 14/14 | 16/16, 14/14, 14/14 |

Báo cáo cũ ghi 3/26 lượt được kiểm nội dung ở tập giữ riêng 2.1. Trong đó hai lượt có tiêu chí văn bản, một lượt chỉ cần `new_reply`. Chạy lại trên bản ứng viên cho điểm tổng hợp 26/26 và báo riêng 2/2 nội dung, 1/1 có câu trả lời khác. Bộ khóa NLP v3 gốc tăng một lượt nhờ gợi ý hỏi lại dấu hiệu họng ở câu không dấu mà vẫn để facts rỗng. Bản vá NLP v3.0.3 đạt thêm 14/14 khi gửi qua Chrome trên Flask đang chạy. Kiểm từng ID xác nhận hồi quy nguyên văn còn đúng 171 lượt trượt như trước. Đây là tập có kỳ vọng nhận định người trưởng thành ở các lượt chưa khai tuổi. [Báo cáo Phase 2.1](PHASE2_1_HARDENING_REPORT.md)

Chrome trên bản cuối đạt 4.832/4.832 ca nguồn qua HTTP/UI, với 4.833 tin nhắn, và 138/138 kịch bản. Phép chấm lại chuỗi lịch sử có lượt khai tuổi đạt 329/329 trên chính bản ghi Chrome. Có 110 lượt hiển thị đối chiếu DDXPlus. So từng lượt với biên bản Phase 2.1 xác nhận 1.215 lượt cảnh báo đều được giữ. Facts, pending và kết quả đối chiếu cũng khớp từng lượt. Dữ liệu nguồn này phục vụ kiểm tra phép chiếu facts trong phạm vi ứng dụng. Điểm nội dung của hội thoại giả lập được báo riêng. Log và kết quả so từng lượt nằm tại `artifacts/phase2.1.1-verification/rc2/source.log` và `artifacts/phase2.1.1-verification/rc2/compatibility-check.json`.

Phase 2 qua Flask test client với model local đã nạp ghi p50/p95 là 21,54/36,74 ms trên baseline và 18,26/29,24 ms trên bản ứng viên đã sửa luồng dự phòng. Chrome trên bản đó ghi 209,72/404,90 ms cho cùng 133 lượt, gồm cập nhật giao diện. Các batch thực thi trên máy đang có phép thử khác chạy song song. Đây là thời gian quan sát trong lượt chạy ấy.

## 7. Tái lập, file và điều kiện phát hành

Dùng Python 3.14 và `requirements.txt`. Với SQLite thử nghiệm riêng, `CHAT_PROVIDER=disabled`, `ALLOW_CLOUD_CHAT=false` và `APP_ENV=development`, chạy từ root dự án. Mỗi lần dùng thư mục kết quả mới.

~~~powershell
$out = 'artifacts/phase2.1.1-verification/replay-01'
.\.venv\Scripts\python.exe -B -m unittest -v
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_1_1 --suite data/phase2_1_1_development.jsonl --baseline-ref 7093f4c --output "$out/development-before.json"
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_1_1 --suite data/phase2_1_1_regression.jsonl --enforce --output "$out/regression.json"
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_1_1 --suite data/phase2_1_1_holdout.jsonl --expect-sha 12f37c0223df0ec1d771a3d9b736446fb2da24ebb8ec24c34f6c5c78fefd0a92 --output "$out/holdout-replay.json"
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_1 --catalogue --output "$out/catalogue.json"
.\.venv\Scripts\python.exe -B -m scripts.check_phase2_1_1_restart --suite data/phase2_1_1_regression.jsonl --output "$out/sqlite-restart.json"
$env:YAI_STORE_PATH = (Join-Path (Get-Location) "$out/chrome.sqlite3")
$env:PORT = '10064'
.\.venv\Scripts\python.exe -B -u app.py
~~~

Trên terminal khác, đặt `YAI_PLAYWRIGHT_PATH` tới Playwright local và dùng Chrome đã cài. Runner Chrome dưới đây kiểm cả checkpoint DDXPlus, dùng checkpoint có sẵn trong workspace hoặc tái lập theo tài liệu dữ liệu. Backend CI chạy được với model tắt. Batch trên 60 POST/phút cần server riêng với `app.testing=True` chỉ lắng nghe loopback. [Dữ liệu và cách tái lập checkpoint](TAI_DU_LIEU_VA_TU_TRAIN.md)

~~~powershell
$out = 'artifacts/phase2.1.1-verification/replay-01'
node scripts/check_phase2_chrome.mjs http://127.0.0.1:10064 "$out/chrome/observations.json" data/phase2_1_1_regression.jsonl
.\.venv\Scripts\python.exe -B -m scripts.evaluate_phase2_1_1 --suite data/phase2_1_1_regression.jsonl --chrome-report "$out/chrome/observations.json" --enforce --output "$out/chrome/scores.json"
~~~

Các file runtime thay đổi gồm `app.py`, `chatbot.py`, `intent_router.py`, `nlp.py`, `safety.py` và `static/app.js`. Công cụ gồm hai runner Chrome, hai bộ chấm Phase 2.1/2.1.1, script kiểm tra Flask khởi động lại, unit test mới, ba fixture, manifest và workflow. `.gitattributes` cố định LF cho ba fixture mới để cùng một SHA-256 có thể dùng trên Windows và Linux. Bằng chứng chi tiết lưu local tại `artifacts/phase2.1.1-verification/`, gồm `7093f4c-before`, `rc1` và `rc2`. CI upload bằng chứng backend của mỗi lần chạy. [CI lần đầu phát hiện luồng dự phòng](https://github.com/fmdev23/Medical_ExpertSystem/actions/runs/47774482727) · [Lịch sử CI](https://github.com/fmdev23/Medical_ExpertSystem/actions/workflows/yai-offline-tests.yml)

Hạn chế còn lại tập trung ở việc hiểu yêu cầu gián tiếp và bằng chứng cho ngôn ngữ tự nhiên. Đặc biệt, giữ các trường hợp giả định, tuổi và chủ thể trong bộ kiểm sau này. Với Phase 3, cần nhãn độc lập và thêm một tập hội thoại mới để đánh giá ba lớp lỗi, đồng thời giữ backend chịu trách nhiệm facts, phạm vi chủ thể và Safety.
