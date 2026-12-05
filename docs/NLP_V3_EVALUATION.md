# Kết quả thực nghiệm Y-AI Giai đoạn 2

## Cách đọc phép đo

Precision là tỷ lệ dự đoán đúng trong số dự đoán đã đưa ra. Recall là tỷ lệ nhãn đúng tìm được trong số nhãn cần tìm. F1 là trung bình điều hòa của hai tỷ lệ này. Macro-F1 tính F1 riêng mỗi lớp rồi lấy trung bình đều. Micro-F1 tính từ tổng TP, FP và FN của các lớp. Strict Span F1 chỉ công nhận span có cả hai offset và loại trùng. Với nhãn kỹ thuật nội bộ, mã canonical cũng phải trùng. Phần assertion, chủ thể, thời gian và mức độ chấm theo span đã gán. JSON ghi thêm F1 từng lớp và ma trận đối chiếu nhãn.

P@1 là tỷ lệ đề xuất đầu đúng. Recall@3 là tỷ lệ mục đúng tìm được trong tối đa ba mục đầu. MRR là trung bình nghịch đảo vị trí của mục đúng đầu tiên. Sensitivity là tỷ lệ ca kỹ thuật cần cảnh báo thực sự được báo. FP là báo thêm và FN là báo thiếu theo nhãn kỹ thuật. p50 là trung vị và p95 là ngưỡng mà 95% số mẫu có độ trễ bằng hoặc thấp hơn. RAM là đỉnh working set của tiến trình. 

## Tập khóa đầu tiên, NLP v2 và NLP 3.0.0

Tập gồm 24 câu và 17 lượt hội thoại. Khóa tập trước khi chỉnh runtime, chấm sau khi khóa 44 hash mã, cấu hình, dữ liệu và artifact. So sánh cùng máy Windows 11, Ryzen 7 5825U, Python 3.14.3 và cùng checkpoint. Độ trễ đo `POST /api/chat` trong Flask test client, bỏ lượt đầu khỏi p50/p95. Khởi động gồm import và nạp checkpoint. [Biên bản khóa](../artifacts/nlp_v3/phase2-20261205-v1/freeze.json) · [Kết quả v2](../artifacts/nlp_v3/phase2-20261205-v1/release/locked-v2.json) · [Kết quả 3.0.0](../artifacts/nlp_v3/phase2-20261205-v1/release/locked-v3.json)

| Chỉ số | NLP v2 | NLP 3.0.0 | Thay đổi |
|---|---:|---:|---:|
| Khớp toàn bộ facts một câu | 12/24 | 22/24 | +10 câu |
| Symptom Macro-F1 theo mã | 0,7565 | 0,9184 | +0,1619 |
| Symptom Micro-F1 | 0,8364 | 0,9630 | +0,1266 |
| Entity strict span Micro-F1, 36 span đích | 0,8571 | 0,9859 | +0,1288 |
| Assertion Macro-F1 | 0,6241 | 0,9942 | +0,3701 |
| Experiencer Macro-F1 | 0,4200 | 0,9902 | +0,5702 |
| Temporality Macro-F1 | 0,4259 | 0,9915 | +0,5656 |
| Severity Macro-F1 | 0,9444 | 0,9939 | +0,0495 |
| Hội thoại qua mọi điều kiện | 11/17 | 17/17 | +6 lượt |
| Facts khớp SQLite sau lượt | 17/17 | 17/17 | 0 |
| Safety, đúng / báo thêm / báo thiếu | 1 / 4 / 1 | 1 / 0 / 1 | Giảm 4 báo thêm |
| Độ trễ p50 / p95 | 6,93 / 10,73 ms | 6,78 / 9,04 ms | Giảm 0,14 / 1,68 ms |
| Working set đỉnh | 161,21 MiB | 160,89 MiB | Giảm 0,32 MiB |

JSON có nhóm chuẩn, miền Tây, lỗi gõ, thiếu dấu, phủ định, giả định, chủ thể, nhiều dấu hiệu, đính chính và hội thoại theo lượt. NLP 3.0.0 còn sót “vã mồ hôi” và còn cập nhật chắc chắn ở một câu “hong” mơ hồ. Những kết quả đã đo giữ nguyên. Hai trường hợp này được chuyển vào công việc cải tiến sau khi báo cáo ban đầu đóng.

JSON bộ chấm ban đầu gộp nhãn phát hiện triệu chứng thành một lớp, nên giá trị Macro-F1 của trường `metrics.symptom` bằng Micro-F1. Bảng dùng phép tổng hợp riêng theo từng mã từ quan sát đã khóa. Cả hai bản dùng cùng hợp mã chuẩn và mã đã được dự đoán. Phép tổng hợp giữ nguyên đầu vào và đầu ra của ứng dụng. [Macro và Micro theo mã](../artifacts/nlp_v3/phase2-20261205-v1/release/locked-symptoms-by-code.json)

## Các bản sửa an toàn và bản đang chạy

| Bản được khóa và tập mới | Facts câu đơn | Lượt hội thoại đạt | Safety đúng / báo thêm / báo thiếu |
|---|---:|---:|---:|
| 3.0.1 | 9/10 | 5/6 | 3 / 0 / 2 |
| 3.0.2 | 7/8 | 6/6 | 6 / 1 / 0 |
| 3.0.3 | 8/8 | 6/6 | 4 / 0 / 0 |

Mẫu số khác nhau giữa các lần. Mỗi lần dùng tập kỹ thuật mới và khóa mã trước khi đo. 3.0.1 xử lý “vã” và “và”, đồng thời giảm khẳng định nhầm “hong”. 3.0.2 xử lý cách nói sở hữu bộ phận trong lời báo triệu chứng. 3.0.3 nhận biết chủ thể ở “ngực tôi”, “cổ tui” sau khi đổi vế. [Biên bản 3.0.1](../artifacts/nlp_v3/phase2-patch-20261205-v1/locked-v3_0_1.json) · [Biên bản 3.0.2](../artifacts/nlp_v3/phase2-release-20261205-v302/locked-v3_0_2.json) · [Biên bản 3.0.3](../artifacts/nlp_v3/phase2-release-20261205-v303/locked-v3_0_3.json)

Trên cùng tập 3.0.3, NLP v2 đạt 2/8 câu đơn và 1/6 lượt hội thoại. Bản 3.0.3 đạt 8/8 và 6/6. Safety của v2 là 0 đúng, 1 báo thêm, 4 báo thiếu, còn 3.0.3 là 4 đúng và 10 âm tính đúng. Đây là tập tập trung vào lỗi đã nêu. State consistency 6/6 ở cả hai phiên bản. Bản phát hành có 42 file khóa hash. [NLP v2 chạy trên tập mới](../artifacts/nlp_v3/phase2-release-20261205-v303/locked-v2.json) · [Khóa mã 3.0.3](../artifacts/nlp_v3/phase2-release-20261205-v303/freeze.json)

Micro-F1 theo mã trên tập 3.0.3 tăng từ 0,5714 lên 1,0000. Bản 3.0.3 đúng mọi mã của tập. Một mã xuất hiện do dự đoán sai của baseline vẫn nằm trong mẫu số Macro-F1 chung, nên Macro-F1 tăng từ 0,5111 lên 0,8333. [Bảng theo mã](../artifacts/nlp_v3/phase2-release-20261205-v303/locked-symptoms-by-code.json)

Flask 3.0.3 trong phép đo tập mới khởi tạo 2,577 s, lượt đầu 171,09 ms, warm p50/p95 8,47/10,72 ms, CPU tiến trình 265,63 ms cho toàn lượt đo, RAM đỉnh 159,23 MiB. Số tương ứng của baseline trên tập đó là 2,592 s, 53,93 ms, 8,58/66,23 ms, 234,38 ms CPU và 161,44 MiB. Tập chỉ có 14 lượt, nên các đuôi độ trễ và lần đầu nhạy với tải máy. [Số liệu Flask 3.0.3](../artifacts/nlp_v3/phase2-release-20261205-v303/locked-v3_0_3.json)

## Huấn luyện và đối chứng

| Tác vụ | Điều đã chạy | Kết quả chọn |
|---|---|---|
| Assertion | Bốn fit gồm word và char TF-IDF, Logistic Regression, LinearSVC và MLP. So với luật trên split kỹ thuật 80/20/20 | Luật Macro-F1 validation/test 0,7188/0,6095. Ba mô hình tuyến tính đạt 0,9495/1,0000, MLP đạt 0,9495/0,9495. Tiếp tục dùng LR cũ có kiểm cue vì dữ liệu nhỏ và chưa có lợi ích rõ khi thay runtime |
| Tên triệu chứng | Ba fit trên alias nhóm độc lập | Char LR có Macro-F1 validation 0,3525, test 0,3546. Word LR và LinearSVC là đối chứng. Các checkpoint thử nghiệm giữ riêng |
| Truy xuất ứng viên | So TF-IDF ký tự, từ vựng baseline, Logistic Regression, LSA và E5 | Trên 4 truy vấn development NLP v3, TF-IDF có P@1 / Recall@3 / MRR 1,00/1,00/1,00, E5 có 0,50/0,75/0,632. Trên 2 truy vấn locked 3.0.0, TF-IDF xếp hạng 1,00/1,00/1,00, E5 0,00/0,50/0,261. Qua ngưỡng và logic hội thoại 3.0.0, 1/2 đề xuất khớp câu hỏi. |

Độ lớn tập truy xuất nhỏ. Hai chỉ mục dùng văn bản đại diện khác nhau. Lưu các checkpoint thử nghiệm, seed 42, tham số, hash và metric từng split. [Huấn luyện classical](../artifacts/nlp_v3/phase2-20261205-v1/classical/results.json) · [Truy xuất development](../artifacts/nlp_v3/phase2-20261205-v1/development/retrieval.json) · [Truy xuất locked](../artifacts/nlp_v3/phase2-20261205-v1/release/retrieval-locked.json)

### NER trên nhãn gán bởi nhóm công bố PhoNER

Test ghim cùng một bản nguồn, bỏ trùng còn 2.931 câu với 1.113 span đích. Ánh xạ runtime vào một nhãn gộp triệu chứng và bệnh của nguồn. Điều kiện so sánh này khác hội thoại. [Đối chứng v2](../artifacts/nlp_v3/phase2-20261205-v1/phoner/test-v2.json) · [Validation và SHA-256](../artifacts/nlp_v3/phase2-20261205-v1/phoner/validation.json) · [Test khóa](../artifacts/nlp_v3/phase2-20261205-v1/phoner/test-v3.json) · [Công bố PhoNER](https://aclanthology.org/2021.naacl-main.173/)

| Phương pháp | Precision | Recall | Strict Span F1 |
|---|---:|---:|---:|
| Từ điển và luật runtime NLP v2 | 0,3703 | 0,3810 | 0,3756 |
| Từ điển và luật runtime 3.0.0 | 0,3719 | 0,3899 | 0,3807 |
| Từ điển học span từ train PhoNER | 0,7012 | 0,7107 | 0,7059 |
| NER thống kê LinearSVC, C=0,25 chọn theo validation | 0,6860 | 0,6909 | 0,6885 |
| Encoder E5 đóng băng và đầu LinearSVC BIO đã fit | 0,3467 | 0,4052 | 0,3737 |

LinearSVC được thử ở hai mức C. Đầu E5 fit trên 512 câu train, nên phép so có khác cỡ train. Encoder không cập nhật trọng số. Không có phép fine-tune toàn bộ Transformer trên máy trong đợt này. Từ điển PhoNER đạt cao nhất trên cả validation và test của nguồn, nhưng nhãn gộp và văn phong tin tức chưa đủ căn cứ để đưa vào luồng hội thoại. Thí nghiệm trước với VietMed-NER đạt span F1 0,4917 theo giao thức nguồn khác. [Nguồn VietMed](https://aclanthology.org/2025.naacl-industry.59/) · [Cấu hình và kết quả VietMed trước](NLP_V2_EVALUATION.md)

### Chi phí mô hình pretrained

| Mô hình | Nguồn, phạm vi và quyết định |
|---|---|
| multilingual-e5-small | Encoder đa ngôn ngữ, vector 384 chiều, MIT. Tiền huấn luyện contrastive trên cặp văn bản đa ngôn ngữ rồi fine-tune trên dữ liệu gán nhãn theo bài kỹ thuật. Bản ONNX lượng tử hóa 118.308.185 byte. Đo development thời gian nạp 1,78 s và RAM đỉnh tiến trình khoảng 562 MiB. Giữ thực nghiệm. [Thẻ E5](https://huggingface.co/intfloat/multilingual-e5-small) · [Bài kỹ thuật](https://arxiv.org/abs/2402.05672) |
| PhoBERT-base-v2 | 135M tham số, tiếng Việt, huấn luyện nguồn Wikipedia, tin tức và OSCAR, AGPL-3.0. Cần tách từ đúng pipeline nguồn. Rà soát thẻ. Chưa đo RAM hoặc CPU local. [PhoBERT](https://huggingface.co/vinai/phobert-base-v2) |
| ViBERT và ViHealthBERT | ViBERT của FPTAI có tệp phát hành nhưng phần thẻ mô hình chưa đủ chi tiết về giấy phép và dữ liệu train trong phiên bản đã rà. ViHealthBERT có công bố bằng tiếng Việt chuyên miền sức khỏe. Rà soát tài liệu, chưa tải hoặc đo. [ViBERT](https://huggingface.co/FPTAI/vibert-base-cased) · [ViHealthBERT](https://aclanthology.org/2022.lrec-1.35/) |
| BGE-M3 | Encoder đa ngôn ngữ MIT, có dense, sparse và multi-vector, hướng tới truy xuất dài hơn. Có thể nghiên cứu retrieval sau khi dữ liệu lớn hơn. Rà thẻ model, chưa đo RAM hoặc latency local. [Thẻ BGE](https://huggingface.co/BAAI/bge-m3) |
| Qwen2.5 1.5B Instruct Q4_K_M | Mô hình ngôn ngữ đa ngôn ngữ được instruction-tune, 1,54B theo thẻ, Apache-2.0. GGUF 1.117.320.736 byte, đo CPU với context 2.048. [Thẻ model](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) · [SHA-256](../artifacts/nlp_v3/phase2-20261205-v1/lmstudio/qwen-sha256.json) |

Qwen nạp 5,89 s. Chrome gọi thật ba câu mơ hồ. Lượt đầu chạm ngân sách 3 s của ứng dụng, hai lượt sau rơi vào cooldown. Không có ba dự đoán hợp lệ để tính độ chính xác lượt này. RAM đỉnh llama-server 1.247,09 MiB, CPU process tăng khoảng 12,30 giây trong phép đo. Bản demo dùng fallback có kiểm schema. Lần thử không giao LLM nhiệm vụ viết tóm tắt hoặc quyết định chẩn đoán. Lỗi kết nối và JSON lỗi được kiểm bằng ca chủ động đưa lỗi trên loopback qua Chrome. Lượt có Safety vẫn không gọi provider. [Nạp Qwen](../artifacts/nlp_v3/phase2-20261205-v1/lmstudio/load.log) · [Chrome với LM Studio thật](../artifacts/nlp_v3/phase2-20261205-v1/lmstudio/live-chrome.json) · [Kết nối lỗi và JSON lỗi](../artifacts/nlp_v3/phase2-release-20261205-v303/chrome-provider/fallback.json)

## Hồi quy môi trường thực tế

Phiên bản 3.0.3 có 52/52 unittest, 0 lỗi, 0 bỏ qua. Chrome cài đặt phiên bản 158.0.8127.108, chạy qua HTTP loopback với khả năng kết nối bên ngoài bị chặn ở trình duyệt. Bản nguồn 56 ca chạy với `testing=False`, gồm 26 DDXPlus, 18 Early Diabetes và 12 Acute. Phiên dài dựa trên hàng thứ 4 bảng hỏi UCI Sylhet. Các kết quả DDXPlus và chiếu facts theo nguồn phục vụ hồi quy chương trình. [Unittest](../artifacts/nlp_v3/phase2-release-20261205-v303/unittest.log) · [56 hàng nguồn](../artifacts/nlp_v3/phase2-release-20261205-v303/chrome-regression/source-56/chrome-results.json) · [Hội thoại dài](../artifacts/nlp_v3/phase2-release-20261205-v303/long-chrome/sylhet-303.json)

| Chrome có cửa sổ | Kết quả trên bản 3.0.3 |
|---|---:|
| Hội thoại cũ | 329/329 lượt, 138 kịch bản |
| Hồi quy NLP v2 | 21/21 lượt |
| Development NLP v3 | 45/45 lượt, gồm 19 lượt nhiều lượt và 26 câu đơn |
| Khóa 3.0.3 | 14/14 lượt, đối chiếu được SQLite |
| Phiên dài Sylhet | 32 lượt, 170/170 kiểm tra |
| Ca theo hàng nguồn | 56/56, gồm 5 lượt có đối chiếu DDXPlus và đúng nhãn nguồn ở cả 5 |

Đã kiểm việc khôi phục, sidebar, xuất tóm tắt, reset, phiên cách ly, không có provider và provider trả dữ liệu lỗi. [Chrome 329](../artifacts/nlp_v3/phase2-release-20261205-v303/chrome-regression/all-dialogue/semantic-check.json) · [Chrome 21](../artifacts/nlp_v3/phase2-release-20261205-v303/chrome-regression/nlp_v2/semantic-check.json) · [Chrome 45](../artifacts/nlp_v3/phase2-release-20261205-v303/chrome-regression/nlp_v3/semantic-check.json) · [Chrome khóa](../artifacts/nlp_v3/phase2-release-20261205-v303/chrome-locked/locked.json)

Lượt bulk dùng cùng Chrome ở chế độ headless và server kiểm thử cô lập. Cả 4.832 hàng đủ điều kiện khớp dữ kiện nguồn và qua UI, với 110 lần kích hoạt đối chiếu DDXPlus. Bộ 329 lượt cũng qua lại trong lần bulk. Số hàng mô tả độ bao phủ kiểm thử. [Kết quả bulk](../artifacts/nlp_v3/phase2-release-20261205-v303/chrome-bulk/chrome-results.json) · [Chấm hội thoại bulk](../artifacts/nlp_v3/phase2-release-20261205-v303/chrome-bulk/semantic-check.json)

**Giới hạn.** Chưa có benchmark hội thoại y tế tiếng Việt gán nhãn độc lập đại diện người bệnh Việt Nam. Các tập khóa kỹ thuật do cùng người biên soạn, đại diện cho những hiện tượng được chấm. PhoNER có nhãn công bố độc lập ở miền tin tức. Các dẫn lời không có cue rõ, đại từ của nhiều người cùng lúc, từ mơ hồ không dấu và ngữ cảnh lâm sàng cần thêm đánh giá. Điểm DDXPlus trên đầy đủ đặc trưng mô phỏng không phản ánh năng lực chẩn đoán qua vài câu hội thoại. Ứng dụng dành cho demo nghiên cứu và tham khảo.
