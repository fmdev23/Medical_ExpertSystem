# Đánh giá NLP v2 ngày 05/12/2026

## So sánh trước và sau

Cùng SHA-256 bộ chú thích phiên bản 1.0.0. Các chỉ số đầu phân tích nhóm 20 câu challenge. Bộ này phân nhóm riêng khỏi development nhưng được xem trong quá trình sửa hồi quy. Chỉ dùng kết quả để mô tả những hiện tượng đã kiểm tra. [Baseline JSON](../artifacts/nlp_v2/baseline/components.json) · [NLP v2 JSON](../artifacts/nlp_v2/benchmarks/release-20261205/components.json)

| Chỉ số | Baseline | NLP v2 | Thay đổi |
|---|---:|---:|---:|
| Khớp toàn bộ facts mỗi câu | 15/20 | 20/20 | +5 câu |
| Symptom Macro-F1 | 0,7222 | 1,0000 | +0,2778 |
| Assertion Macro-F1 trên cặp mã và trạng thái | 0,6813 | 1,0000 | +0,3187 |
| Experiencer Macro-F1 trên cặp mã và chủ thể | 0,7475 | 1,0000 | +0,2525 |
| Entity span Micro-F1 trên 8 câu có chú thích đích | 0,0000 | 1,0000 | Baseline chưa xuất các span được chấm |
| Temporality Micro-F1 trên 2 câu có chú thích | 0,0000 | 1,0000 | Baseline chưa xuất giá trị được chấm |
| Severity Micro-F1 trên 1 câu có chú thích | 0,0000 | 1,0000 | Baseline chưa xuất giá trị được chấm |
| Kỳ vọng cảnh báo trong challenge | 2/3 | 3/3 | +1 câu |
| Bộ hồi quy hội thoại chung trong Chrome | 329/329 | 329/329 | 0 lượt |
| Thành phần NLP và safety p50 | 0,587 ms | 0,985 ms | +0,399 ms |
| Thành phần NLP và safety p95 | 1,046 ms | 2,226 ms | +1,180 ms |
| RAM đỉnh của tiến trình benchmark thành phần | 38,81 MiB | 39,41 MiB | +0,59 MiB |
| Flask warm median, 138 kịch bản | 5,9 ms | 6,4 ms | +0,5 ms |

Đo p50 và p95 thành phần gồm tách chủ thể, parser, trích xuất thực thể và gọi safety trên laptop 21EB0063VN, Windows 11, Ryzen 7 5825U với 8 nhân và 16 luồng. Hệ điều hành báo khoảng 6,83 GiB RAM khả dụng cho hệ thống. Hai lần đo phản ánh tải máy tại thời điểm chạy. RAM trong bảng là peak working set của tiến trình, gồm Python. Thời gian Flask đo xử lý phía server qua test client, còn kiểm thử Chrome dùng kết nối HTTP và DOM. Micro-F1, precision, recall, TP, FP, FN và lỗi từng câu đi kèm JSON. [Đo Flask baseline](../artifacts/nlp_v2/baseline/dialogue-flask.json) · [Đo Flask NLP v2](../artifacts/nlp_v2/benchmarks/release-20261205/dialogue-flask.json)

## Kiểm thử trên Flask và Chrome

| Phép thử | Kết quả |
|---|---|
| Unit test Python | 44/44, 0 lỗi, 0 bỏ qua |
| Biến thể lời kể trong bộ 160 câu cũ | 160/160 khớp |
| Chrome thật, bộ hội thoại chung | 138 kịch bản, 329/329 lượt, gồm 177 lượt miền Tây |
| Chrome thật, hội thoại NLP v2 | 6 kịch bản, 21/21 lượt, gồm 17 lượt miền Tây |
| Phiên Flask riêng, Chrome thật | 32 lượt nhập liên tục, 170/170 kiểm tra, đóng vai theo hàng số 4 dữ liệu bảng hỏi Sylhet |
| Chrome thật, hàng nguồn | 56/56 hàng khớp dữ kiện nguồn và qua UI. Gồm 26 DDXPlus, 18 Early Diabetes, 12 Acute Inflammations |
| Nhánh đối chiếu DDXPlus | 5/5 hợp với nhãn ở 5 lượt đã kích hoạt checkpoint trong lần chạy hàng nguồn |

Chrome 158.0.8127.108 hiển thị cửa sổ, Flask chạy HTTP với `testing=False`, backend AI bên ngoài tắt. Bài kiểm tra trình duyệt có phục hồi dữ kiện, sidebar, xuất bản tóm tắt và reset. Khi chạy 56 hàng nguồn, harness dùng cookie sạch cho từng ca để giữ rate limit thật của ứng dụng. Từng bản ghi kèm nguồn, kiểm tra, ảnh và hash của code đang chạy. Các bản ghi DDXPlus là dữ liệu mô phỏng từ bộ công bố. Acute là ca tiềm năng do chuyên gia biên soạn. Kịch bản NLP kiểm tra phần mềm và không suy ra hiệu quả chẩn đoán. [Unittest](../artifacts/nlp_v2/benchmarks/release-20261205/unittest.log) · [160 câu](../artifacts/nlp_v2/benchmarks/release-20261205/nlp-160.json) · [Chrome 329 lượt](../artifacts/nlp_v2/benchmarks/release-20261205/chrome-dialogues/semantic-check.json) · [Chrome 21 lượt](../artifacts/nlp_v2/benchmarks/release-20261205/chrome-nlp-v2/semantic-check.json) · [Hàng nguồn](../artifacts/nlp_v2/benchmarks/release-20261205/chrome-source/chrome-results.json) · [32 lượt](../artifacts/nlp_v2/benchmarks/release-20261205/sylhet-nlp-v2.json)

## Fit và lựa chọn mô hình

Đã fit 7 ứng viên NLP, lưu từng checkpoint riêng. Seed, phiên bản Python/scikit-learn, tham số, SHA-256 của input và checkpoint, split, ma trận nhầm lẫn và calibration được lưu cùng artifact. Các checkpoint bệnh giữ nguyên. [Artifact và training report](../artifacts/nlp_v2/models/final-20261205/results.json) · [Ma trận 21 lần đánh giá bệnh](../artifacts/bao-ve-20261204/experiments.csv) · [Log huấn luyện bệnh](../artifacts/bao-ve-20261204/train.log)

| Nhiệm vụ và cách thử | Macro-F1 validation | Macro-F1 test |
|---|---:|---:|
| Assertion, luật | 0,7188 | 0,6095 |
| Assertion, word TF-IDF + Logistic Regression | 0,9495 | 1,0000 |
| Assertion, char TF-IDF + Logistic Regression | 0,9495 | 1,0000 |
| Assertion, char TF-IDF + LinearSVC | 0,9495 | 1,0000 |
| Assertion, char TF-IDF + MLP | 0,9495 | 0,9495 |
| Tên triệu chứng, word TF-IDF + Logistic Regression | 0,3469 | 0,3818 |
| Tên triệu chứng, char TF-IDF + Logistic Regression | 0,3525 | 0,3546 |
| Tên triệu chứng, char TF-IDF + LinearSVC | 0,3385 | 0,3972 |

Tập assertion có 80/20/20 mẫu kỹ thuật. Char LR có ECE 0,2198 trên 20 mẫu validation, độ phủ 17/20 và đúng 17/17 trong nhóm có điểm từ 0,70. Cỡ mẫu nhỏ, điểm của mô hình chưa có hiệu chuẩn lâm sàng. Các mô hình phân loại tên triệu chứng thử với 410/88/85 alias khác nhóm. Cả ba ứng viên còn ở mức thử nghiệm. NLP v2 tiếp tục dùng checkpoint LR assertion cũ trong nhánh có bảo vệ bằng luật. [Dữ liệu](NLP_V2_DATA_CARD.md) · [Checkpoint gốc](../artifacts/nlp_v2/baseline/integrity.txt)

## Đối chiếu các cách tìm triệu chứng và NER

| Tổ hợp hoặc phép thử | Kết quả và quyết định |
|---|---|
| Luật exact · gợi ý từ vựng baseline · TF-IDF ký tự · LSA | Lần lượt đúng top-1 0/4, 3/4, 4/4 và 3/4 trên bốn truy vấn mơ hồ development. LSA có Recall@3 4/4. |
| Từ điển + luật + TF-IDF | Ngưỡng similarity 0,65 và margin 0,18 chọn theo 6 kiểm tra development gồm ca cần bỏ qua, đúng 5/6. Luồng chọn ứng viên từ vựng trước và TF-IDF hỗ trợ phần còn lại. Đúng 5/5 khi chạy các ứng viên qua Flask, trong đó có một ca lỗi gõ tách riêng. |
| E5 ONNX lượng tử hóa | 108 truy vấn rõ từ bộ cũ đạt P@1 0,5000, Recall@3 0,5941, p50/p95 6,66/12,62 ms. TF-IDF với danh mục alias rộng hơn đạt 0,8796, 0,8858 và 1,46/2,24 ms tương ứng. Hai bên dùng biểu diễn chỉ mục khác nhau. E5 dùng 62 mô tả rút gọn, đo load 2,60 s, lập chỉ mục 1,13 s, RAM tiến trình đỉnh 541 MiB. Giữ thực nghiệm. |
| VietMed-NER | Fit lại trên dữ liệu công bố. Span F1 test 0,4917 so với lookup 0,2351, validation 0,7492. Nhãn ngôn ngữ nguồn và phân bố tiếng nói khác hội thoại đầu vào của web. Giữ thực nghiệm. |
| MedQuAD và ViBioMIR | MedQuAD word/char nDCG@5 0,6005/0,6056 trên 78 mục. ViBioMIR cục bộ có 93 chủ đề trong 1.200 chủ đề và 1.220.598 liên kết, thiếu relevance labels cho cấu hình này. |

### Ablation trên cùng năm câu mơ hồ

| Cấu hình | Development | Challenge |
|---|---:|---:|
| Gợi ý từ vựng theo cách baseline | 3/4 | 0/1 |
| Từ điển và luật exact | 0/4 | 0/1 |
| Từ điển, luật và TF-IDF ký tự | 4/4 | 1/1 |
| Từ điển, luật và Logistic Regression phân loại tên triệu chứng | 1/4 | 0/1 |
| Từ điển, luật và embedding E5 | 2/4 | 0/1 |
| Luồng tích hợp offline qua Flask | 4/4 | 1/1 |
| Luồng tích hợp với LM Studio được bật | 4/4 | 1/1 |

Chỉ số là đúng ứng viên top-1, tách 4 câu development và 1 câu challenge. Năm hàng đầu là đối chứng thành phần, các ứng viên TF-IDF/ML/E5 được xếp hạng trước bước ngưỡng xác nhận. Hai hàng cuối chạy qua Flask có ngưỡng và trạng thái phiên. Với chính năm câu này nhánh LM Studio chưa cần gọi. Dùng phép đo LLM trực tiếp ở phần tiếp theo để xem chất lượng và độ trễ của model. [Ablation thành phần và hash](../artifacts/nlp_v2/experiments/e5/paired-ablation.json) · [Hai cấu hình Flask](../artifacts/nlp_v2/experiments/lmstudio/result-after-routing.json)

E5 dùng bản xuất ONNX ghim revision `761b726dd34fb83930e26aab4e9ac3899aa1fa78`, ONNX Runtime 1.32.0 trên CPU, trọng số quantized 118.308.185 byte và giấy phép MIT theo thẻ E5. BGE-M3 được rà soát qua thẻ model. So sánh thực nghiệm dùng E5. BGE-M3 chưa được tải hoặc đo. [E5 model card](https://huggingface.co/intfloat/multilingual-e5-small) · [Bản ONNX](https://huggingface.co/Xenova/multilingual-e5-small/tree/761b726dd34fb83930e26aab4e9ac3899aa1fa78/onnx) · [Hash và benchmark E5](../artifacts/nlp_v2/experiments/e5/result.json) · [BGE-M3 model card](https://huggingface.co/BAAI/bge-m3)

Giấy phép phát hành của tập VietMed-NER chưa được xác nhận trong hồ sơ nguồn. Artifact phục vụ tái lập nội bộ. [Nghiên cứu VietMed](https://aclanthology.org/2025.naacl-industry.59/) · [Nguồn VietMed-NER](https://huggingface.co/datasets/leduckhai/VietMed-NER) · [Kết quả mở rộng](../artifacts/nlp_v2/experiments/extensions-20261205/extensions.json) · [Hash checkpoint](../artifacts/nlp_v2/experiments/extensions-20261205/checkpoint-sha256.json)

## LM Studio tùy chọn

Thử trên API loopback thật, model Qwen2.5 1.5B Instruct Q4_K_M dùng CPU, context 2048. Thời gian nạp trọng số 5,58 s. Tiến trình llama-server peak 1,13 GiB. Lượt đầu gọi parser sau khi weights đã nạp 2,73 s. Bốn ca được gọi model trả JSON hợp lệ. Tổng năm ca thử trực tiếp đúng đề xuất ở ba ca, gồm một ca đã gọi nhưng chọn sai và một ca gate không gọi. Warm p50/p95 1,41/1,83 s tính trên tất cả câu còn lại, gồm ca gate bỏ qua. Không timeout ở lần đo trực tiếp với ngân sách 12 s. Ngân sách của ứng dụng vẫn là 3 s. [Thẻ model, Apache-2.0](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) · [SHA-256 GGUF](../artifacts/nlp_v2/experiments/lmstudio/qwen-sha256.json) · [Log nạp](../artifacts/nlp_v2/experiments/lmstudio/model-load.log)

Trước khi sửa routing, bật LM Studio đạt 3/5 và có một timeout, còn chế độ offline đạt 5/5. Lần đo cuối đạt 5/5 ở cả hai chế độ vì cả năm đều được giải quyết bằng từ vựng hoặc TF-IDF. Warm p50/p95 offline 16,71/18,08 ms, chế độ cấu hình LM Studio 15,94/18,74 ms. Đây là thời gian xử lý ứng viên qua Flask, các con số ở hàng này không bao gồm suy luận LLM. Giữ cấu hình demo mặc định offline và để LM Studio tùy chọn cho nhánh còn mơ hồ. Model thử đã dỡ và API 1234 đã dừng. [Lần đầu](../artifacts/nlp_v2/experiments/lmstudio/result.json) · [Lần cuối](../artifacts/nlp_v2/experiments/lmstudio/result-after-routing.json)

## Giới hạn có ảnh hưởng đến bảo vệ

Cỡ mẫu chú thích thực thể, thời gian và mức độ còn nhỏ. Chưa có bộ câu tiếng Việt gán nhãn độc lập hoặc đánh giá trên bệnh nhân Việt Nam. Các thử nghiệm phương ngữ, phủ định, sửa lời kể, chủ thể và nhiều lượt đo tình huống kỹ thuật. Trong câu ghép có nhiều chủ thể, metadata hiện có thể thiếu span triệu chứng toàn cục. Các phép đối chiếu hiện dùng những bộ đánh giá phù hợp từng nhiệm vụ và chưa tạo thành một ablation end-to-end duy nhất xuyên suốt mọi tổ hợp. Điểm phân loại bệnh với đủ đặc trưng và điểm trong hội thoại ngắn là hai phép đo khác nhau. [Hồ sơ ba bài toán bệnh](../Y_AI_PROJECT_CONTEXT.md)
