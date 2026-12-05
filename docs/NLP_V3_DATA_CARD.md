# Dữ liệu NLP v3 và hướng dẫn gán nhãn

## Cách sử dụng

Các bộ dữ liệu có nhiệm vụ riêng. Split PhoNER dùng huấn luyện và kiểm thử span thực thể cho nghiên cứu. Dữ liệu nội bộ dùng đánh giá hành vi ngôn ngữ và hội thoại. Ba bộ bệnh cung cấp các tác vụ ML chẩn đoán riêng phục vụ đồ án. Mọi checkpoint và file thô của ba bộ bệnh tiếp tục dùng từ máy local. [Manifest NLP](../data/nlp_v3_manifest.json) · [Manifest dữ liệu bệnh](../data/datasets.json)

| Nguồn | Quy mô, nhãn và phạm vi |
|---|---|
| Development NLP v3 | 26 câu và 6 kịch bản với 19 lượt. Một tác giả biên soạn và gán nhãn kỹ thuật. Dùng để sửa và chọn phương pháp. [Dữ liệu](../data/nlp_v3_devel.json) |
| Locked 3.0.0 | 24 câu và 5 kịch bản với 17 lượt. Khóa SHA-256 trước khi sửa runtime. Giữ nguyên biên bản sau khi phát hiện lỗi. [Dữ liệu](../data/nlp_v3_locked.json) |
| Locked 3.0.1 và 3.0.2 | Hai tập mới được khóa trước các bản sửa tương ứng. Lần lượt 10 và 8 câu đơn, mỗi tập có 6 lượt hội thoại. [3.0.1](../data/nlp_v3_patch_locked.json) · [3.0.2](../data/nlp_v3_302_locked.json) |
| Locked 3.0.3 | 8 câu đơn và 6 lượt trong hai phiên. Ca sở hữu bộ phận cơ thể, đổi người kể, phủ định và cảnh báo. Cùng quy trình khóa. [3.0.3](../data/nlp_v3_303_locked.json) |
| Assertion và alias local | 120 mẫu kỹ thuật phân 80/20/20 theo nhóm, bốn trạng thái. Mô hình tên triệu chứng dùng 410/88/85 alias. [Assertion](../data/assertion_patterns.jsonl) · [Các SHA-256 và chia tập](../artifacts/nlp_v3/phase2-20261205-v1/classical/results.json) |
| PhoNER_COVID19 | Tiếng Việt, tin tức về COVID-19, các token âm tiết và nhãn BIO công bố. Dùng nhãn gộp `SYMPTOM_AND_DISEASE`, ngoài nhãn này đổi thành `O`. Sau lọc giữ 4.984 train, 1.969 validation, 2.931 test. [Nguồn và điều khoản](https://raw.githubusercontent.com/VinAIResearch/PhoNER_COVID19/9af190aa76adcfad0a2d14fab9bcab2b252c9c2e/README.md) · [Bài báo](https://aclanthology.org/2021.naacl-main.173/) |

Điều khoản PhoNER cho nghiên cứu hoặc giáo dục và cấm phân phối dữ liệu hoặc bản biến đổi. Tệp gốc lưu dưới thư mục bị Git ignore. Kết quả chia sẻ trong repo là mã thực nghiệm, mô tả và thống kê. Dữ liệu kỹ thuật nội bộ không có giấy phép phân phối riêng ngoài hồ sơ dự án. Tập bệnh nhân hoặc phiên riêng tư không được lấy để huấn luyện.

## Dữ liệu có sẵn đã đối chiếu

| Nguồn | Schema, giới hạn và vai trò |
|---|---|
| DDXPlus English v2 | 1.292.579 ca mô phỏng, English, 49 nhãn nguồn, 223 định nghĩa dấu hiệu. Có split công bố. Bài toán adult dùng giao thức chọn mẫu và bỏ nhóm lặp. CC BY 4.0 theo bản v2. [Tải theo DOI](https://doi.org/10.6084/m9.figshare.22687585.v2) · [Bài báo](https://arxiv.org/abs/2205.09148) |
| UCI Early Stage Diabetes | 520 bảng hỏi Sylhet, 16 đặc trưng, hai lớp. Audit local trước đó ghi 251 nhóm đầu vào khác nhau và 269 dòng lặp sau chuẩn hóa. UCI đánh dấu nguồn có thể có missing. CC BY 4.0. [Nguồn UCI](https://archive.ics.uci.edu/dataset/529/early%2Bstage%2Bdiabetes%2Brisk%2Bprediction) |
| UCI Acute Inflammations | 120 ca tiềm năng do chuyên gia lập, sáu đặc trưng và hai nhãn nhị phân, 99 nhóm đầu vào. UCI ghi không có missing. CC BY 4.0. [Nguồn UCI](https://archive.ics.uci.edu/dataset/184/acute%2Binflammations) |
| VietMed-NER | Văn bản chuyển lời nói y tế tiếng Việt, phép đo cũ dùng cột `words/labels` và giữ 4.616/1.152/3.496 câu sau lọc trùng. Điều khoản phát hành dữ liệu chưa đủ rõ trong hồ sơ. Giữ thí nghiệm nội bộ đã ghi, không phát hành lại. [Nguồn](https://huggingface.co/datasets/leduckhai/VietMed-NER) · [Kết quả v2](NLP_V2_EVALUATION.md) |
| MedQuAD và LiveQA | Hỏi đáp y tế tiếng Anh và tập truy xuất có đánh giá liên quan. Thực nghiệm cũ có 1.935 câu trả lời lập chỉ mục và chấm 78 truy vấn có đáp án phù hợp. Hồ sơ ghi nguồn cho các trích dẫn sử dụng. [MedQuAD](https://github.com/abachaa/MedQuAD) · [LiveQA](https://github.com/abachaa/LiveQA_MedicalTask_TREC2017) |
| ViBioMIR | Gói local gồm 1.200 truy vấn và 1.220.598 liên kết, audit cũ có 93 truy vấn khớp chủ đề. Giấy phép CC BY-NC 4.0 theo hồ sơ nguồn. Cấu hình local thiếu nhãn liên quan để chấm retrieval. [Nguồn](https://huggingface.co/datasets/AIGuruTinix/ViBioMIR) |
| ViMQ | Bài công bố có nhãn intent và span cho câu hỏi y tế tiếng Việt. Đợt này rà soát repo tác giả, chưa xác định giấy phép dữ liệu rõ nên không đưa vào huấn luyện. [Bài công bố](https://arxiv.org/abs/2304.14405) · [Repo tác giả](https://github.com/tadeephuy/ViMQ) |

Giao thức UCI chia nhóm theo vector đặc trưng, dùng validation nội bộ trong outer fold. Giao thức DDXPlus loại nhóm lặp trước khi tạo góc nhìn thiếu dấu hiệu. Các bài toán có nhãn khác nhau được lưu riêng. Báo cáo audit có chi tiết số dòng đọc, trường dữ liệu, cách loại trùng, kiểm hash và giới hạn đại diện. [Hồ sơ nguồn và giao thức](../Y_AI_PROJECT_CONTEXT.md#audit-09)

## Hướng dẫn gán nhãn

- Giữ nguyên `text`. Ghi `id`, `group`, nền tảng nguồn, phiên bản, trạng thái rà soát và tag hiện tượng. Với hội thoại, giữ từng lượt trong cùng `scenario`.
- Ghi `surface` đúng từng ký tự nguyên văn và đánh số `occurrence` nếu cùng cụm lặp lại. Script xác minh và suy ra offset đóng-mở `[start, end)` theo ký tự Python. Văn bản tìm kiếm NFC/bỏ dấu được dẫn xuất. Offset này có thể khác chỉ số UTF-16 của JavaScript.
- `facts` là kết quả đã xác nhận hoặc đã ghi trong phiên của người dùng. Dùng `present`, `absent`, `resolved`, `unknown`. Dữ kiện chưa được nhắc vắng mặt trong facts. Với nhiều người, gán chủ thể trên mention. Dùng `current` hoặc `past` khi có căn cứ. Lời dẫn hoặc giả định nằm ngoài facts. Future và hypothetical có thể là tag phạm vi câu, phần metric thời gian chỉ tính span đã gán trong benchmark.
- Chỉ tính span trong các loại được khai báo trong `annotated_types`. Mặc định là `SYMPTOM`. Một ca có thể ghi thêm `TEST`, `DISEASE`, `MEDICATION` hoặc `MEASUREMENT`. `severity` dùng `low`, `high`, `unspecified`. Đánh dấu expected urgent theo hành vi an toàn đã quy định cho ca kỹ thuật. Các ví dụ cặp dấu hiệu tham chiếu nguồn hướng dẫn của NHS. [Nguồn](https://www.nhs.uk/symptoms/chest-pain/)
- Phân vai theo tình huống và nguồn. Dùng tập đã mở trong phát triển cho regression. Tạo tập khóa mới cho bản sửa từ phát hiện trên tập trước. Chốt SHA-256 và cấu hình trước khi chấm. Chỉ lưu số liệu tổng hợp với nguồn hạn chế phân phối.

## Kiểm tra chất lượng và leakage

Script kiểm SHA-256, span theo nguyên văn, trùng ID và nhóm, trùng sau bỏ dấu và chuẩn hóa, cùng cặp gần trùng theo SequenceMatcher ngưỡng 0,90 trên câu hoặc cả chuỗi hội thoại. Các audit engineering không gặp trùng nhóm hoặc đơn vị giữa development và bộ locked. Đối chiếu thêm 3.0.3 với ba bộ khóa trước cũng không gặp cặp vượt ngưỡng. Các cụm ngắn và hiện tượng ngữ pháp có thể dùng chung. Bộ kỹ thuật do cùng một người biên soạn, nên chỉ mô tả các nhóm được kiểm. [Audit 3.0.0](../artifacts/nlp_v3/phase2-20261205-v1/engineering-data-audit.json) · [Audit 3.0.3](../artifacts/nlp_v3/phase2-release-20261205-v303/engineering-data-audit.json) · [Đối chiếu giữa các bản](../artifacts/nlp_v3/phase2-release-20261205-v303/cross-version-data-audit.json)

PhoNER thẩm định schema dòng, token, BIO và blob SHA-1 của tệp công bố. Bỏ sau chuẩn hóa gồm 43 train, 31 validation, 69 test. Trong 69 dòng test, 52 đụng khóa train, 11 đụng khóa validation và 6 trùng nội bộ. Một số nhóm còn khác nhãn nên chỉ giữ lần xuất hiện đầu. Tệp thiếu article ID, nên kiểm trùng cấp câu và số liệu theo khóa che số chưa loại hết khả năng trùng chủ đề hoặc bài báo. Chỉ đọc test sau khóa mã và model. [SHA-256 train/validation](../artifacts/nlp_v3/phase2-20261205-v1/phoner/validation.json) · [SHA-256 test và audit](../artifacts/nlp_v3/phase2-20261205-v1/phoner/test-v3.json)
