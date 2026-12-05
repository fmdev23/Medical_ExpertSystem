# Y-AI — Ma trận huấn luyện và hội thoại ngày 05/12/2026

Y-AI là ứng dụng AI lai. Demo dùng xử lý ngôn ngữ tiếng Việt để ghi dữ kiện, luật để ưu tiên an toàn, cơ sở tri thức có nguồn để đối chiếu và mô hình học máy để kiểm tra đồng thuận khi đủ điều kiện.

## 21 tổ hợp nằm ở đâu?

Trong ảnh và CSV, dòng 1 là tiêu đề. Các dòng **2–8** thuộc UCI Early Stage Diabetes, **9–15** thuộc UCI Acute Inflammations và **16–22** thuộc DDXPlus. Mỗi dòng ghi kết quả huấn luyện và đánh giá của một họ mô hình trên một bộ. Ba bộ được xử lý độc lập, mỗi bộ dùng đủ bảy họ. Cột `selected` ở ngoài cùng bên phải đánh dấu họ được chọn theo Macro-F1 validation trong từng bộ. [CSV 21 tổ hợp](../artifacts/bao-ve-20261204/experiments.csv) · [Log huấn luyện](../artifacts/bao-ve-20261204/train.log) · [Tham số và cách chia](../artifacts/bao-ve-20261204/experiments.json)

Mỗi ô dưới đây là Macro-F1 đánh giá. DDXPlus dùng tập test chính thức đã lấy mẫu. Hai bộ UCI dùng dự đoán ngoài fold gộp của năm fold có tách nhóm biểu diễn trùng. Ô in đậm là kết quả của mô hình được chọn bằng **validation**.

| Họ mô hình | Early Stage Diabetes | Acute Inflammations | DDXPlus |
|---|---:|---:|---:|
| Logistic Regression | 0,8497 | **1,0000** | 0,9951 |
| Bernoulli Naive Bayes | 0,7840 | 0,7709 | **0,9953** |
| Linear SVM | 0,8325 | 1,0000 | 0,9944 |
| Random Forest | 0,9002 | 0,9898 | 0,9931 |
| MLP | 0,8586 | 0,9957 | 0,9944 |
| ExtraTrees | **0,8951** | 1,0000 | 0,9927 |
| Decision Tree | 0,8767 | 1,0000 | 0,9359 |

Macro-F1 là trung bình F1 của các lớp. Với Acute, bảng dùng trung bình F1 của hai đầu ra dương. Accuracy của Acute đòi cả hai nhãn của một dòng khớp. Điểm trong bảng mô tả toàn bộ phần đánh giá. Xác suất bệnh của một cá nhân cần dữ liệu và đánh giá lâm sàng phù hợp.

| Bộ và nguồn | Mô hình đã chọn | Vai trò |
|---|---|---|
| DDXPlus English v2. Các ca mô phỏng do tác giả công bố. Dự án lấy 18.770 train, 4.661 validation và 4.656 test trong lần huấn luyện chính. [Bài báo](https://arxiv.org/abs/2205.09148) · [Tải trên Figshare](https://figshare.com/articles/dataset/DDXPlus_Dataset_English_/22687585/2) | Bernoulli Naive Bayes. Validation 0,9964. [Mô hình đã lưu](../artifacts/bao-ve-20261204/ddxplus_best.joblib) | Là mô hình đối chiếu đang được demo nạp. Học 47 nhãn từ mẫu train. Demo chỉ hiện đối chiếu cho cúm, viêm phế quản và trào ngược khi qua điều kiện bằng chứng và cùng nhóm với cơ sở tri thức. |
| UCI Early Stage Diabetes. 520 bảng hỏi của bệnh nhân tại Sylhet Diabetes Hospital, 16 đặc trưng, nhãn `Positive`/`Negative`. [Trang UCI và ZIP](https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction) | ExtraTrees. Validation 0,9330. [Mô hình đã lưu](../artifacts/bao-ve-20261204/early_diabetes_best.joblib) | Thực nghiệm phân loại nguy cơ theo bảng hỏi. Random Forest có test Macro-F1 0,9002, cao hơn ExtraTrees 0,8951. Tiêu chí chọn đã dùng validation, nơi ExtraTrees đứng đầu. |
| UCI Acute Inflammations. 120 ca do chuyên gia xây dựng, sáu đầu vào và hai nhãn nhị phân về viêm bàng quang và viêm thận nguồn gốc bể thận. [Trang UCI và ZIP](https://archive.ics.uci.edu/dataset/184/acute+inflammations) | Logistic Regression. Validation 1,0000, đồng điểm Linear SVM và MLP. Logistic Regression đứng đầu trong thứ tự khai báo khi hòa. [Mô hình đã lưu](../artifacts/bao-ve-20261204/acute_inflammations_best.joblib) | Thực nghiệm hai đầu ra, mỗi đầu ra có một bộ phân loại. Điểm 1,0000 mô tả mức khớp trong bộ 120 ca do chuyên gia thiết kế. |

Flask nạp mô hình DDXPlus từ `artifacts/ddxplus_best.joblib`. Hai checkpoint UCI phục vụ phần thực nghiệm. Các câu nhập từ bản ghi UCI trên Chrome kiểm tra phần đọc lời kể và giữ phiên. Logistic Regression kết hợp TF-IDF trong bộ hiểu trạng thái triệu chứng là một mô hình cục bộ riêng, có thể giúp phân biệt triệu chứng đã xác nhận, bị phủ định, đã hết hoặc chưa rõ. [Nạp DDXPlus](../diagnosis.py) · [Mô hình trạng thái](../assertion_model.py) · [Vị trí nguồn và lệnh tự train](TAI_DU_LIEU_VA_TU_TRAIN.md)

## Thuật toán học gì?

- **Bernoulli Naive Bayes** là thuật toán phân loại xác suất thuộc học máy có giám sát. “Bernoulli” chỉ đầu vào nhị phân. Khi học, thuật toán ước lượng tần suất lớp và xác suất từng đặc trưng bật trong mỗi lớp. “Naive” là giả định các đặc trưng độc lập khi đã biết lớp. Khi chat, `1` là mã dấu hiệu hiện có, `0` là mã không được đưa vào vector ở lượt đó. `0` có thể do người dùng chưa kể. Flask chỉ hiển thị nhóm được đối chiếu sau khi xét dấu hiệu mấu chốt, độ tách điểm và sự đồng thuận với cơ sở tri thức. [Thuật toán BernoulliNB](https://scikit-learn.org/stable/modules/naive_bayes.html#bernoulli-naive-bayes) · [Điều kiện hiển thị](../diagnosis.py)
- **ExtraTrees** gộp dự đoán của nhiều cây quyết định với ngưỡng chia được lấy ngẫu nhiên. **Logistic Regression** học trọng số tuyến tính để phân loại. **MLP** là mạng nơ-ron truyền thẳng. Mạng trong đồ án có hai tầng ẩn và đã được huấn luyện trên cả ba bộ. [ExtraTrees](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesClassifier.html) · [Logistic Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) · [MLP](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#multi-layer-perceptron)
- **Lúc hội thoại**, dữ kiện mới như “hết ho rồi” cập nhật trạng thái trong SQLite. Mô hình dùng bộ tham số đã huấn luyện để tính lại kết quả theo dữ kiện mới. **Lúc huấn luyện**, các tham số thay đổi từ dữ liệu có nhãn. Chuyển sang deep learning vẫn cần huấn luyện. Với mô hình có trọng số huấn luyện sẵn, có thể dùng trực tiếp để suy luận, hoặc tinh chỉnh bằng dữ liệu phù hợp. [Lưu và đọc phiên](../storage.py) · [Transfer learning](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)

## Tăng dữ liệu train có giúp không?

Cột `partial_test_macro_f1` trong ma trận gốc cho thấy DDXPlus với 1–3 dấu hiệu đã ánh xạ đạt **0,3199** bằng Bernoulli Naive Bayes, **0,5536** bằng Logistic Regression và **0,5536** bằng MLP khi làm tròn bốn chữ số. Điều này giải thích lý do cần đánh giá mô hình theo lượng thông tin điển hình của hội thoại, ngoài điểm test đủ trường.

Ngày 05/12 đã chạy thêm sáu lần fit CPU. Mỗi họ dùng cùng thiết lập ở hai mức **9.387 và 18.770 ca train**. Cả sáu lần được đánh giá trên cùng 4.600 ca chọn từ test chính thức của DDXPlus sau khi loại nhóm trùng với ma trận chính. Trong đó 4.146 ca có dấu hiệu ánh xạ để chấm đầu vào 1–3 dấu hiệu. Dữ liệu vẫn từ bản phát hành DDXPlus v2. [Bản ghi từng lần fit, tham số và hash nguồn](../artifacts/doi-chieu-mo-hinh-20261205/train-size-study.json)

| Mô hình | 9.387 ca, Macro-F1 với 1–3 dấu hiệu | 18.770 ca, Macro-F1 với 1–3 dấu hiệu |
|---|---:|---:|
| Bernoulli Naive Bayes | 0,3198 | 0,3279 |
| Logistic Regression | 0,5654 | 0,5648 |
| MLP | 0,5630 | 0,5606 |

Logistic Regression đứng đầu ở cả hai mức trong phép thử này. Hai mức kích thước chỉ cho biết độ nhạy trên một nguồn mô phỏng. Nếu thay mô hình đối chiếu trong demo, cần đo thêm tỷ lệ đối chiếu đúng và số ca đủ điều kiện gắn đối chiếu sau cổng tri thức. Lượt này giữ checkpoint đang tích hợp. Ưu tiên phát triển là thêm hội thoại tiếng Việt có nguồn và nhãn được rà, với cách nói, phủ định, sửa lời và dữ kiện thiếu tương tự lỗi quan sát trên Chrome. Một hướng kết hợp khác là bảng hỏi chuyên biệt để định tuyến riêng đến mô hình UCI tương ứng khi đủ đúng trường đầu vào. Các bộ có nhãn khác nhau nên điểm của chúng phục vụ từng bài toán. [Đối chiếu từng họ và ngưỡng hiển thị](../artifacts/bao-ve-20261204/diagnosis_sparse_matrix.json) · [Đường cong học](https://scikit-learn.org/stable/modules/learning_curve.html#learning-curve)

## Kiểm thử trên Flask và Chrome

Chrome **158.0.8127.108** chạy có cửa sổ trên Windows và gửi từ ô nhập thật đến Flask. Mỗi phiên được nhập vai bằng tiếng Việt từ sáu bản ghi nguồn đã truy được đến hàng gốc. Bản ghi Sylhet xuất phát từ bảng hỏi bệnh nhân, ba bản ghi DDXPlus từ bộ mô phỏng công bố và hai bản ghi Acute từ bộ do chuyên gia xây dựng. Các câu hỏi nối tiếp là lời nhập vai để thử tính năng. Phản hồi bên ngoài đã tắt trong lượt chạy, mô hình DDXPlus cục bộ vẫn hoạt động. [Bản Flask đã sửa](http://localhost:10006/)

| Nhóm | Bản ghi | Lượt gửi | Kiểm tra trước → sau |
|---|---|---:|---:|
| Hỏi căn cứ, mô hình, tỷ lệ, nhiệt độ giả định và ưu tiên | DDXPlus `test:2169`, `test:2473`, `test:5595`. Sylhet dòng 4. Acute dòng 15 và 108. | 47 qua 6 phiên | 225/261 → 261/261 |
| Hỏi qua hai câu, hỏi tự học và kể dấu hiệu mới ngay sau câu hỏi mô hình | DDXPlus `test:2169`, `test:5595` | 9 qua 2 phiên | 48/56 → 56/56 |
| Phiên dài, phủ định, hỏi lại, tải lại trang và tải tóm tắt | Sylhet dòng 4 | 32 qua 1 phiên | 170/170 trên bản đã sửa |

- Câu “Vì sao bạn nói tui bị cúm?” trước đây tạo nhầm trạng thái tự báo mắc cúm, làm mất đối chiếu DDXPlus. Bản sửa giữ dữ kiện và giải thích dấu hiệu căn cứ, kể cả khi người dùng thêm “Tui chỉ hỏi cho rõ thôi.” Câu hỏi về mô hình chỉ nêu Bernoulli Naive Bayes khi lượt đó có đối chiếu. Câu hỏi tự học giải thích việc lưu phiên và việc huấn luyện riêng. [Ảnh phiên hỏi lại](../artifacts/doi-chieu-mo-hinh-20261205/followup-after-cum-hoi-hai-cau-va-tu-hoc.png)
- Số **41,1 °C** được nêu làm ví dụ trước đây ghi đè **36,7 °C** đã báo. Bản sửa giữ **36,7 °C** và xác nhận rõ số trong ví dụ. Khi người dùng đo lại đúng **36,7 °C**, web xác nhận lần đo mới. Phiên của dòng 108, nơi **41,1 °C** được báo là số đo thực tế, đi qua nhánh ưu tiên. Câu hỏi mô hình kèm lời báo khó thở thật cũng đi qua cảnh báo. [Ảnh phiên số đo](../artifacts/doi-chieu-mo-hinh-20261205/after-so-do-duoc-neu-lam-vi-du.png)

[Biên bản 47 lượt trước](../artifacts/doi-chieu-mo-hinh-20261205/before.json) · [Biên bản 47 lượt sau](../artifacts/doi-chieu-mo-hinh-20261205/after.json) · [9 lượt bổ sung trước](../artifacts/doi-chieu-mo-hinh-20261205/followup-before.json) · [9 lượt bổ sung sau](../artifacts/doi-chieu-mo-hinh-20261205/followup-after.json) · [Phiên 32 lượt](../artifacts/doi-chieu-mo-hinh-20261205/long-session.json) · [Tóm tắt tải từ web](../artifacts/doi-chieu-mo-hinh-20261205/long-session-tom-tat-sylhet.txt)

Hồi quy bổ sung trên cùng bản mã đạt **138/138 kịch bản, 329/329 lượt** qua Chrome và **41/41 kiểm thử Python**. Khi các lượt tự động chạy dồn vượt 60 yêu cầu/phút, Flask trả HTTP 429. Phiên 32 lượt thành công khi chạy lại sau cửa sổ giới hạn. [Biên bản hồi quy Chrome](../artifacts/doi-chieu-mo-hinh-20261205/dialogue-chrome/semantic-check.json) · [Log kiểm thử Python](../artifacts/doi-chieu-mo-hinh-20261205/unittest.log)

Phép thử phần mềm đánh giá tiếp nhận và duy trì dữ kiện, cách trả lời và luồng ưu tiên. Nó có phạm vi khác với đánh giá hiệu quả lâm sàng trên người bệnh Việt Nam.
