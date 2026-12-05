# Y-AI — Báo cáo tiến độ Đồ án 2

**Ngày đối chiếu 04/12/2026 · Giờ Việt Nam · Trường Đại học Nam Cần Thơ**

Đã huấn luyện lại **7 họ mô hình trên từng bộ trong 3 bộ dữ liệu độc lập**, lưu kết quả của **21/21 tổ hợp** và kiểm tra demo Y-AI bằng Google Chrome trên **56 bản ghi nguồn**. Ảnh trao đổi ngày 05/11/2026 ghi yêu cầu tối thiểu 3 bộ dùng riêng, áp dụng ít nhất 5 mô hình lên cả 3 bộ và có ứng dụng demo.

| Hạng mục | Kết quả kiểm chứng |
|---|---|
| Nguồn và đầu vào | 5/5 tệp thành phần DDXPlus khớp MD5 Figshare v2. 520/520 dòng Early Stage Diabetes và 120/120 dòng Acute Inflammations khớp nguồn UCI sau chuẩn hóa định dạng. |
| Huấn luyện | 21 tổ hợp đã chạy trên CPU. Log có thời điểm, tên từng bộ và mô hình, thời gian fit, Macro-F1 validation và đánh giá. JSON lưu tham số, kết quả từng lớp, fold và mã SHA-256. |
| Tích hợp | Chat tiếng Việt sử dụng luật ưu tiên an toàn, hướng dẫn có nguồn và Bernoulli Naive Bayes từ DDXPlus để đối chứng khi cùng nhóm. Hai bộ UCI được đánh giá offline. |
| Chrome thật | 56/56 ca chạy qua HTTP và giao diện, 57 lượt gửi. 18 ca đến từ bảng hỏi bệnh nhân của UCI. 38 ca còn lại là bản ghi công bố từ hai nguồn mô phỏng hoặc chuyên gia xây dựng. |
| Phần mở rộng | Đã chạy lại VietMed-NER, MedQuAD/LiveQA và kiểm kê ViBioMIR. Chúng phục vụ các bài toán ngôn ngữ và truy xuất. |

Mở [log train](../artifacts/bao-ve-20261204/train.log), [bảng 21 tổ hợp](../artifacts/bao-ve-20261204/experiments.csv), [đối chiếu nguồn](../artifacts/bao-ve-20261204/source-verification.json) và [biên bản Chrome](../artifacts/bao-ve-20261204/chrome-results.json).

## 1. Ba bộ dữ liệu và nơi tải

### DDXPlus English v2

Nhóm Fansi Tchango và cộng sự công bố dữ liệu tại NeurIPS 2022. Các ca được sinh từ cơ sở tri thức y khoa và hệ thống luật của tác giả. Kho gốc ghi giấy phép CC BY. Bản tiếng Anh v2 có **1.292.579 ca, 49 bệnh, 223 định nghĩa bằng chứng**, gồm 208 loại nhị phân, 10 loại danh mục và 5 loại đa chọn. Các tệp đóng gói chia sẵn 1.025.602 train, 132.448 validation và 134.529 test. [Bài báo](https://arxiv.org/abs/2205.09148) · [Kho tác giả](https://github.com/mila-iqia/ddxplus) · [Tải Figshare English v2](https://figshare.com/articles/dataset/DDXPlus_Dataset_English_/22687585/2)

- Một hàng chứa tuổi, giới, bằng chứng ban đầu, tập bằng chứng, bệnh đích và danh sách chẩn đoán phân biệt. Chương trình lấy nhãn từ `PATHOLOGY`, dùng `EVIDENCES` làm đặc trưng và dùng `INITIAL_EVIDENCE` để ưu tiên triệu chứng mở đầu ở phép thử rút gọn. Tuổi và giới tham gia lọc, nhận diện nhóm trùng. `DIFFERENTIAL_DIAGNOSIS` không tham gia đầu vào.
- Chỉ lấy ca từ 18 tuổi. Giữ nhãn có ít nhất 20 ca trưởng thành trong train gốc và lấy mẫu theo nhãn với seed 42, tối đa 400/100/100 ca mỗi nhãn theo ba tập. Sau khi kiểm tổ hợp tuổi, giới và bộ bằng chứng, số ca giữ lại là **18.770 / 4.661 / 4.656**, gồm 47 nhãn. Đã loại lần lượt 30, 12 và 15 bản ghi trùng nhóm trong mẫu.
- Bảng ánh xạ cố định của dự án nối 46 mã hoặc giá trị bằng chứng sang 27 khái niệm triệu chứng tiếng Việt. Phần train có 40.850 lượt biểu diễn từ 18.770 ca, tính cả bản đủ đặc trưng và các bản chiếu cùng ca. Tập kiểm tra vẫn lấy nhãn và bản ghi gốc của nguồn. [Bảng ánh xạ](../data/ddxplus_vi.json) · [Kiểm kê dữ liệu](../artifacts/bao-ve-20261204/data-and-app-audit.json)
- ZIP đã dùng nằm tại `data/raw/ddxplus-v2.zip`. Năm tệp gồm ba ZIP con và hai JSON từ điển khớp MD5 do API Figshare công bố. Mã SHA-256 của ZIP dùng khi train nằm trong danh mục và báo cáo. [ZIP đã dùng](../data/raw/ddxplus-v2.zip) · [Metadata v2](https://api.figshare.com/v2/articles/22687585/versions/2)

### UCI Early Stage Diabetes Risk Prediction

UCI mô tả đây là dữ liệu bảng hỏi trực tiếp tại Sylhet Diabetes Hospital, Bangladesh. Tệp CSV có **520 dòng, 16 đặc trưng**, gồm tuổi, giới và 14 dấu hiệu có/không. Nhãn `class` có **320 Positive / 200 Negative**. Tuổi quan sát trong tệp là 16–90. File có 251 nhóm đặc trưng khác nhau và 269 dòng lặp theo nhóm. Nguồn chính cấp phép CC BY 4.0. [Trang UCI và cách trích dẫn](https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction) · [Tải ZIP UCI](https://archive.ics.uci.edu/static/public/529/early+stage+diabetes+risk+prediction+dataset.zip)

Các trường gồm tiểu nhiều, khát nhiều, sụt cân đột ngột, yếu người, đói nhiều, nấm sinh dục, nhìn mờ, ngứa, dễ cáu, chậm lành, liệt một phần, cứng cơ, rụng tóc và béo phì. File dùng trong lượt train là `data/raw/early_diabetes/diabetes_data_upload.csv`. Bản train và bản UCI vừa tải khác cách xuống dòng. Toàn bộ hàng, thứ tự và giá trị khớp khi đọc CSV. [File đã dùng](../data/raw/early_diabetes/diabetes_data_upload.csv)

### UCI Acute Inflammations

Jacek Czerniak cung cấp **120 ca tiềm năng do chuyên gia xây dựng**, gồm 6 đặc trưng. Năm dấu hiệu có/không đi kèm nhiệt độ là buồn nôn, đau thắt lưng, mót tiểu, đau khi tiểu và triệu chứng ở niệu đạo. Hai cột đích độc lập là viêm bàng quang và viêm thận nguồn gốc bể thận. Bốn tổ hợp nhãn `(0,0)`, `(1,0)`, `(0,1)`, `(1,1)` có lần lượt 30, 40, 31 và 19 dòng. Có 99 nhóm đặc trưng và 21 dòng lặp theo nhóm. Nguồn chính cấp phép CC BY 4.0. [Trang UCI và cách trích dẫn](https://archive.ics.uci.edu/dataset/184/acute+inflammations) · [Tải ZIP UCI](https://archive.ics.uci.edu/static/public/184/acute+inflammations.zip)

Hai file đặt tại `data/raw/acute_inflammations/diagnosis.data` và `diagnosis.names`. Tệp giá trị có dấu phẩy thập phân ở cột nhiệt độ. Bản giá trị mới từ UCI dùng mã hóa khác bản train. Tất cả 120 dòng đã đối chiếu khớp nội dung và thứ tự. Tệp mô tả khớp cả SHA-256. [Dữ liệu đã dùng](../data/raw/acute_inflammations/diagnosis.data) · [Từ điển trường](../data/raw/acute_inflammations/diagnosis.names)

Hai file UCI tải chính thức đã được thử trực tiếp với bộ đọc sau khi bổ sung các SHA-256 đã xác minh. Dùng [gói UCI đã train](../artifacts/uci_inputs.zip) để tái lập đúng đầu vào từng byte, hoặc giải nén hai ZIP chính thức vào vị trí ở trên. [Danh mục phiên bản và hash](../data/datasets.json) · [Kiểm tra bộ đọc với bản tải UCI](../artifacts/bao-ve-20261204/official-loader-check.json)

## 2. Cách huấn luyện và bằng chứng

Ba bộ có ba không gian nhãn riêng. Mỗi lần fit tạo mới bộ biến đổi `DictVectorizer` và trình phân loại. Tuổi hoặc nhiệt độ của UCI được mã hóa theo các ngưỡng thứ bậc, còn thuộc tính có/không được mã hóa thành đặc trưng rời rạc. Hiện tượng trùng đặc trưng trong UCI được xử lý bằng `StratifiedGroupKFold` với **5 fold ngoài**, giữ cả nhóm trong cùng một phần. Trong mỗi phần học, thử hai cấu hình trên validation tách nhóm, rồi fit lại cấu hình chọn trên toàn bộ phần học và dự đoán phần test của fold. Hai nhãn Acute được giữ bằng `MultiOutputClassifier`. Điểm UCI tính trên các dự đoán ngoài fold gộp lại.

DDXPlus dùng validation chính thức để chọn tham số và họ mô hình theo Macro-F1. Hàng test được chấm sau bước fit. Ba họ thắng theo tiêu chí validation được lưu vào ba tệp `*_best.joblib`. Mô hình UCI được fit trên toàn bộ bộ tương ứng sau bước đánh giá để tạo tệp bàn giao. CSV và JSON lưu bằng chứng của cả 21 tổ hợp. [Mã cách chia và fit](../diagnosis_training.py) · [Mã đọc và kiểm nguồn](../diagnosis_data.py)

| Mô hình | Thành phần học từ dữ liệu | Hai cấu hình thử |
|---|---|---|
| Logistic Regression | Trọng số tuyến tính theo lớp | C 0,5 và 2 |
| Bernoulli Naive Bayes | Tần suất đặc trưng nhị phân theo lớp | alpha 0,5 và 1 |
| Linear SVM | Biên phân loại tuyến tính | C 0,1 và 1 |
| Random Forest | 80 cây, mỗi lá tối thiểu hai mẫu | Độ sâu 14 và 26 |
| MLP | Hai tầng ẩn, tối đa 110 vòng lặp | 48–24 và 64–32 nút |
| ExtraTrees | 80 cây với ngưỡng chia ngẫu nhiên | Độ sâu 14 và 26 |
| Decision Tree | Một cây, mỗi lá tối thiểu ba mẫu | Độ sâu 12 và 24 |

Lượt chính ngày 04/12 chạy từ 17:07:34 đến 17:08:49, thời gian **74,565 giây** trên AMD Ryzen 7 5825U, Windows, Python 3.14.3, scikit-learn 1.8.0, NumPy 2.4.4, joblib 1.5.3. Phần mở rộng tiếp theo mất 40,746 giây. Macro-F1 đánh giá của cả 21 tổ hợp khớp báo cáo đang có ở `artifacts/experiments.json`. [Log đầy đủ](../artifacts/bao-ve-20261204/train.log) · [JSON thí nghiệm và mã kiểm tra](../artifacts/bao-ve-20261204/experiments.json)

### Kết quả đủ 21 tổ hợp

Mỗi ô là **Accuracy / Macro-F1** trên test DDXPlus hoặc dự đoán ngoài fold UCI. Ô in đậm là họ được chọn theo Macro-F1 validation. Với Acute, Accuracy đo tỷ lệ khớp đồng thời hai nhãn và Macro-F1 là trung bình F1 của hai đầu ra dương.

| Mô hình | DDXPlus, 4.656 ca | UCI Early Diabetes, 520 ca | UCI Acute, 120 ca |
|---|---:|---:|---:|
| Logistic Regression | 0,9951 / 0,9951 | 0,8577 / 0,8497 | **1,0000 / 1,0000** |
| Bernoulli Naive Bayes | **0,9953 / 0,9953** | 0,7942 / 0,7840 | 0,6083 / 0,7709 |
| Linear SVM | 0,9944 / 0,9944 | 0,8423 / 0,8325 | 1,0000 / 1,0000 |
| Random Forest | 0,9931 / 0,9931 | 0,9058 / 0,9002 | 0,9833 / 0,9898 |
| MLP | 0,9944 / 0,9944 | 0,8673 / 0,8586 | 0,9917 / 0,9957 |
| ExtraTrees | 0,9927 / 0,9927 | **0,9019 / 0,8951** | 1,0000 / 1,0000 |
| Decision Tree | 0,9291 / 0,9359 | 0,8808 / 0,8767 | 1,0000 / 1,0000 |
| Mốc lớp phổ biến | 0,0215 / 0,0009 | 0,6154 / 0,3810 | 0,2667 / 0,1325 |

- **DDXPlus.** Bernoulli Naive Bayes thắng validation với Macro-F1 0,9964, dùng alpha 0,5. Với đủ bằng chứng, dự đoán đúng 4.634/4.656, Top-3 đạt 4.656/4.656. Với tối đa 3 triệu chứng trong 4.192 ca có ánh xạ, Macro-F1 giảm còn 0,3199 và Accuracy còn 0,4225. Với toàn bộ triệu chứng đã ánh xạ của cùng 4.192 ca, Macro-F1 là 0,3888. Các con số này cho thấy lượng dữ kiện ảnh hưởng lớn đến xếp hạng.
- **Early Diabetes.** ExtraTrees dẫn validation với 0,9330 và đạt 0,8951 ngoài fold. Random Forest đạt điểm ngoài fold cao nhất 0,9002. Tiêu chí chọn model dùng thứ hạng validation. Bộ này có dữ liệu từ một cơ sở tại Bangladesh.
- **Acute.** Logistic Regression đồng điểm validation 1,0000 với Linear SVM và MLP. Thứ tự khai báo quyết định trường hợp hòa. Bài toán có 120 ca được thiết kế bởi chuyên gia, vì vậy kết quả 1,0000 phản ánh khả năng tái hiện nhãn trong benchmark này.

### Đầu vào hội thoại và độ bao phủ

Điều kiện hiển thị offline của DDXPlus dùng dấu hiệu mấu chốt, ít nhất hai triệu chứng và chênh lệch điểm giữa hai nhãn đầu. Ngưỡng được chọn trên validation. Test của ma trận cũng được dùng làm điều kiện giữ hoặc loại nhãn. Ba nhãn được giữ là cúm, viêm phế quản và trào ngược dạ dày thực quản. Trong 4.656 ca, 175 ca vượt cổng offline (**3,76%**), 174/175 đúng nhãn nguồn (**99,43% trên nhóm được hiển thị**). Chat thực tế còn kiểm tra luật có nguồn và dấu hiệu cảnh báo trước khi dùng đối chứng.

Phép thử với tối đa ba dấu hiệu được chạy lại trên 4.600 bản ghi khác trong test chính thức, loại ID và nhóm thô đã dùng trong ma trận. Trên 4.146 ca có ánh xạ, Logistic Regression đạt Macro-F1 0,5648 và Bernoulli Naive Bayes 0,3279. Chính sách Bernoulli Naive Bayes đã lưu bật đối chứng trên 100/4.600 ca, trong đó 98 ca khớp nhãn. [Đánh giá đầu vào ít dấu hiệu](../artifacts/bao-ve-20261204/diagnosis_sparse_matrix.json)

Bộ test DDXPlus có 0 nhóm tuổi/giới/bằng chứng gốc trùng train. Khi bỏ tuổi và giới, 691/4.656 hàng test có biểu diễn đầy đủ dạng từ điển trùng một hàng train. Kiểm tra thêm ở đầu vào của mô hình loại 744 hàng có vector trùng một biểu diễn train hoặc validation. Trên 3.912 hàng còn lại thuộc đủ 47 nhãn, cùng mô hình đạt Accuracy 0,9944 và Macro-F1 0,9953. Đây là kiểm tra độ nhạy trên cùng nguồn mô phỏng. [Kiểm kê nhóm và trùng đặc trưng](../artifacts/bao-ve-20261204/data-and-app-audit.json) · [Điểm sau lọc vector trùng](../artifacts/bao-ve-20261204/ddxplus-overlap-sensitivity.json)

## 3. Ứng dụng đã triển khai đến đâu

| Thành phần | Hành vi quan sát được từ mã và kiểm thử |
|---|---|
| Giao diện và HTTP | Flask phục vụ HTML, CSS và JavaScript. `POST /api/chat` trả các sự kiện SSE chứa dữ kiện, nội dung và kết quả. Web cập nhật bong bóng chat và bảng triệu chứng, hỗ trợ gửi bằng Enter hoặc nút. |
| Hiểu lời kể | Từ điển 62 mã triệu chứng. Hội thoại giữ riêng đang có, phủ định, đã hết và chưa rõ. Tuổi, giới, thời điểm, vị trí và ảnh hưởng sinh hoạt được đọc khi biểu đạt rõ. Tên bệnh do người dùng báo có trạng thái riêng cho 11 chủ đề. |
| Ưu tiên và đối chứng | Luật an toàn xét trước. Kho hướng dẫn đang hoạt động có 10 chủ đề và 14 mẫu đánh giá. Chat ưu tiên mẫu có nguồn, rồi gọi model DDXPlus khi phù hợp và chỉ gắn đối chứng nếu cùng nhóm. 52 luật cũ còn phục vụ đối chiếu thực nghiệm. |
| Phiên hội thoại | SQLite giữ dữ kiện và tối đa 30 cặp trao đổi gần nhất trong phiên có thời hạn 2 giờ kể từ lần lưu. Có tải tóm tắt văn bản, làm mới phiên và khôi phục khi tải lại trang. |
| Dịch vụ AI tùy chọn | LM Studio, Gemini hoặc OpenAI hỗ trợ hiểu lời kể. Máy chủ xác nhận dữ kiện trước khi đưa vào luồng đối chiếu. Lượt Chrome chạy cấu hình cục bộ với các dịch vụ AI tắt. |

Luồng demo đi từ **Chrome → Flask → chuẩn hóa triệu chứng và phiên → cảnh báo an toàn → tri thức có nguồn → đối chứng DDXPlus khi đủ điều kiện → SSE và giao diện**. [API](../app.py) · [Hội thoại](../chatbot.py) · [Lưu phiên](../storage.py) · [Nạp mô hình](../diagnosis.py)

## 4. Kiểm thử bằng Chrome thật

Playwright 1.62.1 chạy trên **Google Chrome 158.0.8127.108** đã cài trên Windows, ở chế độ headless. Chrome mở trang Flask qua loopback, điền ô chat, gửi, đọc SSE và đối chiếu nội dung nhìn thấy trên màn hình. Mỗi ca có phiên mới. Máy chủ nạp model của lượt train 04/12, lưu phiên vào SQLite tạm và tắt gọi AI ra ngoài. Kết quả ghi hash của model, mã web và báo cáo train, bản ghi nguồn, dữ kiện kỳ vọng, phản hồi và ảnh.

| Tập đưa vào web | Cách lấy và đối chiếu | Bản ghi / lượt gửi |
|---|---|---:|
| DDXPlus test | Lấy bằng seed 42 từ mẫu test của ma trận. Có 5 hàng mỗi nhãn cúm, viêm phế quản, GERD, viêm họng do virus, 5 hàng ngoài bốn nhãn và 1 hàng có mẫu cảnh báo. Dùng các dấu hiệu dương ánh xạ sang tiếng Việt. Một hàng chia dữ kiện thành hai lượt. | 26 / 27 |
| Early Diabetes | 9 Positive và 9 Negative, mỗi hàng lấy từ nhóm đặc trưng khác nhau. Nhập tuổi, giới và bảy dấu hiệu đã ánh xạ với trạng thái có/không theo CSV. `row_id` tính theo số dòng tệp, gồm dòng tiêu đề. | 18 / 18 |
| Acute | 3 hàng mỗi tổ hợp nhãn, khác nhóm đặc trưng. Nhập nhiệt độ nguồn và ba dấu hiệu có/không đã ánh xạ. Đối chiếu ba dấu hiệu qua parser, nhiệt độ được gửi trong văn bản. | 12 / 12 |

**Kết quả.** 56/56 ca hoàn thành trả lời HTTP và hiển thị. Các trường dự kiến được nhận đúng ở 56/56 ca. Hai hàng DDXPlus `test:96746` và `test:10849` có thêm mã ho khi nhập “ho ra máu”. Nếu so tập mã đúng tuyệt đối với ánh xạ thì đạt 54/56. Tám ca DDXPlus có mẫu cảnh báo đều đi qua nhánh an toàn và ẩn kết quả bệnh. Năm ca được web gắn đối chứng từ model DDXPlus, gồm ba ca cúm, hai ca GERD và đều khớp nhãn nguồn. Các ca còn lại đi qua nhánh cảnh báo, đối chiếu theo tri thức hoặc hỏi thêm. Tỷ lệ khớp 5/5 chỉ áp dụng cho những ca có đối chứng model trong mẫu Chrome.

**Quản lý phiên và hiển thị.** Dòng DDXPlus `test:4428` qua hai lượt. Web giữ cả hai lượt sau khi tải lại, thu gọn và mở bảng bên, tải đúng tóm tắt rồi làm mới phiên. Khi rà ảnh, hiệu ứng xuất hiện làm thẻ triệu chứng và kết quả còn mờ ở khung hình đầu. Đã tắt hiệu ứng này khi Chrome bật chế độ giảm chuyển động và chạy lại các ca với kiểm tra thẻ nhìn thấy. 26 kiểm thử phần mềm sẵn có đạt 26/26. Hồi quy tiếng Việt sẵn có đạt 160/160 câu nội bộ. [Log Chrome](../artifacts/bao-ve-20261204/chrome.log) · [Kết quả từng ca](../artifacts/bao-ve-20261204/chrome-results.json) · [Unittest](../artifacts/bao-ve-20261204/unittest.log) · [Hồi quy tiếng Việt](../artifacts/bao-ve-20261204/nlp-regression.json)

## 5. Nguồn và thí nghiệm mở rộng

| Hạng mục | Dữ liệu và mục tiêu | Kết quả của lượt 04/12 |
|---|---|---|
| VietMed-NER | Dùng cột từ và nhãn BIO, bỏ dữ liệu âm thanh khi đọc. Tập giữ lại 4.616 / 1.152 / 3.496 câu. Fit Linear SVM hai cấu hình để nhận diện cụm từ y tế. [Tệp nguồn](https://huggingface.co/datasets/leduckhai/VietMed-NER/tree/main/data) | C = 0,25. Test span micro-F1 0,4917, mốc tra từ 0,2351. |
| MedQuAD và LiveQA 2017 | Fit TF-IDF theo từ hoặc ký tự trên 1.935 đáp án và xếp hạng trong tập ứng viên đã được chấm của mỗi truy vấn. [Tải MedQuAD](https://github.com/abachaa/MedQuAD/archive/refs/heads/master.zip) · [Tệp truy vấn LiveQA](https://github.com/abachaa/LiveQA_MedicalTask_TREC2017/tree/master/TestDataset) | 78 truy vấn có đáp án phù hợp được chấm. nDCG@5 từ 0,6005 và ký tự 0,6056. Demo có liên kết MedlinePlus cho bốn chủ đề đã đối chiếu. |
| ViBioMIR | Kiểm kê tập truy vấn và danh mục URL. [Tệp nguồn](https://huggingface.co/datasets/AIGuruTinix/ViBioMIR/tree/main) | 1.200 truy vấn và 1.220.598 URL. 93/1.200 truy vấn khớp từ khóa chủ đề, tương đương 7,75%. Hai tệp hiện có chưa chứa nhãn liên quan để tính Recall@k. |
| Trạng thái triệu chứng | Hai mô hình Logistic Regression và MLP đã lưu từ 120 mẫu nội bộ, chia 80/20/20. | Rà lại báo cáo của mô hình đã lưu cho thấy Accuracy 20/20 và 18/20 ở 20 mẫu test. |

Ba bộ chính dùng chung giao thức phân loại bệnh hoặc nguy cơ riêng theo từng nhãn nguồn. Bảng mở rộng ghi các phép đo nhận diện, truy xuất và hồi quy ngôn ngữ. [Báo cáo mở rộng](../artifacts/bao-ve-20261204/extensions/extensions.json) · [Nguồn tải đầy đủ](TAI_DU_LIEU_VA_TU_TRAIN.md) · [Mô hình trạng thái](../artifacts/bao-ve-20261204/assertion-results.json)

## 6. Trình bày trong buổi bảo vệ

1. **Mở bài.** Y-AI tiếp nhận triệu chứng bằng tiếng Việt, giữ phiên và đối chiếu thông tin có nguồn. Nêu ngay yêu cầu 3 bộ riêng và 7 mô hình mỗi bộ. Bảng 21 hàng là bằng chứng thực nghiệm.
2. **Dữ liệu.** Mở ba trang tác giả và bảng hash. Nêu rõ DDXPlus là mô phỏng, Acute là thiết kế chuyên gia, Early Diabetes là bảng hỏi bệnh nhân. Giải thích tuổi, nhãn, cách chia và nhóm trùng bằng một hàng nguồn.
3. **Huấn luyện.** Mở `train.log`, `experiments.csv` và ba file mô hình đã chọn. Giải thích fit là học tham số theo dữ liệu riêng của mỗi bộ. Giải thích lựa chọn theo validation và vì sao Random Forest có F1 ngoài fold cao hơn ExtraTrees ở Early Diabetes.
4. **Demo.** Mở Chrome và dùng dòng test DDXPlus `test:114141` hoặc ca hai lượt `test:4428`. Mở bảng dữ kiện, chỉ đường dẫn DDXPlus khi model đồng thuận, tải lại trang và tải tóm tắt. Sau đó dùng ca cảnh báo `test:38997` ở một phiên mới.
5. **Giới hạn.** Cho thấy Macro-F1 DDXPlus giảm từ 0,9953 xuống 0,3199 khi chỉ còn ba triệu chứng. Nêu độ bao phủ 175/4.656 của cổng offline và 5 lượt có đối chứng trong mẫu Chrome. Kết quả hiện thuộc phạm vi đồ án học thuật, với bộ DDXPlus cùng nguồn mô phỏng và UCI quy mô nhỏ. Đánh giá lâm sàng trên người bệnh Việt Nam nằm ngoài dữ liệu thực nghiệm hiện có.

### Ca trình diễn có thể truy ngược

| Dòng gốc | Câu nhập đã chạy trên Chrome | Màn hình ghi nhận |
|---|---|---|
| DDXPlus `test:114141` | Tôi bị ớn lạnh. Tôi bị ho. Tôi bị đau đầu. Tôi bị đau cơ. Tôi bị sổ mũi. Tôi bị đổ mồ hôi. | Đối chiếu cúm, có nguồn DDXPlus. [Ảnh Chrome](../artifacts/bao-ve-20261204/chrome/ddxplus-mo-hinh.png) |
| DDXPlus `test:4428` | Lượt 1 nói ớn lạnh và ho. Lượt 2 bổ sung sốt, đau đầu, đau cơ, sổ mũi, đau họng và đổ mồ hôi từ cùng hàng nguồn. | Kết hợp hai lượt, đối chứng cúm và tải được tóm tắt. [Ảnh Chrome](../artifacts/bao-ve-20261204/chrome/ddxplus-hai-luot.png) |
| DDXPlus `test:38997` | Tôi bị đau ngực. Tôi bị ho. Tôi bị sốt. Tôi bị khó thở. Tôi bị đau họng. | Nhánh cảnh báo chạy trước xếp hạng dù nhãn nguồn là Bronchitis. [Ảnh Chrome](../artifacts/bao-ve-20261204/chrome/ddxplus-canh-bao.png) |
| UCI Diabetes dòng 390 và Acute dòng 15 | Mở nguyên câu tiếng Việt từ biên bản. Trỏ về cột gốc và nhãn nguồn. | Hiển thị dữ kiện khai có/không. Điểm của hai bài toán UCI nằm trong bảng offline. [Diabetes](../artifacts/bao-ve-20261204/chrome/early_diabetes.png) · [Acute](../artifacts/bao-ve-20261204/chrome/acute_inflammations.png) |

## 7. Chạy lại và chuẩn bị tệp nộp

Mở `start.cmd` hoặc chạy app từ thư mục dự án. Dùng PowerShell sau khi cài Python 3.14, thu xếp dữ liệu và tạo `.venv` theo README.

```powershell
.\.venv\Scripts\python.exe -B train.py --check-setup
.\.venv\Scripts\python.exe -B -u train.py --train-diagnosis --output-dir artifacts\tai-lap

$env:CHAT_PROVIDER = 'disabled'
$env:ALLOW_CLOUD_CHAT = 'false'
$env:DIAGNOSIS_MODEL = 'auto'
.\.venv\Scripts\python.exe -B app.py
```

Mở [Y-AI](http://127.0.0.1:10000). Lệnh train dùng `--output-dir` để lưu một lượt riêng. App mở trực tiếp đọc `artifacts/ddxplus_best.joblib`. Gói bảo vệ bố trí đúng tệp model đã chạy Chrome ở vị trí này. Lệnh `--train-all` chạy thêm phần mở rộng khi đủ các file Parquet, MedQuAD và LiveQA.

Muốn chạy lại Chrome, dùng Node.js và Playwright đã cài. Nếu Playwright nằm ngoài project, đặt `YAI_PLAYWRIGHT_PATH` là đường dẫn tuyệt đối tới thư mục gói. Chrome mặc định lấy từ cài đặt Windows. Có thể chỉ rõ `YAI_CHROME_PATH` nếu máy đặt `chrome.exe` ở vị trí khác.

```powershell
npm install --prefix .run-tmp\chrome-deps playwright@1.62.1
$env:YAI_PLAYWRIGHT_PATH = (Resolve-Path .run-tmp\chrome-deps\node_modules\playwright).Path
node scripts/check_chrome.mjs artifacts\bao-ve-20261204
```

Script tự mở Flask ở một cổng loopback riêng, chọn lại các hàng nguồn theo seed, ghi log và ảnh, rồi đóng máy chủ. Chạy với thư mục kết quả của một lượt sao chép nếu cần lưu biên bản Chrome cũ theo nguyên trạng. [Script Playwright](../scripts/check_chrome.mjs) · [Cách lấy bản ghi gốc](../scripts/chrome_source_cases.py)

| Tệp để mở khi được hỏi | Chứng minh |
|---|---|
| `artifacts/bao-ve-20261204/train.log`, `experiments.csv`, `experiments.json` | Thời gian và môi trường, mỗi tổ hợp riêng, cấu hình, kết quả, nhầm lẫn, phiên bản và hash. |
| `source-verification.json`, `official-loader-check.json`, `data/datasets.json` | Nơi tải, bản sao thật đã dùng và kết quả đối chiếu bản chính thức. |
| `ddxplus_best.joblib`, `early_diabetes_best.joblib`, `acute_inflammations_best.joblib` | Ba pipeline đã fit và được chọn. |
| `chrome-results.json`, `chrome-server.log`, `chrome/*.png` | Chrome thật, hành trình qua localhost, phản hồi theo từng dòng nguồn và ảnh. |
| `diagnosis_sparse_matrix.json`, `ddxplus-overlap-sensitivity.json`, `extensions/extensions.json` | Đối chứng khi ít dấu hiệu, phân tích trùng biểu diễn và kết quả mở rộng. |
| `SHA256SUMS.txt` trong gói bàn giao | Dấu vân tay SHA-256 của mã nguồn, ba bộ dữ liệu và các tệp minh chứng trong ZIP. |

**Tình trạng hồ sơ nộp.** Bản PDF tháng 10 trong `docs/` thuộc giai đoạn kiểm kê trước ma trận 21 tổ hợp. Báo cáo này và bộ minh chứng 04/12 là nội dung cập nhật cho buổi bảo vệ. Kế hoạch 112 của trường ghi quyển báo cáo khoảng 30–50 trang theo Quyết định 309, với lịch nộp và báo cáo dự kiến 04–10/01/2027. Lịch riêng của lớp cần theo thông báo của giảng viên. [Kế hoạch Đồ án 2](112_Ke%20Hoach_Do%20An%202_CNTT_Khoa%202023_HK1_2627.pdf) · [Quy cách trình bày](Quy%E1%BA%BFt%20%C4%91%E1%BB%8Bnh%20tr%C3%ACnh%20b%C3%A0y%20kh%C3%B3a%20lu%E1%BA%ADn%2C%20%C4%91%E1%BB%93%20%C3%A1n%20t%E1%BB%91t%20nghi%E1%BB%87p.pdf)
