# Y-AI — kế hoạch phương án C

Cập nhật ngày 10/11/2026. Đã hoàn thành 21 tổ hợp và tích hợp model vào chat tiếng Việt. Phần trình bày hiện dùng tên đề tài **Xây dựng hệ thống AI hỗ trợ chẩn đoán y khoa**.

## 1. Đích cần đạt

Giữ chat tiếng Việt làm demo chính. Người dùng kể tự nhiên, bổ sung hoặc sửa thông tin; hệ thống ghi nhận triệu chứng, hỏi một chi tiết cần thiết, rồi đưa ra các khả năng cần xem xét cùng giới hạn và nguồn tham khảo. Người dùng không phải chọn thuật toán.

Phần nghiên cứu phải có dữ liệu, mô hình được huấn luyện, so sánh công bằng và kết quả có thể chạy lại. Yêu cầu của giảng viên Đặng Mạnh Huy: **ít nhất 3 bộ dữ liệu, train ít nhất 5 mô hình, có ứng dụng demo**. Trong phản hồi lúc 21:09 ở ảnh mới, thầy xác nhận: “3 bộ sử dụng riêng không gộp lại, và dùng 5 mô hình lên cả 3 bộ dữ liệu”. Vì vậy, **ma trận tối thiểu 3 × 5 = 15 tổ hợp huấn luyện và đánh giá là yêu cầu bắt buộc**.

### Ma trận thí nghiệm bắt buộc

Ma trận đã hoàn thành trên ba nguồn được kiểm tra. UCI Early Stage Diabetes thay NLICE vì điều kiện sử dụng dữ liệu NLICE chưa được xác minh.

| Họ mô hình | DDXPlus English v2 | UCI Early Stage Diabetes | UCI Acute Inflammations |
|---|---|---|---|
| Logistic Regression | Đã đánh giá | Đã đánh giá | Đã đánh giá |
| Bernoulli Naive Bayes | Đã đánh giá | Đã đánh giá | Đã đánh giá |
| Linear SVM | Đã đánh giá | Đã đánh giá | Đã đánh giá |
| Random Forest | Đã đánh giá | Đã đánh giá | Đã đánh giá |
| MLP | Đã đánh giá | Đã đánh giá | Đã đánh giá |
| ExtraTrees | Đã đánh giá | Đã đánh giá | Đã đánh giá |
| Decision Tree | Đã đánh giá | Đã đánh giá | Đã đánh giá |

Mỗi ô tạo model mới, học bộ mã hóa và chuẩn hóa từ phần train của đúng bộ đó, chọn tham số bằng validation và chấm trên phần kiểm tra riêng. Các ca, nhãn, bộ chia và tham số đã học của ba nguồn được giữ riêng. Bảy mô hình trong cùng một bộ dùng cùng các ca và quy trình đánh giá.

Mỗi tổ hợp có thể cần nhiều lượt fit khi chọn tham số hoặc kiểm tra chéo. Với UCI, việc xử lý hai nhãn thuộc cùng một tổ hợp họ mô hình–bộ dữ liệu. Không dùng các fold, lần chạy seed hoặc đầu ra nhị phân để thay cho việc chạy đủ năm họ trên mỗi bộ.

Theo kế hoạch 112 đang lưu trong docs: thực hiện đến 03/01/2027; nộp/báo cáo 04–10/01/2027; báo cáo khoảng 30–50 trang, báo cáo tiến độ hằng tuần và gặp GVHD ít nhất 4 lần. Chưa có rubric chi tiết cho mức 10 điểm. Không thể bảo đảm điểm số bằng số model hoặc giao diện.

## 2. Trạng thái triển khai

- Đã kiểm tra ba nguồn, ghi phiên bản và SHA-256. Hai ZIP DDXPlus do Phú cung cấp có năm tệp thành phần giống nhau từng byte. Thực nghiệm sử dụng một ZIP có tên `ddxplus-v2.zip`.
- Đã chạy đủ 21 tổ hợp trên CPU. Bảng tổng hợp và báo cáo chi tiết nằm ở `artifacts/experiments.csv` và `artifacts/experiments.json`.
- Đã huấn luyện bộ nhận diện VietMed-NER, so sánh hai chỉ mục MedQuAD và kiểm kê ViBioMIR. Các phép đo riêng nằm ở `artifacts/extensions/extensions.json`. Chat bổ sung liên kết MedlinePlus ở bốn chủ đề được đối chiếu. [Kết quả mở rộng](Bao_cao_Do_an_2_Y_AI.md#410-kết-quả-mở-rộng-phương-án-c)
- Chat đã nạp model Bernoulli Naive Bayes của DDXPlus. Ba nhóm đã qua điều kiện hiển thị là cúm, viêm phế quản và trào ngược dạ dày thực quản.
- Đã chạy 26 kiểm thử phần mềm và đạt 160/160 câu hồi quy tiếng Việt. Qua Flask test client, 138 kịch bản đạt 329/329 lượt ở cả hai chế độ mô hình phân loại. Các ca kiểm thử bao gồm tự báo bệnh, xét nghiệm, đính chính, lời kể về người khác và tình huống cần ưu tiên khám. Đây là dữ liệu biên soạn để kiểm tra hành vi phần mềm. [Có mô hình](../artifacts/dialogue-context-auto.json) · [Tắt mô hình](../artifacts/dialogue-context-local.json)
- Mục 4.9 của báo cáo Markdown chứa kết quả thực nghiệm ngày 07/11/2026. Bản PDF và DOCX cũ lưu nội dung của giai đoạn trước.

## 3. Ba nguồn dữ liệu sử dụng

| Nguồn | Vai trò | Dữ liệu thực nghiệm |
|---|---|---|
| [DDXPlus English v2](https://doi.org/10.6084/m9.figshare.22687585.v2) | Mô phỏng bệnh từ triệu chứng và tiền sử, nguồn chính cho demo | 18.770 train, 4.661 validation, 4.656 test. Có 47 nhãn sau lọc ca trưởng thành và lấy mẫu. |
| [UCI Early Stage Diabetes Risk Prediction](https://doi.org/10.24432/C5VG8H) | Đối chứng trên dữ liệu bảng hỏi về dấu hiệu tiểu đường | 520 dòng thuộc 251 nhóm đặc trưng, nhãn nhị phân. |
| [UCI Acute Inflammations](https://doi.org/10.24432/C5V59S) | Đối chứng tiết niệu trên ca do chuyên gia tạo | 120 dòng thuộc 99 nhóm đặc trưng, giữ hai nhãn nhị phân. |

Ba nguồn dùng riêng với giấy phép CC BY 4.0. Danh mục phiên bản, bản sao và mã kiểm tra nằm trong `data/datasets.json`. Cách chia giữ nhóm trùng cùng phần dữ liệu. Hai bộ UCI dùng kiểm tra chéo theo nhóm. DDXPlus giữ cách chia train, validation, test chính thức.

ViMedical_Disease được xem xét trong giai đoạn chọn nguồn. Phương án hiện tại chuẩn hóa triệu chứng bằng bảng ánh xạ và đánh giá riêng tiếng Việt. Các bản chuyển ngữ được giữ theo ca gốc và không tính thành nguồn dữ liệu bổ sung.

## 4. “Train mô hình” nghĩa là gì?

Một ca có **đầu vào** là triệu chứng/đặc điểm đã biết và **đáp án** là nhãn bệnh của nguồn. Khi train, chương trình xem nhiều ca để học quan hệ giữa đầu vào và đáp án. Sau đó lưu những tham số đã học thành file model. Khi demo, model đọc dữ kiện mới và xếp hạng khả năng; không huấn luyện lại sau mỗi câu chat.

Ví dụ minh họa cách ghi dữ kiện: “Tui nhức đầu từ bữa hôm qua, hơi mắc ói mà không có sốt”. Hệ thống cần ghi được đau đầu: có; buồn nôn: có; sốt: không; khởi phát: hôm qua. Ví dụ này chưa đủ để gán một bệnh. Tuổi, thời gian hoặc mức độ chỉ đưa vào model nếu nguồn có trường tương ứng và parser nhận được đúng; không tự sáng tạo đặc trưng mà model chưa học.

Chia dữ liệu giống việc học và thi:

1. **Tập học (train):** cho model học từ ví dụ có đáp án.
2. **Tập phát triển (validation):** thử cách cài đặt và chọn model tốt hơn, chưa dùng đề thi cuối.
3. **Tập kiểm tra (test):** chấm một lần khi đã chốt phương pháp; không xem đáp án để sửa model rồi báo cùng điểm đó.

Bảy họ mô hình đã chạy.

| Mô hình | Cách hiểu đơn giản |
|---|---|
| Logistic Regression | Học mức đóng góp của từng đặc điểm vào từng bệnh; làm mốc đối chiếu dễ giải thích. |
| Bernoulli Naive Bayes | Học mẫu xuất hiện/không xuất hiện của các dấu hiệu. Đầu vào cần mã hóa phù hợp. |
| Linear SVM | Học ranh giới phân biệt các nhóm bệnh. Điểm xếp hạng không mặc định là xác suất. |
| Random Forest | Kết hợp nhiều cây quyết định cùng học từ dữ liệu. |
| MLP | Mạng nơ-ron nhỏ với hai tầng ẩn, học tổ hợp dấu hiệu. |
| ExtraTrees | Kết hợp nhiều cây với ngưỡng chia ngẫu nhiên. |
| Decision Tree | Một cây quyết định chia các ca theo từng dấu hiệu. |

Chạy lần lượt trên CPU trước, giới hạn mẫu và bộ nhớ theo thực tế; chưa cần mua GPU. Dữ liệu lớn đọc theo lô, lưu mẫu phân tầng có seed và tiêu chí trước khi xem test. Bảy mô hình này học cùng mục tiêu trên cùng phần dữ liệu của từng nguồn. Với UCI, mỗi họ xử lý hai đầu ra nhị phân và báo cáo riêng từng nhãn cùng mức khớp cả hai.

Gemini/LM Studio giúp hiểu lời kể hoặc diễn đạt phản hồi. Chúng không thay cho năm model tự huấn luyện; tải Gemma hoặc gọi API không được tính là đã train. ChatGPT Plus và OpenAI API là hai cách truy cập riêng; không cần có OpenAI API để hoàn thành phương án này.

## 5. Chuyển sang tiếng Việt và cách nói miền Tây

Phần dự đoán dùng **mã khái niệm**, vì vậy không cần gửi hàng triệu ca lên API để dịch. Trước hết lập bảng đối chiếu khái niệm của nguồn với tên tiếng Việt, rồi thêm cách người Việt có thể kể. Bản ghi gốc, mã nguồn và nhãn vẫn được giữ để kiểm tra ngược.

Ví dụ cách diễn đạt cần thử: “buồn nôn”/“mắc ói”, “đau đầu”/“nhức đầu”, câu có “tui”, “bữa nay”, “hồi tối”. Không mặc định mọi người miền Tây đều nói như nhau. Các cách kể mơ hồ như “xây xẩm”, “đau bụng dưới”, “nóng trong người” cần hỏi thêm khi có thể hiểu nhiều nghĩa; không tự coi cảm giác nóng là sốt đã đo.

Mỗi bản chuyển ngữ phải giữ đúng: có/không/đã hết/chưa rõ; vị trí và bên đau; thời gian; mức độ; người đang có triệu chứng. Không nhét tên bệnh vào câu đầu vào nếu nguồn chỉ cho triệu chứng.

**Chia theo ca gốc trước khi tạo câu tiếng Việt.** Mọi câu tiếng Anh, bản dịch, biến thể miền Tây và hội thoại nhiều lượt của cùng ca ở cùng một phần dữ liệu. Ba bản ngôn ngữ vẫn là một bộ dữ liệu.

Đã chuẩn bị 160 câu thuộc 40 nhóm diễn đạt và chạy kiểm thử hồi quy cho trạng thái triệu chứng. Bộ câu ghi rõ nguồn biên soạn nội bộ. Kết quả dành cho phần hiểu lời kể.

## 6. Kết quả theo các bước đã duyệt

| Bước | Kết quả kiểm tra |
|---|---|
| 1. Chốt dữ liệu | Ba nguồn, phiên bản, giấy phép và mã SHA-256 đã ghi trong danh mục. |
| 2. Chuẩn hóa | Giữ nhãn, dữ kiện và cách chia riêng. Mã hóa nhiệt độ và tuổi theo ngưỡng thứ bậc. Bảng tiếng Việt ánh xạ 46 mã hoặc giá trị sang 27 khái niệm. |
| 3. Kiểm tra luồng | Đã đọc nguồn, xác minh dữ liệu, fit, lưu và nạp model qua lệnh chạy dự án. |
| 4. Huấn luyện | Đủ 21 tổ hợp. Mỗi tổ hợp thử hai cấu hình tham số và chọn theo Macro-F1 validation. |
| 5. Đánh giá | Ba bảng kết quả, mốc dự đoán lớp phổ biến, ma trận nhầm lẫn và ví dụ sai. Hai bộ UCI dùng dự đoán ngoài fold. |
| 6. Kiểm tra dữ kiện ít | DDXPlus có phép thử giới hạn tối đa ba triệu chứng, phép thử toàn bộ triệu chứng đã ánh xạ và đánh giá điều kiện hiển thị riêng. |
| 7. Tích hợp | API chat dùng Bernoulli Naive Bayes đã lưu và cập nhật nhận định sau khi sửa dữ kiện. |
| 8. Bàn giao | README, báo cáo Markdown và kịch bản bảo vệ đã cập nhật. Kiểm thử từ trình duyệt trên máy sử dụng thực hiện theo hướng dẫn chạy web. |

Số liệu từng mô hình và cách diễn giải nằm trong [báo cáo Đồ án 2](Bao_cao_Do_an_2_Y_AI.md#49-kết-quả-thực-nghiệm-phương-án-c). Báo cáo nêu riêng giới hạn của mỗi nguồn và mẫu số của các phép thử.

## 7. Cấu trúc triển khai

Giữ Flask, giao diện web, quản lý phiên và các đường dẫn đang dùng. `diagnosis_data.py` đọc và kiểm tra ba nguồn. `diagnosis_training.py` chạy thực nghiệm và lưu kết quả. `diagnosis.py` nạp model DDXPlus vào chat. `train.py` là đầu mối chạy từ terminal. Thư mục `data/raw/` chứa nguồn gốc. `artifacts/` chứa báo cáo và model đã huấn luyện.

## 8. Chạy và trình diễn

Hướng dẫn tải tài nguyên, tự chạy bằng PowerShell và mở bằng chứng huấn luyện nằm trong [TAI_DU_LIEU_VA_TU_TRAIN.md](TAI_DU_LIEU_VA_TU_TRAIN.md).

Chạy từ thư mục dự án.

```powershell
.\.venv\Scripts\python.exe -B train.py --check-setup
.\.venv\Scripts\python.exe -B train.py --train-diagnosis
.\.venv\Scripts\python.exe -B train.py --evaluate-vi
.\.venv\Scripts\python.exe -B -m unittest test_app
```

Lệnh `--train-diagnosis` tái lập cả 21 tổ hợp. Lệnh `--train-all` chạy thêm phần nhận diện và truy xuất. Có thể mở `start.cmd` để sử dụng ngay model đã lưu. [Y-AI](http://127.0.0.1:10000) · [Kịch bản bảo vệ](BAO_VE_DNC.md)

## 9. Kết quả vòng cải thiện hội thoại ngày 08/11/2026

Đã lưu mốc có mã nguồn, cấu hình, mô hình và kết quả 18 tổ hợp ở `artifacts/baseline-20261108-200350.zip`. Manifest trong ZIP ghi Git HEAD, phiên bản môi trường và SHA-256. Bản lưu dùng để đối chiếu và khôi phục cục bộ.

### Nhận diện và làm rõ lời kể

Đã bổ sung cách hiểu các cụm “hong có sốt”, “lợm giọng”, “ho dứt rồi”, “mấy bữa rày”, “ho có đàm” và các câu hỏi như “giờ tui tính sao”. Mô hình ngôn ngữ có thể gợi ý một mã triệu chứng từ lời kể. Khi bộ phân tích cục bộ chưa xác nhận mã đó, chat hỏi lại và chờ câu trả lời của người dùng trước khi đưa dữ kiện vào xếp hạng. Luồng cảnh báo xác định từ dữ kiện rõ ràng chạy trước khi gọi mô hình ngôn ngữ.

Bộ `data/dialogue_cases.json` gồm 24 tình huống tự biên soạn, chia 12 tình huống phát triển và 12 tình huống chấm sau khi sửa nhóm phát triển. Chạy cả hai bản qua API Flask, tắt dịch vụ AI bên ngoài để so sánh cùng điều kiện.

| Phép đo | Bản mốc | Sau chỉnh sửa từ nhóm phát triển |
|---|---:|---:|
| Lượt đạt trong nhóm phát triển | 12/17 | 17/17 |
| Lượt đạt trong nhóm chấm | 8/16 | 14/16 |
| Lượt đạt cách nói miền Tây trong nhóm chấm | 2/8 | 7/8 |

Hai lỗi còn lại là bỏ sót “rát cổ họng” và gán “chưa biết có sốt không” thành phủ định. Sau khi sửa hai lỗi này, chạy lại nhóm chấm dưới dạng kiểm thử hồi quy đạt 16/16. Lượt chấm trước khi rà lỗi được lưu riêng. Kết quả phản ánh hành vi mong đợi trên tình huống do dự án biên soạn.

### Đối chiếu khi người dùng kể ít triệu chứng

Lấy 4.600 ca từ phần test chính thức của DDXPlus sau khi loại mã ca và nhóm dữ kiện đã có trong ba tập của lượt trước. 4.146 ca có ít nhất một triệu chứng ánh xạ. Chọn tham số Logistic Regression và ngưỡng hiển thị trên hai phần của validation trước khi lấy mẫu test mới. So sánh bốn cách hiển thị gồm mô hình hiện tại, Logistic Regression, Logistic Regression đồng thuận với Naive Bayes và Logistic Regression được luật tri thức đối chiếu.

| Phép đo với tối đa ba triệu chứng | Bernoulli Naive Bayes | Logistic Regression | Logistic Regression và Naive Bayes | Logistic Regression và luật |
|---|---:|---:|---:|---:|
| Macro-F1 xếp hạng trên 4.146 ca có ánh xạ | 0,3279 | 0,5656 | — | — |
| Số nhận định đúng trên số nhận định hiển thị | 98/100 | 108/115 | 108/115 | 86/93 |

Giữ Bernoulli Naive Bayes cho demo vì ưu tiên tỷ lệ đúng của nhận định hiển thị trong phạm vi ba nhãn. Bảng mô tả kết quả trên ca mô phỏng. Các luật và mô hình chia sẻ đầu vào triệu chứng, vì vậy đồng thuận được đo như một quy tắc hiển thị. [Số liệu đối chứng](../artifacts/diagnosis_dialogue_study.json)

```powershell
.\.venv\Scripts\python.exe -B -m scripts.compare_diagnosis
.\.venv\Scripts\python.exe -B -m scripts.evaluate_dialogue --split evaluation
```

Đã chạy lại 22 kiểm thử phần mềm và 160 câu hồi quy. Kiểm tra socket từ môi trường tự động gặp `WinError 10013` cả với cổng 10000 và cổng do hệ điều hành chọn. Cần mở `start.cmd` trực tiếp trên máy bảo vệ để xác nhận trình duyệt và chụp minh chứng. [Kịch bản trình diễn](BAO_VE_DNC.md)

## 10. Đối chứng bảy mô hình trên đầu vào hội thoại ít dữ kiện

Dùng cấu hình đã chọn trong ma trận 3 × 7 để fit lại bảy mô hình DDXPlus. Ngưỡng ứng viên được chọn trên validation với tối đa ba triệu chứng ánh xạ, sau đó đo trên 4.600 ca test khác mẫu test của ma trận. Trong số này, 4.146 ca có dấu hiệu ánh xạ dùng để tính Macro-F1 xếp hạng. Logistic Regression đạt 0,5648 và Bernoulli Naive Bayes đạt 0,3279 ở phép đo này. Với ngưỡng của từng ứng viên, Logistic Regression đúng 70 trên 70 ca hiển thị và ExtraTrees đúng 81 trên 81. Chính sách Bernoulli Naive Bayes đang dùng đúng 98 trên 100 ca hiển thị, với ba nhãn có nhận định. Kết quả thuộc ca mô phỏng và số ca hiển thị phụ thuộc vào ngưỡng. Demo tiếp tục dùng mô hình này để đối chiếu kết quả có căn cứ.

```powershell
.\.venv\Scripts\python.exe -B -m scripts.compare_diagnosis --matrix
```

Chat xử lý lời xác nhận, câu hỏi lý do và câu nói chưa rõ theo dữ kiện của phiên. Câu “đỡ chút rồi” không làm hệ thống tự chuyển một triệu chứng sang đã hết. [Kết quả bảy mô hình](../artifacts/diagnosis_sparse_matrix.json)

