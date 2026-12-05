# Y-AI — Hội thoại nhập vai người bệnh trên Chrome

**05/12/2026, giờ Việt Nam.** Bản đã kiểm thử chạy Flask tại [localhost:10005](http://localhost:10005/). Cấu hình mặc định xử lý tại máy bằng NLP, ML, luật và cơ sở tri thức. `CHAT_PROVIDER=disabled` tắt kết nối đến nhà cung cấp mô hình ngôn ngữ, còn mô hình DDXPlus chạy dưới `DIAGNOSIS_MODEL=auto`. [Trạng thái Flask](../artifacts/hoi-thoai-nhap-vai-20261205/flask-offline-status.json)

## AI lai, ML và MLP trong đề tài

| Khái niệm | Cách hiểu trong Y-AI |
|---|---|
| **AI lai** | Ứng dụng phối hợp nhiều cách xử lý. NLP hiểu câu kể. Phiên hội thoại nhớ người dùng đã nói gì. Luật ưu tiên dấu hiệu cần chú ý. Mô hình đã học và cơ sở tri thức hỗ trợ đối chiếu khi có đủ dữ kiện. |
| **ML — Machine Learning** | Máy học mối liên hệ từ các dòng dữ liệu có nhãn. Bernoulli Naive Bayes học những dấu hiệu thường đi cùng từng nhãn trong DDXPlus. Logistic Regression kết hợp TF-IDF hỗ trợ phân biệt đang có, không có, đã hết và chưa rõ ở các dấu hiệu đã nhận ra. |
| **MLP — Multilayer Perceptron** | Một kiểu mạng nơ-ron thuộc ML. Đầu vào là các đặc trưng đã mã hóa, các tầng ẩn học cách kết hợp chúng và tầng ra cho kết quả phân loại. MLP hai tầng ẩn được huấn luyện và so sánh trên cả ba bộ dữ liệu của đồ án. |

Luồng minh họa từ một câu như “mờ mắt là không có” đến kết quả trên web. NLP ghi đúng trạng thái phủ định → phiên lưu dấu hiệu → luật và mô hình chỉ dùng các dấu hiệu phù hợp với trạng thái đã ghi. [Mã NLP](../nlp.py) · [Mã mô hình trạng thái](../assertion_model.py) · [Scikit-learn về MLP](https://scikit-learn.org/stable/modules/neural_networks_supervised.html) · [Scikit-learn về Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html)

## Phương án mặc định

Flask dùng từ điển tiếng Việt và cách nói miền Tây sẵn có để nhận dấu hiệu. Khi câu có một dấu hiệu phù hợp nhưng diễn đạt chưa rõ, web hỏi một câu xác nhận rồi dùng câu trả lời của người dùng để ghi dữ kiện. Các câu ngoài lề đi qua xử lý hội thoại cục bộ và giữ câu hỏi còn chờ. Phương án dùng các thư viện đã có và chạy trên CPU. [Cấu hình chạy](../.env.example) · [Luồng Flask](../app.py)

Cùng ba cách diễn đạt, từng được nhập trên Chrome trong lần thử Qwen cục bộ và được nhập lại trên bản xử lý cục bộ:

| Câu được nhập | Qwen qua LM Studio | NLP cục bộ |
|---|---:|---:|
| “Tôi ho, nuốt nước bọt thấy như dao cắt” | 3.833 ms | 269 ms |
| “Tui nuốt nước miếng mà cổ cứ xót như bị cào nghen.” | 2.834 ms | 89 ms |
| “Tôi thấy trong họng cứ cồm cộm” | 2.220 ms | 74 ms |

Các mốc là thời gian thấy phản hồi của ba lượt trên cùng máy. Cả ba lượt trong bản mới hỏi xác nhận về đau họng trước khi ghi nhận. [Bản ghi qua Qwen](../artifacts/lmstudio-20261204/browser-qwen.json) · [Bản ghi NLP cục bộ](../artifacts/hoi-thoai-nhap-vai-20261205/browser-nlp-local.json)

## Nhập vai người bệnh trên web thật

Đã mở Google Chrome **158.0.8127.108** có cửa sổ, nhập qua ô chat và gửi bằng Enter hoặc nút gửi. Các lời hỏi, ngập ngừng, đính chính và tóm tắt được diễn tập từ sáu dòng nguồn công bố. Mỗi ca dùng phiên trình duyệt riêng. Nhãn nguồn dùng để đối chiếu nguồn gốc ca. [Biên bản trước sửa](../artifacts/hoi-thoai-nhap-vai-20261205/before-confirmed.json) · [Biên bản sau sửa](../artifacts/hoi-thoai-nhap-vai-20261205/after-final.json)

- **6 phiên, 47 lượt gửi.** Cùng 206 điều kiện kiểm tra đạt **175/206 trước sửa** và **206/206 sau sửa**. Có giữ câu hỏi qua câu ngoài lề, hiểu “Có sao hông?”, “Tóm gọn” và lời cảm ơn miền Tây, giữ đúng dữ kiện, hiện đúng cảnh báo và tải tóm tắt.
- **1 phiên liên tục 32 lượt từ dòng 4 của bảng hỏi Sylhet.** Câu “mờ mắt là không có” từng ghi sai dấu hiệu và làm sai tóm tắt về sau. Sau sửa, cả **170/170 điều kiện** đạt. Tải lại ở cuối phiên khôi phục 30 lượt trao đổi gần nhất cùng dữ kiện và tóm tắt của ca. [Biên bản phiên dài](../artifacts/hoi-thoai-nhap-vai-20261205/extended-final.json) · [Ảnh Chrome sau tải lại](../artifacts/hoi-thoai-nhap-vai-20261205/extended-final-sylhet-32-luot.png) · [Tóm tắt tải từ web](../artifacts/hoi-thoai-nhap-vai-20261205/extended-final-tom-tat-sylhet.txt)
- **Cảnh báo đúng chủ thể.** Trong ca DDXPlus `test:2473`, web trước đó coi câu “đọc trên mạng thấy chữ khó thở” là lời khai có khó thở và bật cảnh báo. Sau sửa, web giữ các dấu hiệu đã kể. Trong phiên `test:5595`, với dữ kiện đau ngực, khó thở và đổ mồ hôi được kể như triệu chứng đang có, nhánh cảnh báo vẫn xuất hiện. [Ảnh ca hỏi về dấu hiệu](../artifacts/hoi-thoai-nhap-vai-20261205/after-final-hoi-ve-trao-nguoc.png) · [Ảnh ca có cảnh báo](../artifacts/hoi-thoai-nhap-vai-20261205/after-final-canh-bao-ho-hap.png)
- Hồi quy bổ sung đạt **329/329 lượt trong 138 kịch bản sẵn có trên Chrome** và **38/38 kiểm thử Python**. [Hồi quy Chrome](../artifacts/hoi-thoai-nhap-vai-20261205/dialogue-chrome/semantic-check.json) · [Log Python](../artifacts/hoi-thoai-nhap-vai-20261205/unittest.log)

## Đối chiếu dữ liệu và checkpoint

| Bộ dữ liệu riêng | Các dòng dùng trong hội thoại | Nguồn gốc |
|---|---|---|
| UCI Early Stage Diabetes | Dòng 4 | Trong 520 bảng hỏi người bệnh tại bệnh viện Sylhet. [UCI](https://doi.org/10.24432/C5VG8H) |
| UCI Acute Inflammations | Dòng 15 và 108 | Trong 120 ca do chuyên gia tạo. Hai nhãn viêm bàng quang và viêm thận được giữ riêng. [UCI](https://doi.org/10.24432/C5V59S) |
| DDXPlus English v2 | `test:2473`, `test:26544`, `test:5595` | Dòng của bộ mô phỏng do tác giả phát hành. [Bài báo DDXPlus](https://proceedings.neurips.cc/paper_files/paper/2022/hash/cae73a974390c0edd95ae7aeae09139c-Abstract.html) · [Bản phát hành v2](https://doi.org/10.6084/m9.figshare.22687585.v2) |

Đã chạy lại trình đọc chuẩn hóa, kiểm SHA-256 nguồn, đối chiếu sáu dòng nói trên và đủ **21 bản ghi thực nghiệm đã huấn luyện trên 3 bộ × 7 mô hình**. Hai bộ UCI dùng năm fold theo nhóm dòng trùng đặc trưng. DDXPlus dùng các tập train, validation và test theo nhóm tách rời trong lần huấn luyện. Checkpoint DDXPlus đang chạy và tệp minh chứng có SHA-256 khác nhau, với từ điển đặc trưng, các mảng tham số đã học, danh sách nhãn và ngưỡng hiển thị trùng nhau khi đối chiếu. [Kiểm chứng dữ liệu và checkpoint](../artifacts/hoi-thoai-nhap-vai-20261205/data-model-audit.json) · [Ma trận và log train](BAO_CAO_TIEN_DO_2026-12-04.md)

