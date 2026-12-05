# Y-AI — Kiểm thử mở rộng trên Chrome

**04/12/2026, giờ Việt Nam.** Bản demo hiện chạy bằng Flask tại [localhost cổng 10002](http://localhost:10002/). Cổng này dùng SQLite và cookie phiên riêng. Nhà cung cấp AI qua mạng được tắt, mô hình DDXPlus đã huấn luyện được bật. Lượt chạy tự động dùng Chrome **158.0.8127.108** cài trên Windows, điền ô chat, gửi qua giao diện và đối chiếu phản hồi HTTP với nội dung hiển thị.

## Bản ghi nguồn đưa qua web

| Bộ dữ liệu | Phạm vi đã chạy | HTTP, hiển thị và dữ kiện mong đợi |
|---|---|---:|
| DDXPlus English v2 | 4.192 dòng ánh xạ được sang tiếng Việt trong mẫu đánh giá 4.656 dòng của đề tài. Ca do tác giả mô phỏng. | 4.192/4.192 |
| UCI Early Stage Diabetes Risk Prediction | Toàn bộ 520 dòng bảng hỏi người bệnh tại Sylhet. | 520/520 |
| UCI Acute Inflammations | Toàn bộ 120 dòng ca do chuyên gia xây dựng. | 120/120 |
| **Tổng** | **4.832 bản ghi qua 4.833 lượt gửi** | **4.832/4.832** |

- Phép thử kiểm tra các trường đã ánh xạ sang câu chat, kể cả hiện diện, phủ định, nhiệt độ và dữ kiện hồ sơ được gửi. 464 dòng DDXPlus trong mẫu thiếu triệu chứng có ánh xạ tiếng Việt, nên nằm ngoài phạm vi qua web. Có 135 dòng DDXPlus có dữ kiện ho ra máu và web ghi thêm mã ho ngoài danh sách mã mong đợi của phép thử. [Biên bản theo từng dòng](../artifacts/kiem-thu-toan-dien-20261204/chrome-rong/chrome-results.json) · [Nguồn tải và cấu trúc dữ liệu](BAO_CAO_TIEN_DO_2026-12-04.md)
- Chrome hiển thị nhánh ưu tiên y tế ở cả 1.215 dòng DDXPlus đã được đánh dấu theo luật kiểm thử. Toàn bộ 31 dòng Acute Inflammations có nhiệt độ từ 40,6 °C đi vào nhánh ưu tiên riêng dành cho số đo cao. Trong 110 lượt DDXPlus được hiển thị như đối chứng mô hình, nhóm hiển thị khớp nhãn nguồn ở cả 110 lượt. Mỗi con số đo hành vi của nhánh đã nêu. [Biên bản theo từng dòng](../artifacts/kiem-thu-toan-dien-20261204/chrome-rong/chrome-results.json) · [Nguồn tham chiếu MedlinePlus của nhánh số đo](https://medlineplus.gov/ency/article/003090.htm)
- Phép chạy hàng loạt dùng Chrome headless và một Flask thử riêng trên loopback. Chế độ kiểm thử miễn giới hạn lượt gửi theo IP trên bản sao này. Phép kiểm phục hồi phiên, đóng mở bảng bên, tải tóm tắt và bắt đầu phiên mới đều đạt. [Log chạy hàng loạt](../artifacts/kiem-thu-toan-dien-20261204/chrome-rong/chrome.log) · [Ảnh ca DDXPlus hai lượt](../artifacts/kiem-thu-toan-dien-20261204/chrome-rong/chrome/ddxplus-hai-luot.png)

## Hội thoại và giao diện

- **138/138 kịch bản, 329/329 lượt** đã đạt khi chạy lại trên Chrome có cửa sổ. Có 177 lượt thuộc nhóm cách nói miền Tây. Đây là kịch bản chức năng tiếng Việt có sẵn của dự án. Ở lượt hàng loạt đầu, phép thử mong giao diện giữ tin nhắn của phiên cũ sau lệnh “Bắt đầu lại”. Đã sửa phép thử để so với đúng trạng thái phiên đã xóa và chạy lại toàn bộ 138 kịch bản. [Biên bản lượt Chrome có cửa sổ](../artifacts/kiem-thu-toan-dien-20261204/chrome-hoi-thoai/chrome-results.json) · [Đối chiếu 329 lượt](../artifacts/kiem-thu-toan-dien-20261204/chrome-hoi-thoai/semantic-check.json)
- Hai phiên hội thoại dài 13 và 7 lượt đạt 10/10 điều kiện khi gửi qua Chrome có cửa sổ vào Flask cổng 10002. Khung nhìn di động 390 × 844 trên Chrome máy tính đạt cả 7 kiểm tra. Vùng soạn không tràn ngang, Enter giữ nội dung soạn, nút gửi hoạt động, tải lại khôi phục số đo, bảng bên đóng mở được, tóm tắt tải được và phiên xóa được. [Hai phiên dài](../artifacts/kiem-thu-toan-dien-20261204/hoi-thoai-co-cua-so/after-chrome.json) · [Kết quả khung nhìn di động](../artifacts/kiem-thu-toan-dien-20261204/mobile-check.json) · [Ảnh Chrome](../artifacts/kiem-thu-toan-dien-20261204/chrome-mobile-390.png)
- **32/32 kiểm thử phần mềm** đạt. Bộ kịch bản cũng đạt 329/329 lượt khi gọi trực tiếp Flask ở mỗi chế độ bật và tắt mô hình đối chứng DDXPlus. [Log kiểm thử](../artifacts/kiem-thu-toan-dien-20261204/unittest.log) · [Bật DDXPlus](../artifacts/kiem-thu-toan-dien-20261204/dialogue-ml.json) · [Tắt DDXPlus](../artifacts/kiem-thu-toan-dien-20261204/dialogue-khong-ddxplus.json)

## Lỗi đã sửa và kiểm chứng

1. **Bỏ sót nhiệt độ số.** Dòng 108 của Acute Inflammations ghi 41,1 °C. Trước sửa, hồ sơ để trống số đo. Sau sửa, web ghi số vào phiên và tóm tắt, đọc được cách nói “đo lại 37 độ 2” và ưu tiên khuyến nghị liên hệ cơ sở y tế nếu 41,1 °C là số đo hiện tại. [Trước sửa](../artifacts/kiem-thu-toan-dien-20261204/observed-before.json) · [Sau sửa](../artifacts/kiem-thu-toan-dien-20261204/observed-after.json) · [Nguồn MedlinePlus](https://medlineplus.gov/ency/article/003090.htm)
2. **Nhầm chủ thể ở một lượt có hai người.** Với “má tui mới bị ho, còn tui thì hết ho rồi”, web giữ phần đính chính của người đang chat và cập nhật ho thành “đã hết”. Với người thân, web đối chiếu dấu hiệu theo từng người. Chrome cổng 10002 đã xác nhận hai tình huống. “Má tui nhói ngực, má tui khó thở” kích hoạt cảnh báo cho người được nhắc. “Ba tui nhói ngực, bà tui khó thở” giữ hai dữ kiện ở hai người riêng. Cả hai câu đều giữ hồ sơ cá nhân trống khi chưa có thông tin về bản thân. Phần gom chủ thể theo từng người được hoàn thiện sau lượt chạy hàng loạt. Đối chiếu với mã cuối cho thấy cả 4.833 câu dựng từ nguồn đều đi qua nguyên văn, vì phần này chỉ can thiệp khi câu chứa chủ thể người khác. [Trước và sau sửa](../artifacts/kiem-thu-toan-dien-20261204/observed-after.json) · [Hai lượt tại cổng 10002](../artifacts/kiem-thu-toan-dien-20261204/live-subjects.json) · [Ảnh Chrome](../artifacts/kiem-thu-toan-dien-20261204/chrome-tach-chu-the.png)

## Đánh giá mô hình độc lập với web

Đã đọc đủ **134.529 dòng** trong tập test DDXPlus English v2 và chấm **109.783 ca mô phỏng** đủ phạm vi 47 nhãn bằng Bernoulli Naive Bayes đã huấn luyện. Loại 24.591 dòng dưới 18 tuổi và 155 dòng có nhóm đã xuất hiện ở train hoặc validation. Kết quả với đầy đủ trường nguồn là **Accuracy 99,6839%**, **Macro-F1 99,6343%**, **Top-3 100%** và **347 ca sai Top-1**. Đây là điểm trên ca mô phỏng có đầy đủ trường, còn các số liệu Chrome ở trên đo ứng dụng với câu nhập đã ánh xạ. Mô hình giữ nguyên giữa hai lượt. Phần sửa thuộc xử lý lời kể, luật và lưu phiên. [Kết quả đầy đủ và SHA-256](../artifacts/kiem-thu-toan-dien-20261204/ddxplus-test-release.json) · [Nguồn DDXPlus v2](https://doi.org/10.6084/m9.figshare.22687585.v2)

Y-AI là **hệ thống AI lai** dùng ML, xử lý ngôn ngữ, luật và tri thức. Web dùng Bernoulli Naive Bayes để đối chứng nhóm bệnh. MLP hai tầng ẩn thuộc phần so sánh mạng nơ-ron. Bằng chứng huấn luyện **3 bộ tách riêng × 7 họ mô hình = 21 tổ hợp** nằm trong hồ sơ thực nghiệm ngày 04/12. [Ma trận 21 tổ hợp, nguồn tải và log train](BAO_CAO_TIEN_DO_2026-12-04.md)

## Chạy lại

Dùng virtualenv của dự án, Node.js, Playwright và Chrome đã cài. Khi Playwright được cài ngoài dự án, có thể đặt biến `YAI_PLAYWRIGHT_PATH` thành đường dẫn tuyệt đối đến thư mục gói. Script tự khởi động Flask thử và ghi ảnh, log, JSON vào thư mục đầu ra. Sao chép thư mục kết quả train trước khi chạy để giữ nguyên các biên bản đã có.

```powershell
$source = "artifacts\bao-ve-20261204"
$replay = "artifacts\chay-lai-chrome"
New-Item -ItemType Directory -Force "$replay\extensions" | Out-Null
Copy-Item "$source\experiments.json", "$source\ddxplus_best.joblib" "$replay"
Copy-Item "$source\extensions\medquad_references.json" "$replay\extensions"
node scripts/check_chrome.mjs $replay --all
.\.venv\Scripts\python.exe -B -m scripts.evaluate_dialogue --split all --chrome-report "$replay\chrome-results.json"
```

Dùng `--dialogues-only --headed` nếu cần xem lại toàn bộ hội thoại trong cửa sổ Chrome. [Mã kiểm thử Chrome](../scripts/check_chrome.mjs) · [Mã dựng câu nhập từ bản ghi nguồn](../scripts/chrome_source_cases.py)

