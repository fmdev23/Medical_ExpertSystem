# Y-AI — Kiểm thử hội thoại miền Tây trên Chrome

**04/12/2026 · Giờ Việt Nam.** Bản đã sửa chạy Flask cục bộ ở [Y-AI cổng 10001](http://localhost:10001/). Cổng riêng giúp người dùng vẫn truy cập được phiên đã mở ở địa chỉ cũ. Phép thử dùng SQLite riêng, bật mô hình DDXPlus và tắt các nhà cung cấp AI bên ngoài.

## Kiểm thử trình duyệt

Đã thao tác trực tiếp 13 lượt trong một tab thử trên web. Sau đó Playwright mở **Chrome 158.0.8127.108 ở chế độ có cửa sổ**, điền ô chat, bấm gửi và kiểm tra phần trả lời cùng dữ kiện trên giao diện. Cùng hai phiên được chạy trước và sau sửa, một phiên 13 lượt và một phiên 7 lượt. Bản ghi sau sửa lưu cả thời điểm, HTTP, trạng thái hội thoại và nội dung hiển thị. [Trước sửa](../artifacts/hoi-thoai-20261204/before-chrome.json) · [Sau sửa](../artifacts/hoi-thoai-20261204/after-chrome.json)

| Kiểm tra | Trước sửa | Sau sửa |
|---|---|---|
| 10 điều kiện chức năng trong hai phiên | 3/10 đạt | **10/10 đạt** |
| Phân biệt “mà tui” với “má tui” | Có lúc chuyển sang luồng người khác | Ghi đúng chủ thể. “Má tui bị ho” vẫn được xử lý riêng. |
| Nhận cụm “nhói nhói ở tim” và câu “nó hơi ấy ấy khó thở” | Bỏ sót vị trí đau và có thể ghi khó thở là phủ định | Ghi nhận đau vùng ngực và khó thở từ lời kể. Khi đủ dấu hiệu, luật ưu tiên y tế chạy trước xếp hạng. |
| Hiểu “Ủa, dựa vô đâu mà nói vậy?” và “Dạ, tui hiểu rồi nghen” | Hỏi lại chung chung | Giải thích căn cứ của nhận định hoặc ghi nhận lời đáp, giữ dữ kiện. |
| Hỏi “Tóm tắt giùm tui” rồi trả lời “Dạ, hổng có nghen” | Mất câu hỏi đang chờ trong phiên thử | Tóm tắt các trạng thái và giữ câu hỏi. Câu trả lời được áp vào đúng dấu hiệu đang hỏi. |

Luật cảnh báo hiện có được kiểm tra qua dữ kiện đi vào chương trình. Việc ghi “nhói ở tim” được dùng để hiểu vị trí người dùng mô tả. [Nguồn tham khảo NHS về đau ngực](https://www.nhs.uk/symptoms/chest-pain/) · [Ảnh nhánh cảnh báo](../artifacts/hoi-thoai-20261204/after-southern-12.png)

## Hồi quy sau sửa

- **56/56 bản ghi nguồn, 57 lượt gửi** chạy lại qua Chrome ở chế độ headless. Gồm 26 dòng test DDXPlus, 18 dòng bảng hỏi Early Stage Diabetes và 12 dòng Acute Inflammations. Hai nguồn DDXPlus và Acute là dữ liệu mô phỏng hoặc ca được chuyên gia xây dựng theo mô tả của tác giả. [Bản ghi theo nguồn](../artifacts/hoi-thoai-20261204/ca-nguon/chrome-results.json)
- **329/329 lượt trong 138 kịch bản sẵn có** đạt khi bật DDXPlus và đạt lại khi tắt DDXPlus. 177 lượt thuộc nhóm cách nói miền Tây. Kịch bản dùng để đánh giá chức năng hội thoại. [Có DDXPlus](../artifacts/hoi-thoai-20261204/hoi-thoai-hoi-quy-ml.json) · [Tắt DDXPlus](../artifacts/hoi-thoai-20261204/hoi-thoai-hoi-quy-khong-ddxplus.json)
- **28/28 kiểm thử phần mềm** đạt, gồm hai hồi quy bổ sung cho lỗi phát hiện trên web. Hai phiên Chrome là diễn tập chức năng. [Log kiểm thử](../artifacts/hoi-thoai-20261204/unittest-after.log)

## Phần AI, ML và mạng nơ-ron trong đề tài

**Y-AI là hệ thống AI lai, lấy huấn luyện và đánh giá ML làm trọng tâm.** Luồng chạy thật kết hợp hiểu lời kể, quản lý dữ kiện qua nhiều lượt, luật an toàn và đối chiếu tri thức. Mô hình đã học tham gia ở hai điểm. Logistic Regression với TF-IDF được gọi có điều kiện để hỗ trợ nhận trạng thái của dấu hiệu đã nhận ra. Bernoulli Naive Bayes đã huấn luyện trên DDXPlus đối chứng nhóm bệnh khi đồng thuận với tri thức. Trong 20 lượt sau sửa, biên bản ghi **3 lượt mô hình trạng thái sẵn sàng xử lý** và **5 lượt dùng đối chứng bệnh DDXPlus trong câu trả lời**. [Luồng hiểu lời kể và đối chứng](../chatbot.py) · [Ảnh có nguồn DDXPlus](../artifacts/hoi-thoai-20261204/after-southern-3.png)

Ma trận thực nghiệm gồm **7 họ mô hình × 3 bộ dữ liệu riêng, đủ 21 tổ hợp**, có MLP hai tầng ẩn để so sánh mạng nơ-ron. Web dùng mô hình Bernoulli Naive Bayes đã chọn làm đối chứng bệnh. Các mô hình ngôn ngữ có sẵn qua Gemini, OpenAI hoặc LM Studio là tùy chọn. Các lỗi quan sát được ở lượt này nằm trong ghép chủ thể, phạm vi phủ định và nhận ý định ở lớp xử lý hội thoại. Bản sửa xử lý các lỗi tại chính lớp đó và kiểm chứng lại bằng mô hình đã huấn luyện. [Ma trận và bằng chứng train](BAO_CAO_TIEN_DO_2026-12-04.md)

Ảnh có thể dùng lúc bảo vệ gồm [lời kể miền Tây và đối chứng DDXPlus](../artifacts/hoi-thoai-20261204/after-southern-3.png), [tóm tắt sau đính chính](../artifacts/hoi-thoai-20261204/after-southern-10.png) và [cảnh báo ưu tiên y tế](../artifacts/hoi-thoai-20261204/after-southern-12.png).
