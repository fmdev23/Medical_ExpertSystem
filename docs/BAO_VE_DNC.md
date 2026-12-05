# Kịch bản bảo vệ Y-AI theo phương án C

Các ca truy ngược tới dòng nguồn đã chạy trên Google Chrome ngày 04/12/2026 nằm trong [báo cáo tiến độ và kịch bản đã kiểm chứng](BAO_CAO_TIEN_DO_2026-12-04.md#6-trình-bày-trong-buổi-bảo-vệ).

Phần thực nghiệm hoàn thành 21 tổ hợp. Mỗi bộ dữ liệu chạy riêng với Logistic Regression, Bernoulli Naive Bayes, Linear SVM, Random Forest, MLP, ExtraTrees và Decision Tree. Trình bày ba bảng riêng theo đúng phạm vi của ba nguồn. [Kết quả mở rộng](Bao_cao_Do_an_2_Y_AI.md#410-kết-quả-mở-rộng-phương-án-c)

## Chuẩn bị trên máy trình diễn

Mở `start.cmd`, giữ cửa sổ chạy server và mở [Y-AI](http://127.0.0.1:10000). Nếu cần dựng lại kết quả thì chạy các lệnh sau trong thư mục dự án.

```powershell
.\.venv\Scripts\python.exe -B train.py --check-setup
.\.venv\Scripts\python.exe -B train.py --train-all --output-dir artifacts\bao-ve
.\.venv\Scripts\python.exe -B train.py --evaluate-vi
```

## Trình diễn

| Lượt | Câu nhập | Kết quả đã kiểm tra qua Flask |
|---|---|---|
| 1 | Tui sốt, ho, đau cơ và ớn lạnh từ bữa hôm qua. | Ghi nhận triệu chứng và thời điểm. Bernoulli Naive Bayes đưa nhận định cúm, hiển thị nguồn DDXPlus. |
| 2 | Tui hết ho rồi. | Chuyển ho sang đã hết và bỏ nhận định trước đó. |
| 3, phiên mới | Tui ợ chua và ho sau bữa ăn. | Ghi nhận hai dấu hiệu và gợi ý trào ngược dạ dày thực quản trong phạm vi nghiên cứu. |
| 4, phiên mới | Tui nhức đầu từ bữa hôm qua, hơi mắc ói mà không có sốt. | Giữ đau đầu và buồn nôn, ghi sốt ở trạng thái phủ định, hỏi bổ sung theo triệu chứng. |
| 5, phiên mới | Tôi bị đau ngực và khó thở. | Chuyển sang luồng ưu tiên đánh giá y tế. |
| 6, phiên mới | Cúm là gì? | Trả thông tin chủ đề và hiển thị thêm nguồn MedlinePlus đã đối chiếu. |
| 7, phiên mới | Tui bị COVID-19. | Ghi nhận tự báo và hỏi về xét nghiệm hoặc chẩn đoán. |
| 8 | Que thử lên hai vạch. | Ghi nhận kết quả dương tính do người dùng cung cấp. |

## Giải thích kết quả

1. **Dữ liệu.** DDXPlus là ca mô phỏng có tập chia chính thức. Hai bộ UCI có nhóm dòng lặp đặc trưng, vì vậy dùng kiểm tra chéo theo nhóm. Ghi nguồn và phiên bản trong danh mục dữ liệu.
2. **Lựa chọn mô hình.** DDXPlus chọn Bernoulli Naive Bayes, UCI Early Stage Diabetes chọn ExtraTrees và UCI Acute Inflammations chọn Logistic Regression theo validation. Web dùng model DDXPlus trên dữ kiện đã ánh xạ.
3. **Đầu vào hội thoại.** Macro-F1 DDXPlus giảm từ 0,9953 với đầy đủ bằng chứng xuống 0,3199 với tối đa ba triệu chứng đã ánh xạ. Demo giới hạn nhãn và giữ kết quả bỏ ngỏ khi bằng chứng chưa đạt điều kiện hiển thị.
4. **Phạm vi đánh giá.** Trình bày 175 trên 4.656 ca test được hiển thị qua điều kiện của ba nhãn. Tỷ lệ đúng trong số ca hiển thị là 99,43%. Hai chỉ số có mẫu số khác nhau. Bộ 160 câu phản ánh kiểm thử hồi quy tiếng Việt.
5. **Các lớp xử lý.** Từ điển và model trạng thái triệu chứng giúp chuẩn hóa câu nói. Model DDXPlus xếp hạng bệnh trong phạm vi đã kiểm tra. Tri thức nguồn cung cấp thông tin tham khảo. Cảnh báo nguy hiểm được xử lý trước xếp hạng.
6. **Thí nghiệm bổ sung.** Mở `artifacts/extensions/extensions.json` để giải thích F1 nhận diện cụm từ VietMed-NER, nDCG@5 xếp hạng MedQuAD và tỷ lệ truy vấn ViBioMIR khớp chủ đề hiện có. Ba chỉ số có ý nghĩa và đơn vị đánh giá riêng. [Hướng dẫn tự train](TAI_DU_LIEU_VA_TU_TRAIN.md)
