# Kế hoạch NLP v2

- M0. Lưu baseline Windows, Flask, Chrome và SHA-256 của các checkpoint đang dùng.
- M1. Lập tập đánh giá tiếng Việt theo nhóm từ bộ có sẵn và ca chức năng có nguồn. Chia train, validation và challenge theo đúng vai trò.
- M2–M4. Giữ offset nguyên văn, sửa phạm vi phủ định và chủ thể. Đo bộ dò từ điển, TF-IDF, bộ phân loại tuyến tính và biểu diễn ngữ nghĩa trên tập cố định. Gợi ý chưa rõ cần người dùng xác nhận.
- M5. Kiểm câu đáp ngắn, hồi phục phiên, đính chính và tình huống giả định qua Flask và Chrome.
- M6–M7. Đánh giá NER và embedding ngoài runtime. Đo LM Studio khi có phiên phục vụ local, giữ đường offline làm mặc định.
- M8. Chạy hồi quy, đối chiếu SHA-256 và hoàn thiện hướng dẫn tái lập. Việc chọn mô hình và ngưỡng dùng validation.
