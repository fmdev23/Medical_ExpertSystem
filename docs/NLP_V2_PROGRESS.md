# Tiến độ NLP v2

Cập nhật 05/12/2026. Workspace `D:\NCTU\AI\medical_expert_system`, branch `main`, HEAD ban đầu `068f9de`. Biên bản cuối dùng thư mục `release-20261205`. Phiên Flask demo chạy cổng 10007 với SQLite riêng.

| Mốc | Trạng thái | File và kết quả kiểm chứng |
|---|---|---|
| M0 | Hoàn tất kiểm kê và chạy lại baseline | [Baseline](NLP_V2_BASELINE.md), [kế hoạch](NLP_V2_IMPLEMENTATION_PLAN.md). 41/41 unittest, 329/329 lượt Flask và Chrome. Xác định checkpoint DDXPlus và LR assertion chạy trong app. |
| M1 | Hoàn tất bộ dữ liệu kỹ thuật v1 | [Nhãn hiện tượng](../data/nlp_v2_cases.json), [hội thoại](../data/nlp_v2_dialogues.json), [data card](NLP_V2_DATA_CARD.md). 14 development, 20 challenge và 21 lượt hồi quy mới. Tập challenge được dùng để nhận diện lỗi khi phát triển. Chưa có bộ gán nhãn độc lập. |
| M2 | Đã tích hợp chuẩn hóa và offset | [Biểu diễn văn bản](../nlp_text.py), [parser](../nlp.py). Kiểm thu hẹp xung đột hông/chỉ vị trí, hổng/phủ định, có đau và có trả lời. Giữ nguyên văn, offset Unicode và tìm kiếm riêng. |
| M3 | Đã tích hợp từ điển, loại thực thể và truy xuất ứng viên | [Thực thể](../medical_entities.py), [TF-IDF](../symptom_ranking.py), [train](../scripts/train_nlp_v2.py). Ba fit tên triệu chứng giữ ở mức thử nghiệm. Ứng viên từ vựng và TF-IDF của bản cuối đúng 5/5 ca mơ hồ qua Flask và chỉ dùng để hỏi xác nhận. |
| M4 | Đã benchmark và sửa luồng trạng thái | [Assertion](../assertion_model.py), [benchmark](../artifacts/nlp_v2/models/final-20261205/results.json). Bốn fit và đối chứng luật. Giữ LR đang chạy, thêm xử lý đã hết, phủ định, giả thiết, quá khứ và chủ thể. Challenge khớp 20/20 facts từ baseline 15/20. |
| M5 | Đã chạy phiên dài và hồi quy tình huống | [Phiên bản state](../conversation.py), [điều phối](../chatbot.py), [21 lượt](../artifacts/nlp_v2/benchmarks/release-20261205/chrome-nlp-v2/semantic-check.json) và [32 lượt](../artifacts/nlp_v2/benchmarks/release-20261205/sylhet-nlp-v2.json). Ca “cũng có” bị hiểu là cứng cổ đã được sửa và kiểm lại. |
| M6 | Hoàn tất đo E5 CPU và fit lại VietMed | [E5](../artifacts/nlp_v2/experiments/e5/result.json), [VietMed và truy xuất](../artifacts/nlp_v2/experiments/extensions-20261205/extensions.json). Giữ thử nghiệm theo kết quả đo, giấy phép và sự khác biệt bộ nhãn trình bày trong đánh giá. BGE-M3 mới rà soát thẻ. |
| M7 | Đã đo API LM Studio và sửa routing | [Thí nghiệm cuối](../artifacts/nlp_v2/experiments/lmstudio/result-after-routing.json). Qwen trực tiếp đúng 3/5. Mode bật và tắt đều đúng 5/5 qua luồng app ưu tiên local nhẹ. Đã dỡ model test và dừng cổng 1234. |
| M8 | Đã tích hợp và chạy lại bộ phát hành local | [Đánh giá](NLP_V2_EVALUATION.md), [kiến trúc](NLP_V2_ARCHITECTURE.md), [vận hành](NLP_V2_USAGE.md). 44 unittest, 329 và 21 lượt Chrome, 56 hàng nguồn, phiên dài 32 lượt. Cả 10 hash baseline khớp. Ba bài toán dữ liệu bệnh giữ nguyên. |

## Trạng thái tiếp tục

Các checkpoint bệnh đang bảo toàn và bản demo hiện dùng BernoulliNB DDXPlus. Chỉ mở rộng thực nghiệm với các tập có nguồn và nhãn độc lập sau khi giữ lại cấu hình và biên bản đã chạy. Dữ liệu kiểm thử NLP của lần này không đại diện bệnh nhân Việt Nam. Khi tiếp tục, chạy `git status`, kiểm tra hash và mở các báo cáo thực nghiệm đã lưu trước khi tạo thư mục kết quả có tag mới. [Kiểm chứng SHA-256](../artifacts/nlp_v2/benchmarks/release-20261205/integrity-verified.txt) · [Danh mục file](NLP_V2_CHANGELOG.md)
