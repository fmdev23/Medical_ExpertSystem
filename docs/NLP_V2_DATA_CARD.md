# Dữ liệu NLP v2

| Nguồn | Quy mô, phạm vi và cách chia |
|---|---|
| [Bộ chú thích NLP v2](../data/nlp_v2_cases.json) | Phiên bản 1.0.0, 14 câu development và 20 câu challenge, phân nhóm theo hiện tượng. Câu lấy từ yêu cầu hoặc viết đối chứng kỹ thuật, mỗi dòng có nguồn, ID và group. Review kỹ thuật, chưa gán nhãn độc lập. Những trường áp dụng có mã, trạng thái, chủ thể, span, thời gian, mức độ hoặc loại thực thể. |
| [Bộ hội thoại NLP v2](../data/nlp_v2_dialogues.json) | Sáu kịch bản, 21 lượt. Phủ định, hồi phục, câu hỏi chờ, chủ thể, nhắc thuốc và xét nghiệm. Dùng cho hồi quy chức năng. |
| [Mẫu trạng thái cũ](../data/assertion_patterns.jsonl) | 120 mẫu kỹ thuật nội bộ, 80/20/20, bốn lớp. Hàm đọc kiểm nhóm và ngữ cảnh giữa split. [Challenge riêng 30 mẫu](../data/assertion_challenge.jsonl) nằm ngoài phần fit. |
| [Từ điển triệu chứng](../nlp.py) | Chuẩn hóa alias, loại alias mâu thuẫn và nhóm các biến thể mức độ. 410/88/85 mục dùng để thử mô hình phân loại tên triệu chứng. Nhãn bệnh và phiên người dùng nằm ngoài đầu vào. |
| [VietMed-NER](https://huggingface.co/datasets/leduckhai/VietMed-NER) | Dùng cột words/labels của bản công bố, giữ 4.616/1.152/3.496 câu sau loại trùng. Giấy phép bộ phát hành chưa đủ rõ để phát hành lại checkpoint hoặc dữ liệu. [Bài gốc](https://aclanthology.org/2025.naacl-industry.59/) |
| [MedQuAD](https://github.com/abachaa/MedQuAD), [LiveQA](https://github.com/abachaa/LiveQA_MedicalTask_TREC2017) và [ViBioMIR](https://huggingface.co/datasets/AIGuruTinix/ViBioMIR) | Đối chứng truy xuất giữ dữ liệu có sẵn. MedQuAD/LiveQA dùng tập đã chấm đáp án. ViBioMIR cục bộ thiếu nhãn relevance để chấm. |
| [Ba bộ bệnh](../data/datasets.json) | DDXPlus, Early Diabetes và Acute Inflammations giữ nguyên vai trò và không gian nhãn. Giấy phép và điểm chưa xác minh được ghi theo nguồn. [Hồ sơ nguồn](../Y_AI_PROJECT_CONTEXT.md#audit-09) |

Các câu mới là test kỹ thuật, không có nhãn lâm sàng. Chrome theo hàng nguồn dùng 26 DDXPlus mô phỏng, 18 hàng Early Diabetes từ bảng hỏi và 12 Acute do chuyên gia lập. [Hash và tham số từng fit](../artifacts/nlp_v2/models/final-20261205/results.json) · [Nguồn và hash các phép mở rộng](../artifacts/nlp_v2/experiments/extensions-20261205/extensions.json)

## Tải ba bộ dữ liệu bệnh

| Bộ dữ liệu | Cấu trúc gốc | Chỗ đặt file và nguồn tải |
|---|---|---|
| DDXPlus English v2 | 1.292.579 ca mô phỏng, sáu cột, 49 bệnh nguồn và 223 định nghĩa dấu hiệu. Các tập train, validation và test do nguồn chia sẵn. | `data/raw/ddxplus-v2.zip`. CC BY 4.0 theo metadata bản v2. [Bản tải Figshare, DOI version 2](https://doi.org/10.6084/m9.figshare.22687585.v2) · [Bài công bố](https://arxiv.org/abs/2205.09148) |
| UCI Early Stage Diabetes | 520 bảng hỏi bệnh viện Sylhet, 16 đặc trưng và một nhãn nguy cơ hai lớp. | `data/raw/early_diabetes/diabetes_data_upload.csv`. [Trang UCI, CC BY 4.0](https://archive.ics.uci.edu/dataset/529/early%2Bstage%2Bdiabetes%2Brisk%2Bprediction) · [ZIP chính thức](https://archive.ics.uci.edu/static/public/529/early+stage+diabetes+risk+prediction+dataset.zip) |
| UCI Acute Inflammations | 120 ca tiềm năng do chuyên gia biên soạn, sáu đặc trưng và hai nhãn nhị phân riêng. | `data/raw/acute_inflammations/diagnosis.data` và `diagnosis.names`. [Trang UCI, CC BY 4.0](https://archive.ics.uci.edu/dataset/184/acute%2Binflammations) · [ZIP chính thức](https://archive.ics.uci.edu/static/public/184/acute+inflammations.zip) |

Manifest ghi SHA-256 cho các bản local và file nguồn được hỗ trợ. Hồ sơ audit gồm giao thức dành cho từng bộ, kích thước sau lọc, chia nhóm chống lặp và vai trò từng checkpoint. [Manifest](../data/datasets.json) · [Quy trình và bảng 21 thí nghiệm](../Y_AI_PROJECT_CONTEXT.md#audit-10)
