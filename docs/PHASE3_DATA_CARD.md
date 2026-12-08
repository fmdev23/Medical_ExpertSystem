# Thẻ dữ liệu hội thoại Y-AI Phase 3

## Phạm vi và nguồn

`data/phase3_dialogue_turns.jsonl` chứa tình huống kỹ thuật bằng tiếng Việt do Codex biên soạn trong workspace. Có tiếng phổ thông, phương ngữ Nam Bộ, chữ không dấu, lỗi gõ, câu rút gọn, lời hỏi về người khác và hội thoại đổi chủ đề. Nguồn nội bộ được ghi là `phase3_curated_technical`. Dữ liệu phục vụ đo hành vi offline. Dữ liệu bệnh nhân và phiên SQLite cá nhân nằm ngoài bộ này.

| Tập | Cách sử dụng |
|---|---|
| Development | Hiện tượng dùng để tìm và sửa lỗi, gồm câu ngắn, tham chiếu và câu hỏi đang chờ. |
| Validation | Kiểm tra lại kiến trúc và bổ sung đối chứng khám phá. Vòng hai thêm lỗi nhận nhầm món ăn và các biến thể viết tắt, sai chính tả, Safety, chủ thể. |
| Holdout kỹ thuật | Nhóm riêng theo `origin_case_group`; giữ nguyên sau lần mở đầu. Cùng một tác giả với các tập còn lại. |

Mọi lượt mang `needs_second_review`. Chưa có lượt nào được người thứ hai hoặc chuyên gia lâm sàng kiểm tra độc lập. Khi có người rà, ưu tiên toàn bộ ca có cảnh báo hoặc đối chứng Safety và tối thiểu `ceil(0,25 × số lượt)` lượt rải theo split. [Schema](../data/phase3_dialogue_schema.json) · [Hướng dẫn gán nhãn](PHASE3_ANNOTATION_GUIDELINE.md)

## Kiểm kê theo nhiệm vụ

| Nhiệm vụ | Nguồn hiện tại | Khoảng trống |
|---|---|---|
| Intent | Fixture Phase 1, Phase 2 và Phase 3, bảy nhãn intent | Chưa có đánh giá ngẫu nhiên trên hội thoại người dùng. |
| Triệu chứng | Từ điển tiếng Việt, mã dự án, span gốc trong benchmark Phase 3 | Bao phủ tập trung vào các lớp lỗi ưu tiên và ít mã phổ biến. |
| Assertion và thời gian | Ca phủ định, chưa rõ, quá khứ, đã hết, tái phát; NLP v2/v3 khóa | Thiếu nhãn độc lập cho lời kể mơ hồ và chuỗi có nhiều mốc. |
| Chủ thể | Fixture đơn chủ thể và nhiều chủ thể; danh mục đối chứng NLP | Thiếu nhiều kiểu trích dẫn và chuyển người dài lượt. |
| Cảm xúc | Fixture Phase 1, 2 và 3, có ca vừa cảm xúc vừa triệu chứng | Cảm xúc trong mạng xã hội và hội thoại sức khỏe có phân bố khác nhau. |
| Safety | Bộ Hardening và Closure; ca khó nuốt, đường thở, người được nhắc và đối chứng | Tập dự án đo hành vi kỹ thuật theo luật, chưa có thẩm định lâm sàng. |
| Hội thoại | Fixture trước và Phase 3 có nhóm, trạng thái, dữ kiện, hành động và lưu phiên | Thiếu người rà độc lập và dữ liệu hội thoại có đồng ý sử dụng. |

## Đối chiếu nguồn công bố ngày 08/12/2026

| Nguồn | Ngôn ngữ, dữ liệu và quyền tiếp cận | Quyết định |
|---|---|---|
| ViMQ | Câu hỏi y tế tiếng Việt, nhãn intent cấp câu và thực thể. Repo có thư mục `data`; chưa xác minh giấy phép dữ liệu từ repo và bài công bố. | Ứng viên nghiên cứu intent của câu hỏi. Loại khỏi pipeline Phase 3 cho tới khi quyền sử dụng rõ. [Repo ViMQ](https://github.com/tadeephuy/ViMQ) · [Bài công bố](https://arxiv.org/abs/2304.14405) |
| ViGoEmotions | 20.664 bình luận tiếng Việt với 27 loại cảm xúc gán đa nhãn. Thẻ ghi MIT, nhưng files yêu cầu đăng nhập và chấp nhận chia sẻ thông tin tài khoản Hugging Face. | Hữu ích để khảo sát từ ngữ cảm xúc. Miền bình luận và schema cảm xúc thiếu ngữ cảnh lâm sàng, chủ thể phiên, diễn tiến và nhãn khẩn cấp. Chưa vào pipeline. [Thẻ ViGoEmotions](https://huggingface.co/datasets/uitnlp/vigoemotions) · [Bài công bố](https://aclanthology.org/2026.eacl-long.129/) |
| PhoNER_COVID19 | Tin tiếng Việt về COVID-19, BIO với 10 loại thực thể, có dữ liệu công bố. Điều khoản tại revision ghi rõ dùng cho nghiên cứu hoặc giáo dục và hạn chế tái phân phối dữ liệu gốc lẫn biến đổi. | Giữ làm đối chứng NER nghiên cứu đã ghi của NLP v3. Nhãn bệnh và triệu chứng gộp, văn phong tin tức. Phase 3 giữ artifact và kết quả cũ. [Điều khoản PhoNER](https://raw.githubusercontent.com/VinAIResearch/PhoNER_COVID19/9af190aa76adcfad0a2d14fab9bcab2b252c9c2e/README.md) · [Bài công bố](https://aclanthology.org/2021.naacl-main.173/) |
| VietMed / VietMed-NER | VietMed ASR tiếng Việt có thẻ MIT cho bản Hub; schema âm thanh, bản chép lời và metadata. VietMed-NER là tập riêng với `words`, `labels` BIO và nhãn gộp bệnh/triệu chứng. Thẻ NER hiển thị Parquet nhưng chưa thấy điều khoản riêng rõ ràng. | ASR nằm ngoài nhiệm vụ nhập văn bản. Chỉ dẫn lại thí nghiệm cũ của NER. Quyền của tập ASR không suy rộng sang NER. [VietMed ASR](https://huggingface.co/datasets/leduckhai/VietMed) · [VietMed-NER](https://huggingface.co/datasets/leduckhai/VietMed-NER) · [Bài công bố NER](https://arxiv.org/abs/2406.13337) |
| Ba bộ bệnh hiện có | DDXPlus, UCI Early Stage Diabetes, UCI Acute Inflammations, ba nhiệm vụ và không gian nhãn riêng. Nguồn, split và hạn chế giấy phép ghi tại manifest và hồ sơ dự án. | Tiếp tục checkpoint đã đánh giá. Tập hỏi đáp và benchmark Phase 3 không cấp nhãn chẩn đoán để huấn luyện lại. [Manifest nguồn](../data/datasets.json) · [Ngữ cảnh dự án](../Y_AI_PROJECT_CONTEXT.md) |

## Báo cáo và dữ liệu đi kèm

Bộ Hardening trước Phase 3 giữ nguyên. `phase2_1_2_1_hardening_phase3.jsonl` là revision tương thích hợp đồng fact mới, với sáu lượt được cập nhật kỳ vọng và phần còn lại giữ nguyên. Các lệnh đo, hash và liên kết log có trong báo cáo và bàn giao Phase 3.
