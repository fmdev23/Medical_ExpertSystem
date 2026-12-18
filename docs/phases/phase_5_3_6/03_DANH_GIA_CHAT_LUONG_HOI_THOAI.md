# Đánh giá hội thoại tiếng Việt

## Cách đọc

Đọc theo phiên, không cộng một lỗi kéo dài qua nhiều lượt thành nhiều nguyên nhân độc lập. `turns.csv` lưu lời người dùng, phản hồi nguyên văn, câu hỏi, hành động và ghi chú sàng lọc. `candidate/*.json` lưu facts, lịch sử, chủ thể cảnh báo, ứng viên và ngữ nghĩa từng lượt. `issues.json` đối chiếu đầu vào, trạng thái và phản hồi trước sửa với kết quả sau sửa.

Với từng phiên, ưu tiên kiểm tra đúng chủ thể, giữ hoặc sửa đúng dữ kiện, giữ Safety, hiểu mục đích, hỏi đúng chỗ, đồng cảm vừa đủ và tránh lặp. Sàng lọc phát hiện 9 lượt có câu chung theo hai mẫu “chưa hiểu rõ” và “vẫn được giữ nguyên”, 8 lượt có phản hồi trùng nguyên văn với lượt liền trước. Có trường hợp cần lặp cảnh báo. Đây là tín hiệu cần đọc lại, không phải số lỗi độc lập hay điểm tự nhiên. Chưa có người chấm độc lập.

## Những thay đổi thấy được trên phiên thực chạy

| Phiên | Quan sát và lý do |
|---|---|
| S536-01 đến 06 | Sau khi đổi lời khai ở ngưỡng 18, tuổi không còn đủ chắc thì nhận định dành cho người lớn được thu hồi. Khi khai rõ dưới 18 tuổi thì giữ nhóm minor. |
| S536-07 | Không chép tuổi em gái vào hồ sơ. Phản hồi với hai tuổi vẫn có thể hỏi lại chung chung. Nên hỏi rõ người nào cần trao đổi nếu người dùng chưa nêu. |
| S536-08 đến 12 | Không nhớ có ho và đau họng là hai dấu hiệu chưa rõ. Câu “Có” sau đó chưa đủ để xác nhận cả hai. Với một đích xác minh đơn lẻ thì chấp nhận. “Hổng nhớ từ hồi nào” giữ triệu chứng, không phát minh mốc. |
| S536-13 đến 15 | Tách mốc đau đầu từ hôm qua, ho từ sáng. Đỡ từ sáng và nặng hơn từ tối là thời điểm diễn tiến. Dữ kiện có mốc riêng ngay cả khi câu xác nhận hiển thị khá ngắn. |
| S536-16 | Sau khi người dùng hỏi Python, “Có” được hỏi lại. “Quay lại chuyện ho” tiếp tục q1, chưa ghi câu trả lời. Chỉ “Có” ở lượt 5 xác nhận ho. Có đối chiếu tải lại. |
| S536-17, 18 | Quay lại đánh giá sau đổi chủ đề và tiếp tục trả lời tuổi theo ngữ cảnh. Không dùng tuổi của người khác làm điều kiện đánh giá. |
| S536-19 đến 22 | Người kể mất ngủ vì má bệnh khác với má mất ngủ. Khi người kể đã ngủ ngon lại, không giữ ảnh hưởng ngủ như đang tiếp diễn. Mệt trong người và mệt trong lòng được tiếp nhận cùng nhau. |
| S536-23, 24 | Rút lại mức chắc chắn về ho giữ nguyên đau họng. Tái phát không đồng nghĩa với đã khỏi. |
| S536-25, 26 | Câu nói về tuổi không gỡ cảnh báo của chính người kể. Cảnh báo dành cho má có chủ thể riêng. |
| S536-27 | Trong 18 lượt, thời gian chóng mặt là hồi sáng, thời gian khởi phát nhức đầu chưa biết. Có ghi lời kể khó ngủ đêm trước. Không suy từ hai viên thuốc thành tuổi, thuốc cụ thể hoặc mức liều. Quay lại sau Python để hỏi nhận định, lý do, tóm tắt và thông tin cần bổ sung. |

## Tại sao có lượt trượt dù đã sửa

- **S536-27, lượt 7 đến 18**. Bản gốc bỏ mất lời kể khó ngủ. Bản chốt lưu `historical_mentions` và `unknown/past`. Fixture ban đầu kỳ vọng `present` liên tục. Thời điểm “tối qua” chưa đủ chứng minh đang khó ngủ, nên cần giữ quá khứ. Lượt 17 tóm tắt ở nhóm chưa rõ. Nên hiển thị mốc đêm trước trực tiếp hơn. Không chỉnh điểm 12 lượt đó.
- **D23 và H04**. “Hồi sáng” hay “đêm qua” đứng riêng có thể cần hỏi lại tình trạng hiện tại. H04 lượt 2 đã ghi nhận hồi phục. **H13** lưu lựa chọn không muốn nói tuổi ngay cả khi ưu tiên cảnh báo. Nhãn lịch sử không dự kiến cập nhật này.
- **L03**. Lời mời “Bạn cứ kể theo cách thấy thoải mái” phù hợp với tâm sự nhưng thiếu từ khóa chấm. **L06** có thêm sốt chưa rõ sau “Hổng biết” lúc được hỏi sốt. **L09** ghi chán ăn khi nghe “ăn không ngon”. Cần người chấm phân biệt khẩu vị và chán ăn trước khi đổi nhãn. Đây là 13 lượt lệch trong tổng số 180.
- **H08, J10, K10**. Đây là lỗi thật khi hỏi đánh giá của người dưới 18 tuổi, yêu cầu đừng hỏi tuổi và yêu cầu tóm tắt rút gọn. Sau khi sửa, các phiên đã mở chỉ được tính hồi quy.
- **p53-06, 07, 17**. Khi phát lại, “đêm qua” làm ho ở trạng thái quá khứ, “nôn nao” được hiểu là buồn nôn, còn “Hổng có” không trả lời đúng mục tiêu của fixture do ứng dụng thực hỏi ảnh hưởng sinh hoạt. Không dùng lời phủ định trống đích để ghi không nôn. Ba sai lệch cũng có ở baseline. Cần thêm ngữ cảnh hoặc xác minh nhãn trước khi thay đổi.

## Giới hạn và cách kiểm tra lại

Ca mẫu đều do Codex biên soạn hoặc triển khai từ câu người dùng cung cấp. Tên tình huống và nội dung có thể gần với tập lịch sử. Các bộ giữ riêng đo một lần chạy đầu tiên theo quy trình kỹ thuật, không chứng minh tổng quát hóa cho người bệnh thực. Giữ `needs_second_review`. Nên nhờ người nói tiếng Việt miền Tây và người có chuyên môn chấm mù hai bản, phân biệt câu hỏi hữu ích với câu hỏi lặp, ghi rõ bất đồng và không được dùng kết quả để đổi điểm cũ.
