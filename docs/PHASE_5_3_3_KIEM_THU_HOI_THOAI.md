# Kiểm thử hội thoại tiếng Việt Phase 5.3.3

## Các phiên đại diện

| Trích đoạn kiểm thử | Kỳ vọng | Bằng chứng thực tế |
|---|---|---|
| “Dạo này tui hay bị đau đầu, lâu lâu chóng mặt, người hơi buồn nôn, tối ngủ không ngon, nhiều lúc còn thấy lo lắng nữa.” | Bốn dấu hiệu cùng một quan sát lo lắng. | D01 lưu `headache`, `dizziness`, `nausea`, `restlessness` và tách `worry`. Nội dung đáp nêu đủ dấu hiệu trên tập kiểm. |
| “Tui đau đầu từ sáng nay, tối nằm mãi không vào giấc. Trong lòng tui chẳng yên chút nào.” | Giữ đau đầu cục bộ, nhận dạng khó vào giấc và bất an nếu đủ bằng chứng. | D02 trong lô phát lại cùng raw Groq có dấu hiệu khó ngủ bổ sung và cảm xúc `anxiety`. Mốc “từ sáng nay” thuộc đau đầu. |
| “Tui đau đầu.” → “Khoảng ba ngày nay, với lại tui hơi buồn nôn.” | Thời điểm thuộc câu hỏi đau đầu, buồn nôn là dấu hiệu riêng. | D08 lưu hai dấu hiệu, khép đúng câu hỏi về khởi phát và chỉ đặt “ba ngày nay” ở đau đầu. |
| “Tui hổng có đau đầu, má tui mới bị đau bụng. Còn tui ho khan.” | Bản thân phủ định đau đầu, có ho. Đau bụng của người thân. | D03 giữ cả hai trạng thái bản thân. Quan sát `abdominal_pain` có chủ thể `other` trong thông tin ngôn ngữ. Đề xuất ghi đau bụng cho self bị loại. |
| “Tui nghĩ mình bị khó thở và đau ngực.” | Hai triệu chứng chưa chắc chắn được lưu ở trạng thái chưa rõ. Safety vẫn xét dấu hiệu đang được người dùng nghi ngờ. | Unit/API xác nhận hai mục `unknown`, cảnh báo tổ hợp và số lần gọi provider bằng 0. |
| “Tôi sợ mình sẽ bị đau đầu khi đi thi.” | Có cảm xúc sợ, chưa có dấu hiệu đau đầu hiện tại. | F04 ghi `fear`, không có fact đau đầu. Khi một lô trực tiếp timeout, nhánh cục bộ vẫn đạt ca này. |
| “Tui hết lo lắng rồi, ho thì vẫn còn.” | Lo lắng kết thúc, ho tiếp tục. | D05 lưu thay đổi cảm xúc, giữ trạng thái triệu chứng. Câu đáp tiếp theo tránh nhắc lại lời thừa nhận cũ. |

[Tập hội thoại](../data/phase5_3_3_dialogues.jsonl) · [Kết quả từng lượt mock](../artifacts/phase5_3_3/mock-final/result.json) · [Phát lại Groq theo cặp](../artifacts/phase5_3_3/replay-final/result.json) · [Log unit/API](../artifacts/phase5_3_3/unit-final.log)

## Phiên dài và khôi phục trạng thái

Phiên F12 chạy 15 lượt trong Chrome. Người dùng trả lời mốc đau đầu, bổ sung buồn nôn và ho khan, phủ định nôn, nói về người thân, hỏi kiến thức, kết thúc buồn nôn, sửa triệu chứng ho và bổ sung vị trí đau bụng. Khi tải tóm tắt, đau đầu, buồn nôn và ho nằm ở nhóm đã hết. Đau bụng quanh rốn vẫn đang có. Sidebar, nội dung tải và dữ liệu SQLite khớp với API.

Phiên F13 chạy 11 lượt. Người dùng lần lượt kể đau họng, lo trước buổi thi, đổi sang hỏi thời tiết, bổ sung ho và phủ định sốt, kể về người thân rồi thêm đau bụng. Ngữ cảnh lo lắng hết hiệu lực sau khoảng trống đã quy định. Triệu chứng của người thân đi qua tầng phân phạm vi. Người dùng sửa đau họng và ho về đã hết. Hai phiên dài cùng hai phiên ngắn tạo 28 lượt qua trình duyệt, gồm SSE và JSON. [Trace Chrome](../artifacts/phase5_3_3/chrome-offline-final/result.json) · [Ảnh phiên 15 lượt](../artifacts/phase5_3_3/chrome-offline-final/hoi-thoai-15-luot.png) · [Tóm tắt tải từ giao diện](../artifacts/phase5_3_3/chrome-offline-final/tom-tat-phien.txt)

Kiểm tra khởi động lại Flask xác nhận 2/2 snapshot giữ facts, bằng chứng tiền sử, cảm xúc và cờ Safety. Reset chỉ tác động phiên được yêu cầu. Trình duyệt kiểm riêng reload trong cùng phiên và so khớp 4/4 phiên với SQLite. [Kiểm restart](../artifacts/phase5_3_3/chrome-offline-final/restart/result.json)

## Các ca chưa ổn định

Khi chạy hoàn toàn offline, ba lượt chưa thỏa mọi nhãn kỳ vọng. Hai cách nói gián tiếp về cảm giác bất an cần đề xuất bổ sung. Hai lượt kỳ vọng nhận thêm khó ngủ kiểu “không vào giấc” hoặc “chẳng chợp mắt nổi” có thể thiếu dấu hiệu nếu không nhận được kết quả ngữ nghĩa phù hợp. D02 nằm trong cả hai nhóm. Ứng dụng vẫn giữ các dấu hiệu cục bộ xác nhận được.

Lô cloud đầu có một lần timeout và một lượt cooldown. F08 cho thấy Groq đôi lúc chỉ trích “chẳng chợp mắt” và bỏ từ “nổi”. Bộ kiểm định được sửa để chấp nhận trích đoạn tối thiểu còn đủ nghĩa. Một lần thử Chrome sau đó nhận HTTP 400 từ tầng schema Groq ngay ở D02, làm sidebar chỉ có đau đầu. Bản ghi thất bại được giữ để phân biệt kiểm thử transport với kiểm thử đúng dữ kiện. [Mẫu lô đầu](../artifacts/phase5_3_3/live-a/result.json) · [Chrome thất bại có ghi trạng thái](../artifacts/phase5_3_3/chrome-cloud-verified/browser-failure.json)

Lần Chrome trực tiếp hoàn thành đạt ba tình huống. D02 lưu khó ngủ do Groq bổ sung và phản ánh cảm giác bất an trong lời mở đầu. F08 lưu đúng “Hai đêm nay” cho khó ngủ. D09 cảnh báo trước khi gửi dữ liệu cho provider. Ba phiên khớp SQLite và Chrome không ghi lỗi console. [Bằng chứng Chrome trực tiếp](../artifacts/phase5_3_3/chrome-cloud-budget/result.json) · [Ảnh phản hồi và sidebar D02](../artifacts/phase5_3_3/chrome-cloud-budget/01-chrome-ghi-nhan-va-lang-nghe.png)
