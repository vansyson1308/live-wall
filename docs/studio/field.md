# Thẻ giáo viên · Cảnh 1: Vũ điệu lực hút

**Lúc này học sinh chơi bằng chuột.** Chỉ người lớn đã đồng ý đứng trước camera ([STUDIO.md](../STUDIO.md), mục 10). Chỗ nào ghi đưa tay, giơ tay thì em đó di chuột;
chụm ngón là giữ nút trái.

**Môn:** Vật lý (lực, tổng hợp lực). **Tuổi gợi ý:** 11 đến 16. Gợi ý của người làm phần mềm, chưa đối chiếu với chương trình chính thức.

**Một mục tiêu:** học sinh dự đoán được hai lực cùng tác dụng lên một hạt sẽ cộng lại hay triệt tiêu, bằng cách nhìn **độ lớn và chiều**.

## 3 phút
1. Mời một em giơ tay. Các đốm sáng cong về phía tay. Hỏi: "Đốm gần tay và đốm xa tay, đốm nào bị kéo mạnh hơn?"
2. Mời tay thứ hai (hoặc bấm **P** để ghim tay đầu, rồi đưa tay sang chỗ khác).
3. Bấm **E**. Đọc to câu hỏi: "Hai nguồn mạnh bằng nhau. Ở chính giữa, một hạt đang đứng yên sẽ bắt đầu đi về đâu?" Cả lớp chọn, bằng tay hoặc giơ
   ngón. Tường hỏi tiếp "Vì sao?": mời một em nói lý do trước khi bấm tiếp.
4. Bấm **E**. Hai mũi tên bằng nhau, ngược chiều, tổng = 0.

Máy đổi luân phiên hai câu hỏi. Lần sau hạt nằm **lệch về một phía**, có vạch và chữ "giữa" để thấy nó không ở giữa: nguồn ở gần kéo mạnh hơn, nên
hạt đi về phía đó. Lúc mới mở Studio, và sau phím **R**, câu "ở chính giữa" luôn ra trước. (Mở bằng `--seed` khác thì thứ tự khác.)

## 10 phút
5. Trước khi bấm **E** lần nữa, hỏi: "Nếu chỉ một nguồn mạnh gấp đôi thì sao?" Rồi bấm. Mũi tên của nguồn kia giữ nguyên chiều dài: chỉ một điều đã đổi. Bấm **V** để nhân đôi nguồn bên kia và so sánh.
6. Bấm **E**: hạt **bay từ ngoài vào**, qua đúng điểm giữa rồi bay ra, lặp lại mãi. "Ở giữa lực bằng 0 rồi, sao nó không dừng?"
7. Bấm **E**: đưa tay dời hạt thử. Cho hai em tìm chỗ mũi tên trắng ngắn nhất, rồi giải thích vì sao ở đó.
8. Bấm **E** để về Khám phá, rồi **E** lần nữa để hỏi câu kia. Hỏi lớp: "Lần này hạt nằm ở đâu, so với lần trước?" (Ở giữa, hay lệch về một
   phía.) Hai tay gần nhau quá thì máy còn dời nguồn ra xa cho dễ thấy, và dưới cùng của tường ghi "dời hai nguồn" (hay "đặt cả hai nguồn", nếu tay đã rời tường). Tay ở sát mép thì có thể chỉ một nguồn bị dời: "dời một nguồn".

Ở câu hạt lệch, thứ tự các trang là: hạt lệch và mũi tên tổng của nó; đặt hạt về chính giữa, tổng = 0; hạt bay qua điểm giữa; tự dời hạt thử.

**Quan sát mong đợi:** ở chính giữa hai nguồn bằng nhau, mũi tên tổng biến mất. Lệch khỏi giữa một chút **trên đường nối hai nguồn**, mũi tên tổng chỉ về nguồn gần hơn. Lệch sang hai bên đường nối thì mũi tên tổng chỉ ngược về đường nối.

**Hiểu lầm hay gặp:** "Lực bằng 0 nghĩa là vật phải đứng yên." Bước 6 cho thấy ngược lại: đúng lúc lực bằng 0, hạt đang bay **nhanh nhất** và cứ bay tiếp. Lực bằng 0 nghĩa là vận tốc không đổi lúc đó. Nếu học sinh hỏi sao sau đó hạt chậm lại: ra khỏi điểm giữa, hai lực không còn ngược chiều hẳn nên tổng khác 0 và kéo hạt về lại.

**Câu hỏi phân biệt hiểu với đoán:** "Hạt ở gần nguồn trái, nhưng nguồn phải mạnh hơn. Em cần biết thêm điều gì để nói nó đi về đâu?" Trả lời hiểu bài: phải so độ lớn hai mũi tên **tại chỗ hạt đứng**, cả độ mạnh lẫn khoảng cách. Trả lời đoán: chỉ nhìn một trong hai.

## Điều khiển
| | Bàn tay | Chuột |
|---|---|---|
| Tạo nguồn | giơ bàn tay | di chuột trên hình |
| Nguồn mạnh hơn khi khám phá | chụm ngón cái và ngón trỏ | giữ nút trái, hoặc **C** |
| Nguồn thứ hai | tay thứ hai | nút phải (hoặc **P**) ghim nguồn đầu, rồi dời chuột |
| Đổi nguồn được nhân đôi | nút **V** trên laptop | nút **V** |

## Mô hình đơn giản hóa ở đâu
- Mỗi nguồn hút theo quy luật giảm dần theo khoảng cách, có làm mềm ở sát tâm để không có số vô hạn. Đây là trường lực lý tưởng, **không phải** lực của bàn tay, và chụm tay không phải là đo khối lượng.
- Mũi tên, câu trả lời và đường bay của hạt thử tính từ đúng công thức đó, không có ma sát.
- Các đốm sáng thì có thêm phần cho đẹp: chúng được kéo về chỗ cũ, bị cản, xoay quanh tay và già đi. Đừng dùng đốm sáng để đo.
- Chiều dài mũi tên được phóng to cho dễ nhìn, và cùng **một tỉ lệ cho cả câu hỏi**, từ lúc hỏi tới bước cuối. Sát một nguồn, lực lớn gấp nhiều lần nên mũi tên không đủ chỗ: nó bị cắt ngắn và có **hai vạch ngang** ở chỗ cắt.
- Mới có một tay (hoặc chưa có tay nào) khi bấm **E**: Studio tự đặt nguồn còn thiếu ở phía đối diện. Tay vừa rút ra (chưa quá
  tám giây) thì máy đặt lại nguồn ở chỗ tay vừa rời; nếu lúc cuối chỉ còn một tay thì máy thêm một nguồn nữa. Hai nguồn quá gần nhau hoặc quá sát mép
  thì máy dời một hoặc cả hai; mạnh khác nhau thì máy chỉnh cho bằng nhau. Khi đó dưới cùng của tường ghi "Ví dụ dựng lại: …" và nói đã đổi gì, vì
  hình không còn đúng như lớp vừa làm; laptop ghi thêm vì sao, cho giáo viên.
