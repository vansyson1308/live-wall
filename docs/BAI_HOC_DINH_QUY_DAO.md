# Hai bài học trên tường: "Đoán đỉnh quỹ đạo" và "Con lắc nhanh nhất ở đâu?"

Kịch bản cho người dạy, mỗi bài khoảng 10 phút. Không cần mạng, điện thoại, Penumbra hay máy chiếu thứ hai.

**Mới thử bằng camera mô phỏng.** Người lớn tự chạy trọn một lượt trước. Trẻ em chưa tham gia ở giai đoạn này (M6).

## Chuẩn bị (cho cả hai bài)
- Hiệu chuẩn xong trong buổi này: `docs/BUOI_DO.md`, bước 0 đến 3.
- Xem thử trước ở nhà, không cần thiết bị:
```powershell
python -m livewall lesson --example
```
- Hai màn hình có việc khác nhau: tường chỉ có hình cho lớp; phím, cảnh báo và tên tệp nằm trên laptop. **Hãy nhìn cả tường**, đừng chỉ nhìn laptop.
- Mỗi lần ghi chỉ ném **một** cú. Không ném thử khi camera đã bật: máy có thể chọn nhầm lần ném thử.

## Bài 1. "Đoán đỉnh quỹ đạo"

```powershell
python -m livewall lesson --run last --display 1 --motion-to-photon-ms 62
```
Thay 62 bằng số đã đo ở bước 3. **Đừng bỏ trống:** độ trễ khai sai làm vận tốc đo sai, và máy sẽ không chịu nói vận tốc. Gõ `y` khi lệnh hỏi có dùng máy chiếu không.

**1. Đoán**
- Nói: "Cô/thầy sắp ném bóng. Theo các em, điểm cao nhất sẽ ở đâu?"
- Làm: bấm chuột vào chỗ cả lớp chọn (bấm lại để đổi), rồi nhấn Enter. Từ lúc này không sửa được nữa. Trên tường chưa hiện gì, để điểm đoán không ảnh hưởng tới người ném.

**2. Ném**
- Làm: đợi vòng sáng bám vào bóng rồi mới ném. Ném **dọc theo tường**, sát tường, không về phía camera. Bóng rơi xong thì nhấn `q`.
- Nói: "Máy chỉ ghi lại những chỗ nó thật sự nhìn thấy bóng."

**3. Chọn đoạn bay** (chỉ hiện trên laptop)
- Làm: xem đường vàng có đúng là cú ném không. `n`: đoạn khác; phím mũi tên: sửa hai đầu. Enter: chiếu cho lớp.

**4. Xem lại**
- Làm: nhấn phím cách. Hình chạy chậm bốn lần và tự dừng ở điểm cao nhất đo được.
- Hỏi: "Ở đỉnh, bóng có dừng lại không?" Để các em tranh luận rồi mới nhấn phím cách.
- Nói: "Vận tốc thẳng đứng gần bằng 0, nhưng bóng vẫn đang bay ngang. Vì vậy bóng không đứng yên."
- Nhấn phím cách để bóng rơi tiếp. Cuối cùng hiện khoảng cách tới điểm đoán.
- Nói: "Dấu ± nghĩa là máy chỉ biết chính xác đến chừng đó."

**5. Thêm: "Nếu trọng lực yếu hơn?"**
- Nhấn `g`. Hỏi: "Nếu trọng lực yếu hơn thì từ đây bóng bay thế nào?" Để lớp đoán, rồi nhấn phím cách.
- Nói: "Đường nét đứt màu hồng là mô phỏng, không phải số đo. Đường vàng và chấm trắng mới là số đo."
- Nhấn `g` lần nữa: Sao Hỏa, Mặt Trăng, rồi trở về lần ném. `t`: mô phỏng từ lúc ném (đường có thể ra khỏi sơ đồ).

**6. Lần nữa:** nhấn `c`. Hỏi: "Lần này các em có đổi điểm đoán không? Vì sao?"

## Bài 2. "Con lắc nhanh nhất ở đâu?"

```powershell
python -m livewall lesson --run last --display 1 --motion-to-photon-ms 62 --preset pendulum
```
- Treo bóng bằng **dây thật mảnh**, dây không chạy trước mặt bóng, cho đung đưa dọc theo tường. Kéo lệch khoảng 20 đến 40 độ, để vung **ít nhất ba lượt** rồi mới nhấn `q`.
- Hỏi: "Con lắc nhanh nhất ở bên trái, ở giữa hay ở bên phải?" Bấm vào phần cả lớp chọn, nhấn Enter, rồi mới thả con lắc.
- Khi các chấm trắng hiện ra, nói: "Hai chấm cạnh nhau luôn cách nhau cùng một khoảng thời gian. Chỗ nào chấm thưa nhất, tức là trong cùng thời gian ấy bóng đi được xa nhất?"
- Sau đó mới chiếu tốc độ ở ba chỗ. Nói: "Con số có thể lệch khoảng 0,2 m/s. Dự đoán của các em có khớp với điều đo được không?"
- Máy có thể nhận nhầm bàn tay đưa bóng theo hình cung (14 đến 44 % lần thử mô phỏng, tùy cách đưa tay). Người điều khiển phải nhìn xem đó có đúng là con lắc không.

## Khi tường hiện "Chưa đủ dữ liệu"
Nói: "Máy không nhìn đủ nên không đoán bừa. Nhà khoa học cũng làm như vậy." Đây không phải lỗi của học sinh. Đọc dòng thứ hai, rồi nhấn `c` để làm lại:

| Dòng thứ hai | Vì sao | Lần sau |
|---|---|---|
| "Không đo được bóng ở quanh đỉnh" | bóng bị che hoặc ra khỏi hình | đứng tránh ra, ném thấp hơn |
| "Đỉnh nằm ngoài sơ đồ" | ném quá cao hoặc quá lệch | ném thấp hơn, gần giữa khung |
| "Không đo được vận tốc ở đỉnh" | bóng tới đỉnh quá sớm sau khi rời tay, hoặc độ trễ khai sai | ném cao hơn: từ tay tới đỉnh ít nhất 30 cm; xem lại số ở `--motion-to-photon-ms` |
| "Đường đo được không giống bóng bay tự do" | chọn nhầm đoạn, bóng chạm vật khác, ném về phía camera | `p` chọn lại đoạn, hoặc ném lại |
| "Có đoạn không đo được bóng" | bóng bị che hoặc đi sau vật khác | dọn chỗ, đứng tránh ra |
| "Đoạn này quá ngắn" | bóng bay quá thấp | ném cao hơn một chút |
| "Máy chỉ kịp … hình mỗi giây" | máy chậm hoặc phòng tối | thêm đèn, đóng chương trình khác |
| "Giữa chưa rõ" (hoặc "Trái", "Phải") | dây hoặc tay che trước bóng, hoặc độ trễ khai sai | dây mảnh hơn, không chạy trước bóng; `p` để chọn lượt vung khác |
| "Con lắc vung quá nhẹ" / "quá rộng" | kéo lệch quá ít / quá nhiều | kéo lệch 20 đến 40 độ |
| "Chưa đủ dữ liệu để mô phỏng" | cú ném không đủ sạch để tính tiếp | `g` để trở về, hoặc `c` |

"Không ghi được lần này": đọc lý do trong cửa sổ lệnh, sửa, rồi nhấn `a` để làm lại với đúng dự đoán cũ.

## Phím

| Phím | Việc |
|---|---|
| phím cách | chạy, dừng, sang bước tiếp |
| `1` hoặc `f` / `4` hoặc `s` | tốc độ thật / chậm bốn lần |
| `r` | xem lại từ đầu |
| `b` | tắt, bật hình trên tường |
| `p` | chọn lại đoạn của cùng lần ghi |
| `c` | lần mới, với dự đoán mới |
| `q` | kết thúc |

## Những điều không nên nói quá
- Bóng bay cách tường 5 đến 30 cm thì đỉnh đo được lệch khoảng 5 cm, có khi 14 cm. Dấu ± **không** tính phần này (mô phỏng, camera cách tường 4 m).
- Đường nét đứt là mô hình bay phẳng, không có không khí. Nó không phải số đo và không được chấm điểm.
- Máy không đo năng lượng. Đừng suy ra năng lượng từ hai bài này.
