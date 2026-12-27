# Buổi đo đầu tiên: làm theo thứ tự này

**Mới thử bằng thiết bị giả lập trên Linux, chưa có phòng thật nào.** Bản ngắn, dùng tại chỗ. Chi tiết và lý do: `docs/HARDWARE_RUNBOOK.md`. Cách quay phim đo độ trễ: `docs/LATENCY_MEASUREMENT.md`.

Gõ mọi lệnh trong **PowerShell**, tại thư mục của kho. `--webcam 1` và `--display 1` chỉ là ví dụ: dùng số tìm được ở bước 0. Không bước đo nào cần Penumbra. Đừng mở nó trước bước 7.

## 0. Ở nhà, hôm trước (30 phút)

Cài vào môi trường riêng, không đụng tới Python khác trên máy. Cần mạng, tải khoảng 135 MB, chiếm khoảng 500 MB:
```powershell
py -3.11 scripts\setup_desktop.py
```
Không có Python 3.11 thì cài từ python.org trước. Dòng sau phải gõ lại trong **mỗi** cửa sổ PowerShell mới:
```powershell
$env:Path = "$PWD\.venv-desktop\Scripts;$env:Path"
```
Kiểm tra máy. Lệnh này không mở camera, không chiếu gì, không ghi tệp nào:
```powershell
python -m livewall doctor
```
Rồi thử webcam và màn hình thứ hai (TV hoặc màn hình HDMI cũng được, chọn "Extend"):
```powershell
python -m livewall doctor --webcam 1 --display 1 --frames 300 --show
```
- Lệnh hỏi vài câu ngay trên màn hình. Bấm chuột vào cửa sổ đó rồi trả lời `y` hoặc `n`.
- Dòng `FAILED`: làm theo câu sau dấu `->` rồi chạy lại. `unavailable` nghĩa là **không biết**, không phải là tốt. Ở nhà, `incomplete` với 0 `failed` là kết quả tốt nhất có thể.
- Dưới 55 khung/giây: thêm đèn, đổi cổng USB, đóng chương trình khác. Vẫn dưới thì thêm `--width 960 --height 540` vào mọi lệnh mở webcam, trừ `lesson` (lệnh này không nhận).
- Điện thoại: quay thử 5 giây ở 240 khung/giây, tắt HDR, chép tệp gốc qua cáp.

**Mang theo:** laptop và sạc, cáp HDMI, webcam và chân máy, điện thoại và chân máy thứ hai, đèn LED có nút bấm và một mẩu giấy mờ, bóng cam 66 mm, băng dính, thước dây, 4 tờ A4 trắng. Cân bóng nếu có cân.

## 1. Dựng phòng (15 phút)

1. Tường trắng, xám hoặc xanh nhạt. Không vật nào khác màu cam, đỏ, vàng hay gỗ trong hình. Trong khung bốn dấu không có tranh ảnh, áp phích.
2. Tắt chỉnh méo (keystone), bật chế độ Game.
3. Dán 4 dấu ở góc hình chữ nhật 3 × 1,5 m. Đo **bốn cạnh và cả hai đường chéo**: đường chéo đều phải 3,354 m. Chỉ so hai đường chéo với nhau thì không thấy lỗi dán 2,70 m.
4. Dán thêm 2 dấu ở **giữa cạnh trái và giữa cạnh phải**, cao 0,75 m so với dấu dưới. Hai dấu này dùng để kiểm tra, không bấm khi hiệu chuẩn.
5. Từ đây không ai chạm vào webcam, máy chiếu và bàn. Đừng đổi tên thư mục của buổi đo trong `runs\`: lệnh tìm nó bằng tên.

## 2. Hiệu chuẩn, rồi kiểm tra ba cách

```powershell
python -m livewall calibrate --run new --webcam 1 --display 1
```
Bấm 4 dấu: dưới trái, dưới phải, trên phải, trên trái. `--run new` mở một thư mục mới trong `runs\` cho buổi này. Các lệnh sau dùng `--run last`. Lệnh bị lỗi thì đọc **dòng cuối**: nếu là "no visit was begun" thì chưa có thư mục mới, và `--run last` vẫn là buổi **trước**. Sửa, rồi gõ lại đúng lệnh này.
- **Ghi lại tên thư mục** mà lệnh in ra (dưới đây viết là `<buổi>`). Sau khi hiệu chuẩn lại, `--run last` là thư mục **mới**. Làm với phim cũ thì gõ `--run runs\<buổi của phim đó>`.
- Lệnh in bề rộng hình chiếu mà nó tính ra. Đo hình thật bằng thước: lệch quá 5 cm thì dấu hoặc số ghi bị sai.

**a. Hình chiếu có rơi đúng chỗ không** (24 chấm mà hiệu chuẩn chưa từng thấy):
```powershell
python -m livewall dot-check --run last --display 1
```
Tốt là khi lệnh ra kết quả (**không** có `NO RESULT`), **không** có dòng `MOVED` hoặc `NOT IN PLACE`, **không** có chữ `unlike the others`, và dòng `FOR AC-6.1` ghi `within the limit`.
- Có chữ `unlike the others`, dù chỉ ở một chấm: có thể webcam, máy chiếu hoặc bàn bị chạm giữa lúc đo, có người trong hình, hoặc có đèn, vật phản sáng cạnh chấm đó. Dọn chỗ đó rồi chạy lại lệnh này, kể cả khi ghi `within the limit`; đừng chép số lần này. Chạy lại mà vẫn đúng những chấm đó thì đó là kết quả: chép số, kèm ghi chú.
- Có `MOVED` hoặc `NOT IN PLACE`: hiệu chuẩn lại, kể cả khi ghi `within the limit`. Vẫn `NOT IN PLACE` dù không ai chạm vào gì: có thể ống kính webcam làm cong đường thẳng, hiệu chuẩn lại không sửa được. Ghi số đó và ghi chú như vậy.
- Chép vào báo cáo số `FOR AC-6.1` của hiệu chuẩn mà anh dùng tiếp, kể cả khi vượt. Các lần khác ghi vào phần đã làm lại. Dòng này không nói gì về mét: vẫn làm bước b và c.
- `NO RESULT`: thấy ít hơn 20 trên 24 chấm, hoặc ít hơn 4 trên 6 ở một góc. Không có số thì **không** phải là đạt. Lệnh ghi lý do của từng chấm.
- Số này là của một phòng và một cách đặt máy. Sang phòng khác, hoặc đã dời, xoay, zoom hay đổi chế độ hình của webcam hoặc máy chiếu: hiệu chuẩn lại và đo lại. Không gộp số của nhiều phòng, không chọn lần đẹp nhất.

**b. Mét có đúng không** (4 tờ A4 dán phẳng gần 4 dấu, hai tờ nằm, hai tờ đứng):
```powershell
python -m livewall scale-check --run last --display 1
```
Tờ giấy đặt gần dấu, không che dấu. **Trước hết lệnh phóng to bốn dấu và hỏi.** Nhìn khoảng hai giây rồi mới bấm (phím bấm trong giây đầu không được tính, bấm lại là được): `y` chỉ khi **mọi** chữ thập vàng nằm đúng giữa dấu của nó, `n` nếu có một cái lệch hoặc thiếu dấu. Sau `n`, kết quả là NOT OK: hiệu chuẩn lại. Đừng bấm `y` cho nhanh, vì phần đo giấy phía sau không thấy được lỗi này. Mắt thấy rõ lệch 2 cm, còn 1 cm thì không chắc, nên vẫn cần bước c. Kết quả phải là OK ở **cả hai** chiều. Một phòng đạt chưa phải là AC-6.6: tiêu chí cần ba phòng. Xong thì gỡ các tờ giấy.

**c. Vị trí có đúng không.** Làm ngay bây giờ:
```powershell
python -m livewall app --projector --run last --display 1
```
Giữ bóng yên trước mỗi dấu phụ hơn 1 giây, sát tường, đọc tọa độ trên laptop và ghi lại. Phải gần `0, 0.75` và `3, 0.75`. Lệch ra phía ngoài 1 đến 2 cm là bình thường, vì tâm bóng nằm trước tường. Quá 3 cm thì tìm nguyên nhân rồi hiệu chuẩn lại (3 cm là mức tôi đề nghị, chưa phải tiêu chí). Nhấn `q`. Dòng cuối `for compare: …` có thể bảo ghi lại: ở bước này bỏ qua, vì lần này không có phim.

Cần cả ba, vì mỗi cách bỏ sót một thứ (phần lớn đã thử bằng mô phỏng, phần còn lại suy ra từ hình học):

| Lỗi | a. `dot-check` | b. `scale-check` | c. giữ bóng ở dấu |
|---|---|---|---|
| webcam bị xoay 1 độ | thấy | thấy, **nếu anh trả lời đúng** câu hỏi về chữ thập | thấy |
| máy chiếu bị dịch | thấy | **không thấy** | **không thấy** |
| dấu cách nhau 2,70 m mà ghi 3 m | **không thấy**, in 0,02 cm | thấy | **không thấy**: hai dấu phụ nằm trên chính hai cạnh đó, nên vẫn đọc ra 0 và 3 |
| cả bàn bị đẩy ngang 20 cm | **không thấy**, in 0,02 cm | thấy, **nếu anh trả lời đúng** câu hỏi về chữ thập | thấy |

Lỗi khoảng cách giữa các dấu chỉ `scale-check` và thước dây thấy được.

Nghi bàn bị xê dịch bất cứ lúc nào: làm lại bước c. Lệch thì hiệu chuẩn lại.

## 3. Độ trễ (AC-6.2, AC-6.3)

```powershell
python -m livewall app --g2g --run last --webcam 1 --display 1
```
1. Đặt LED cạnh hình chiếu, ngang độ cao ô sáng, webcam và điện thoại đều thấy. Đèn nhỏ thì che giấy mờ để vùng sáng rộng khoảng 4 cm. Trong mô phỏng, đèn rộng 2,4 cm không lần nào ra `COMPLETE`.
2. Mở lệnh. LED **tắt**, kéo khung quanh LED, Enter, đợi dòng "ready for a press".
3. Nhấn `n` để đếm lại từ 0. Bắt đầu quay ở 240 khung/giây, LED và ô sáng cùng nằm trong hình.
4. Bấm lần đầu trong 3 giây đầu của phim. Bấm **ít nhất 55 lần**, nhịp không đều: hai lần cách nhau ít nhất 0,5 giây, ở giữa LED tắt ít nhất 0,3 giây. Tự đếm.
5. Dừng quay, nhấn `q`. Chép tệp gốc vào thư mục `runs\<buổi>`, rồi:
```powershell
python -m livewall g2g --run last --video runs\<buổi>\film1.mp4 --presses 55
```
Lệnh hỏi hai khung: một khung **sát mép LED**, một khung nằm trong ô sáng trên tường. Nó có thể chạy vài phút mà không in gì. Báo "draw the region tightly": gõ lại đúng lệnh và vẽ khung LED sát hơn. Kết quả cũ vẫn còn.

| Lệnh nói | Nghĩa là | Làm gì |
|---|---|---|
| `COMPLETE` | đủ dữ liệu, dù đạt hay trượt | giữ tệp kết quả; chỉ xóa phim khi đã có người xem lại |
| `NOT A GATE RESULT YET` | còn điều chưa rõ, lệnh nói rõ điều gì | giữ phim, làm theo câu đó. Có câu "too evenly spaced": bấm quá đều tay, quay lại với nhịp không đều |
| `FILM AGAIN` | bỏ quá 10 % số lần bấm, hoặc không đủ 50 lần | quay lại, giữ cả phim cũ |
| `REFUSED` | chưa đo được từ phim này | giữ phim, đọc lý do: có khi chỉ cần gõ lại với `--capture-fps 240` hoặc vẽ lại khung |

Trễ hơn 60 ms là một **kết quả**, không phải buổi đo hỏng.

**So chế độ Game bật và tắt.** Tắt chế độ Game, chạy lại đúng hai lệnh trên với phim mới. `--run last` tự đánh số tệp thứ hai. Máy không biết chế độ nào đang bật: tự ghi vào bảng. Sau đó đặt máy chiếu về chế độ chọn dùng và **chạy lại `dot-check`**, vì đổi chế độ có thể làm hình dịch hoặc co lại. Giữ số trung vị (median) của chế độ đã chọn cho bước 4.

## 4. Vòng xanh quanh bóng và nhật ký vị trí (AC-6.4)

Thay 62 bằng số trung vị của bước 3. **Mỗi chuyển động là một lần mở lệnh và một phim riêng:**
```powershell
python -m livewall app --projector --run last --display 1 --motion-to-photon-ms 62
```
Thiếu `--motion-to-photon-ms` thì lệnh dùng 60 ms **giả định** và nói rõ như vậy. Sai 10 ms là vòng lệch 3 cm khi bóng bay 3 m/s. Số "ms p50, p95" in ở cuối là thời gian máy tính xử lý một khung hình, không phải độ trễ từ camera tới tường.

1. **Đung đưa bóng đều tay:** vòng đi sau bóng là số trễ đặt quá nhỏ, đi trước là quá lớn. Lớn quá nhiều thì vòng gần như biến mất.
2. **Ba loại chuyển động để so với phim:**
   - con lắc: giữ yên rồi mới thả, vung mỗi bên ít nhất 10 cm;
   - lăn đi **rồi lăn về**;
   - ném: 3 đến 4 cú mỗi phim, làm nhiều phim cho đủ 10 cú.

   Trước mỗi cú ném hoặc lăn, **vẫy bóng qua lại 3 đến 4 giây**. Thiếu bước này, khoảng hai phần ba số phim chỉ có cú ném bị từ chối (mô phỏng).
3. **Thứ tự mỗi lần:** mở lệnh → làm máy thật bận một giây, **một lần**, khi bóng ở ngoài khung hình webcam (mở một chương trình nặng) → bấm quay → chuyển động → dừng quay → `q`.
4. **Điện thoại:** trên chân máy, cách webcam không quá 10 cm, thấy đủ 4 dấu, 240 khung/giây, dưới một phút, không ai chạm vào.
5. **Sau mỗi lần `q`, làm ngay hai việc:**
   - Đọc dòng cuối cùng, `for compare: …`. Nó chỉ xét thời gian trong nhật ký, chưa xét phim:

     | Dòng ghi | Làm gì |
     |---|---|
     | `usable as far as its times go` | dùng được, xét riêng về thời gian |
     | `better once more` hoặc `record again now`, **có** "between … s before the app ended" | anh có quay phim đúng lúc đó không? Có: quay lại cả phim lẫn nhật ký. Không: thời gian trong nhật ký vẫn tốt |
     | `record again now`, không nói lúc nào | ghi lại ngay, làm theo lý do ghi ở đó. Lý do là "the smallest wait …": lần làm bận chưa đủ nặng, mở hai, ba chương trình nặng cùng lúc rồi ghi lại. Chỉ hiệu chuẩn lại với hình nhỏ hơn nếu lần thứ hai vẫn vậy |

     Nếu dòng tóm tắt phía trên có "this computer was slower than the camera" thì máy quá bận suốt buổi, dù dòng cuối ghi gì: tắt chương trình khác, hoặc hiệu chuẩn lại với hình nhỏ hơn, rồi ghi lại.

     "The app ended" là lúc nhấn `q`, nên nhấn `q` ngay sau khi dừng quay và nhớ phim dài bao nhiêu giây. Dòng này là lời báo sớm, không phải kết luận: nếu máy bận đúng lúc webcam mất bóng thì nó báo nhẹ hơn thực tế.
   - Ghi vào bảng nhật ký nào đi với phim nào. Lệnh in tên nhật ký (`positions3.csv`); đặt tên phim cùng số (`roll3.mp4`). `positions1.csv` thường là lần giữ bóng ở hai dấu phụ, không có phim.

**Ngay tại phòng, làm trọn bước 5 cho một phim ngắn trước khi quay cả loạt.** Trong lần tổng duyệt, ba nhật ký chỉ bị từ chối sau khi đã bấm đủ 200 lần.

## 5. So phim với nhật ký

Phim đầu tiên làm tại phòng, các phim sau làm ở nhà được: không cần webcam hay máy chiếu. Phim và nhật ký phải của **cùng một lần** mở lệnh, hiệu chuẩn của cùng buổi:
```powershell
python -m livewall compare --video runs\<buổi>\roll3.mp4 --log runs\<buổi>\positions3.csv --calib runs\<buổi>\room1.json
```
1. Bấm 4 dấu ở đầu phim, rồi 4 dấu ở cuối phim.
2. Đánh dấu **mọi** đoạn mắt thấy bóng, kể cả đoạn khó và đoạn mà dòng `for compare` vừa nêu. Bỏ bớt đoạn khó làm kết quả đẹp giả; báo cáo có ghi phần phim đã chọn.
3. Bấm tâm bóng ở 200 khung hình, khoảng 20 phút. **Phóng to trước mỗi lần bấm** (phím `+` hoặc con lăn): cửa sổ thu nhỏ làm mỗi lần bấm lệch nửa điểm ảnh. Nghỉ bằng `q`; gõ lại đúng lệnh đó để làm tiếp.
4. Niêm phong. Chỉ lúc này lệnh mới mở nhật ký.

Một phim, một nhật ký, một kết quả. Không lấy trung bình nhiều phim. Kết quả là sai lệch **vị trí**, không phải độ trễ: một độ trễ đều nằm trong "offset". Độ trễ xem ở bước 3.

## 6. Sao lưu và ghi chép

Để mọi phim trong `runs\<buổi>`: thư mục này không bao giờ lên GitHub. Chép cả thư mục đó sang ổ khác. Chép `reports\HW_TEMPLATE.md` thành `reports\HW_<ngày>.md` rồi điền. Ô không đo được thì để trống và ghi lý do. Phim và ảnh **không** đưa lên GitHub.

## 7. Bài học (khi đã đo xong)

```powershell
python -m livewall lesson --run last --display 1 --motion-to-photon-ms 62
```
Kịch bản cho người dạy: `docs/BAI_HOC_DINH_QUY_DAO.md`. Tập trước ở nhà, không cần thiết bị nào:
```powershell
python -m livewall lesson --example
```
**Xem lại đúng chỗ trên tường** (tùy chọn, sau khi mọi phép đo đã dừng):
```powershell
python -m livewall replay --log runs\<buổi>\positions5.csv --calib runs\<buổi>\room1.json --display 1 --on-wall 0,0.75,3,0.75 --run last
```
Thay 5 bằng số nhật ký của một cú ném. Lệnh hỏi trong PowerShell có được che màn hình máy chiếu không: gõ `y` rồi Enter (`lesson` cũng hỏi như vậy). Sau đó nó chiếu hai chữ thập lên hai dấu phụ. Bấm `1` (hoặc `a`) nếu chữ thập 1 đúng dấu, `2` (hoặc `k`) nếu chữ thập 2 đúng, `n` nếu không. Thiếu một câu "đúng" thì chỉ có sơ đồ trong khung. Chữ thập lệch: hiệu chuẩn lại. **Đừng xê máy chiếu cho khớp**, vì khi đó chữ thập đúng mà đường bay vẫn lệch. Đoạn xem lại bắt đầu ở trạng thái dừng: phím cách để chạy, `q` để thoát.

## Khi có trục trặc

| Thấy gì | Vì sao | Làm gì |
|---|---|---|
| "No module named 'cv2'" (hoặc `numpy`), hoặc "The window needs the GUI build of OpenCV" | cửa sổ PowerShell mới, chưa gõ dòng `$env:Path` (Windows cũng có thể báo "Python was not found") | gõ dòng đó ở bước 0, rồi gõ lại lệnh; vẫn lỗi thì chạy lại `scripts\setup_desktop.py` |
| Webcam mở rất lâu hoặc báo lỗi | trình điều khiển camera của Windows | `$env:OPENCV_VIDEOIO_PRIORITY_MSMF=0` rồi thử lại trong cùng cửa sổ |
| Hình hiện trên laptop thay vì máy chiếu | sai số màn hình | `doctor --display 1 --show`; sau đó `--display 2` hoặc `--display-pos=X,Y` |
| Laptop có hình mà tường đen | `b` đang bật, hoặc cửa sổ máy chiếu không vẽ | nhấn `b`; vẫn đen thì `q` rồi gõ lại lệnh |
| Hình không phủ kín, bị cắt mép | tỉ lệ phóng to hoặc chế độ máy chiếu | đặt độ phân giải gốc, rồi hiệu chuẩn lại |
| Phím số không có tác dụng | bàn phím đang để tiếng Việt | dùng phím chữ thay thế mà lệnh ghi bên cạnh, hoặc đổi sang bàn phím tiếng Anh |
| Lệnh nói máy chiếu đang được dùng | một lệnh LiveWall khác còn chạy | kết thúc lệnh mà câu đó nêu tên |
| calibrate không thấy ánh sáng máy chiếu | phòng quá sáng, ống kính bị che, sai màn hình | giảm sáng, kiểm tra màn hình, gõ lại lệnh |
| dot-check: `MOVED` hoặc `NOT IN PLACE` | webcam hoặc máy chiếu đã dịch, xoay, hoặc đổi chế độ | hiệu chuẩn lại; vẫn `NOT IN PLACE` thì xem bước 2a |
| dot-check: `unlike the others`, có hoặc không có `OVER THE LIMIT` | có thứ bị chạm giữa lúc đo, có người trong hình, đèn hoặc vật phản sáng | dọn chỗ đó, chạy lại dot-check; vẫn đúng những chấm đó thì đó là kết quả |
| dot-check: `NO RESULT` | thấy chưa đủ 20 trên 24 chấm, hoặc một góc hình thiếu chấm: phòng sáng, có người đứng che, ảnh tới chậm | giảm sáng, tránh ra, làm theo câu lệnh in ra, rồi chạy lại |
| scale-check: `NOT OK`, `CHECK THE MARKS` hoặc `CANNOT TELL` | chữ thập không nằm trên dấu (webcam hoặc bàn đã xê dịch), dấu dán lệch, bấm góc giấy lệch, giấy không phẳng | chữ thập lệch: hiệu chuẩn lại. Còn lại: đo bốn cạnh và hai đường chéo; sửa dấu, hoặc hiệu chuẩn lại với số vừa đo, ví dụ `--marks-m 2.7,1.5` (dấu chấm cho số lẻ, dấu phẩy giữa hai số). Khi đó dấu phụ bên phải phải đọc ra 2.7, và ở bước 7 dùng `--on-wall 0,0.75,2.7,0.75` |
| dòng `for compare` bảo ghi lại | máy quá bận, camera bỏ mất ảnh, chưa làm máy bận một giây, hoặc tường màu gỗ, vàng, cam (dòng dưới về "ball's colour") | xem bảng ở bước 4.5 |
| scale-check: "Overexposed" | giấy quá sáng trong hình | che ống kính máy chiếu, bật đèn phòng |
| "too much in the picture has the ball's colour" hoặc "too much of the ball's colour here" | cả hình là gỗ, gạch, vàng, cam hoặc đỏ; câu thứ hai cũng hiện khi lòng bàn tay ở sau bóng, hoặc bóng ở xa tường | trước hết cầm bóng bằng đầu ngón tay, sát tường. Vẫn vậy thì xoay camera để có một mảng tường trơn từ một phần ba hình, hoặc treo ga trải giường màu trắng |
| Vòng xanh không hiện | tường vàng, cam, gỗ; lòng bàn tay ở sau bóng; bóng ở xa tường; số `--motion-to-photon-ms` quá lớn | đổi tường, cầm bóng bằng đầu ngón tay, xem lại số trễ |
| Vòng xanh bám vào vật khác | có vật thứ hai màu cam | cất vật đó đi |
| "… is there already and is not overwritten" | tên tệp đã dùng | đó là bảo vệ dữ liệu: dùng `--run last` hoặc tên mới, đừng xóa tệp cũ |
| Lệnh tắt giữa chừng khi đo độ trễ | mất điện, rút cáp | các lần bấm đã ghi nằm trong tệp `*.unfinished.json`; giữ lại |
| compare: "… is it the log of this film" hoặc "this is not the log of this film" | nhầm nhật ký của lần khác | xem bảng phim và nhật ký đã ghi ở bước 4, gõ lại lệnh với đúng nhật ký: 200 lần bấm vẫn dùng được. Nhật ký đã đúng mà vẫn vậy: xem lại 4 dấu và các lần bấm; nếu tất cả đều đúng thì đó có thể là sai lệch thật của hệ thống, giữ báo cáo |
| g2g hoặc compare: "cannot read …" | phim chưa chép xong | chép lại tệp gốc |
| compare không tìm được độ lệch giờ | chỉ có lăn một chiều hoặc con lắc đều | quay lại, có vẫy tay trước hoặc đổi chiều |
| "Chưa đủ dữ liệu" trên tường | đỉnh rơi vào đoạn mất bóng, hoặc không phải bóng bay tự do | đọc dòng thứ hai, ném lại; đừng đoán hộ |

## Quay về bản chỉ có phần đo

Nếu bản mới làm hỏng việc gì, dùng bản `1db01e71`: có hiệu chuẩn, `scale-check`, đo độ trễ, nhật ký vị trí, `doctor` và chống ghi đè. Bản này chưa có `dot-check`, `compare`, bài học và Penumbra. **Chuẩn bị ở nhà**, vì cài đặt cần mạng.
```powershell
git worktree add ..\live-wall-do 1db01e71
```
Vào thư mục `..\live-wall-do` rồi làm lại bước 0. Thư mục cũ và mọi kết quả trong `runs\` giữ nguyên. Số "AC-6.1" mà `calibrate` của bản này in ra **không** phải là AC-6.1.

Ở bản này `scale-check` **không hỏi** về chữ thập và vẫn in OK khi webcam hoặc bàn đã xê dịch: tự nhìn bốn chữ thập vàng, và luôn làm bước c. Không lệnh nào của bản này báo máy chiếu bị dịch, và hai lệnh đo có thể chạy cùng lúc. Kết quả mới nằm trong `..\live-wall-do\runs`: chép ra trước khi bỏ thư mục đó.
