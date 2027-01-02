# Bản thử 0.9 của LiveWall Studio, để gửi cho người thử

**Đây là bản thử, chưa phải bản chính thức.** Anh duyệt đăng công khai ngày 02/01/2027, tag `studio-v0.9.0`, ghi là pre-release. Trang này nói bản thử có gì, đã chạy thử thế nào, và điều gì chỉ máy chiếu thật mới trả lời được. Bản trước nó, chạy bằng lệnh và dành cho buổi thử của riêng anh: [UNG_VIEN_R6.md](UNG_VIEN_R6.md).

## 1. Người thử nhận gì

- Một tệp `LiveWall-Studio-0.9.0-Setup.exe`, 121 MB, sau khi cài là 532 MB. Không cần Python, Git, quyền quản trị hay mạng: Python, mọi gói và hai model đi kèm.
- [HUONG_DAN.md](HUONG_DAN.md): cài, kiểm tra với máy chiếu, chơi một bài, gửi lại kết quả. Chương trình mở được đúng trang đó bằng nút **Hướng dẫn**.
- Trong chương trình, mục **Kiểm tra với máy chiếu** dẫn qua mười bước và đo tốc độ, rồi ghi một tệp `Ket-qua-….html` để người thử gửi lại. Nó thay cho một phiếu điền tay.

Lấy tệp cài, không cần tài khoản: https://github.com/vansyson1308/live-wall/releases/tag/studio-v0.9.0. Đó đúng là tệp đã qua ba lượt thử ở mục 2, SHA-256 `7c883538…ceaa3d9`. Bản dựng của mỗi lần sửa sau này: trang Actions, workflow `studio-package`, mục Artifacts (phải đăng nhập GitHub).

| | |
|---|---|
| Số của chương trình, ở dòng "Bản Studio" của `--doctor` và trong tệp kết quả | `0e96f36cf297` |
| Gói Python | `scripts/studio.lock`, như vòng 6 |
| Làm ra bằng | `packaging/windows/build.py`, `packaging/windows/studio.iss`, `.github/workflows/studio-package.yml` |

## 2. Đã chạy thật trên Windows

Máy của GitHub: Windows Server 2025, 4 nhân, màn hình thứ hai là màn hình **ảo**. `tools/check_package.py` làm như một người mới nhận tệp: cài, mở bằng lối tắt, bấm chuột và gõ phím thật, và nhìn vào điểm ảnh của cả hai màn hình.

| Lượt | Laptop | Máy chiếu (ảo) | Kết quả |
|---|---|---|---|
| vẽ bằng CPU | 1024 × 768 | 1920 × 1080 | mọi bước đạt: mười bước của mục kiểm tra, rút rồi cắm lại màn hình, đo tốc độ, tệp kết quả, mở không có webcam, gỡ sạch |
| OpenGL do CPU tính (Mesa) | 1024 × 768 | 1920 × 1080 | như trên, đạt cả |
| OpenGL do CPU tính, laptop phóng chữ 150 % | 1920 × 1080 | 1024 × 768 (4:3) | mọi bước đạt, trừ ba bước về dây không thử ở lượt này |

Ở cả ba lượt:
- Không màn hình nào bị phủ trước khi bấm "Đúng, chiếu đi", và hình tới đủ bốn góc.
- Windows ghi lại mọi kết nối mạng của chương trình: **không có kết nối nào**, kể cả khi hai model nhìn tay và dáng người chạy 40 giây mỗi cái. Kết nối thử duy nhất là của chính bài kiểm, để chắc rằng việc ghi có hoạt động.
- Nhật ký không có lỗi, và tệp kết quả không có tên người hay tên máy.

**Tốc độ trên các máy này lúc đạt lúc không** (không có card đồ họa, mỗi lần chạy là một máy khác): ba bài đầu với tường 1920 × 1080, mỗi bài một lượt 30 giây, vẽ bằng CPU 24 đến 49 hình/giây, OpenGL do CPU tính 26 đến 32, mốc là 30. Số này không nói gì về một laptop có card đồ họa.

Hai lượt soát độc lập đọc mã và tìm ra 25 lỗi, đã sửa hết và có test giữ. Nặng nhất: bấm đúp thì qua luôn câu hỏi trước khi chiếu; Windows tự tắt màn hình giữa lúc đo; một lỗi giữa chừng làm mất mọi bước đã làm. Driver đồ họa làm chương trình tắt ngang thì lần mở sau máy tự vẽ bằng CPU.

## 3. Chỉ máy thật mới trả lời được

Chưa ai chạy bản này với: máy chiếu, card đồ họa, webcam, người chơi, laptop Windows 10 hoặc 11 của một người bình thường.

| Câu hỏi | Ai trả lời |
|---|---|
| Có giữ được 30 hình/giây ở ba bài đầu không | mục đo tốc độ trong tệp kết quả |
| Độ trễ nhìn thấy giữa chuột và ánh sáng | bước "Ánh sáng đi theo chuột". Phần trễ của máy chiếu không phần mềm nào tự thấy |
| Chữ và màu có đọc được từ cuối phòng | bước "Màu và chữ nhỏ" |
| Rút và cắm lại dây HDMI thật | ba bước về dây |
| Người lạ có tự chơi hết một bài không | câu hỏi ở cuối hướng dẫn |
| Bàn tay qua webcam trong phòng có máy chiếu | chưa nằm trong lượt thử này, chỉ người lớn đã đồng ý |

## 4. Giới hạn đã biết

- Tệp cài **chưa có chữ ký số**: Windows sẽ cảnh báo, có máy của trường sẽ chặn hẳn. Chữ ký số phải mua.
- Kho mã công khai theo Apache 2.0: ai cũng được dùng, sửa và bán lại.
- Máy không có OpenGL 3.3 thì vẽ bằng CPU: thô hơn, và cảnh 2 có thể dưới 30 hình/giây.
- Bốn bài còn lại vẫn ghi là thử nghiệm. Các chỗ yếu khác: [HANDOFF.md](../HANDOFF.md), mục A5.
- Chưa có nghiên cứu nào cho biết các bài này giúp học tốt hơn.

## 5. Trước khi gọi là bản chính thức

- [ ] Tệp kết quả từ ít nhất ba laptop và ba máy chiếu khác nhau, không mục nào hỏng ở hồ sơ chuột
- [ ] Ít nhất một người chưa từng thấy chương trình đi hết một bài mà không cần hỏi
- [ ] Anh duyệt bản chính thức
