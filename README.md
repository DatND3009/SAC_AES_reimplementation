# Chạy thí nghiệm SAC + AES

## Kaggle

Mở `kaggle.ipynb` trên Kaggle, bật Internet và thay `REPO_URL` bằng URL GitHub
public của repo. Chạy các cell theo thứ tự. Ở cell chọn thí nghiệm, chỉ để một
dòng không có dấu `#`: cell kế tiếp sẽ lần lượt chạy SAC và SAC+AES cho tổ hợp đó.

## Chạy bằng terminal

```bash
pip install -r requirements.txt
python train.py --env hopper --mode abrupt --algorithm sac --seed 1
python train.py --env hopper --mode abrupt --algorithm sac_aes --seed 1
```

Lựa chọn cho `--env`: `halfcheetah`, `hopper`. Lựa chọn cho `--mode`: `steady`,
`abrupt`, `linear`, `periodic`, `mixed`. Dùng `python train.py --help` để xem các
tham số khác.

## Kết quả

Mỗi run lưu tại `results/<environment>/<mode>/<algorithm>/seed_<seed>/` trong
thư mục repo. Trên Kaggle, đường dẫn mặc định là
`/kaggle/working/sac_aes_project/results/`. Mỗi thư mục có `config.json`,
`history.json` và `summary.json` chứa AUC chưa chuẩn hóa. `history.json` được
cập nhật sau mỗi lần đánh giá; `summary.json` được ghi khi run hoàn tất.

Các run độc lập, không cần kết quả steady. Thư mục run đã tồn tại sẽ không bị
ghi đè: đổi `--seed` hoặc di chuyển/xóa kết quả cũ trước khi chạy lại cùng tổ hợp.
Để giữ kết quả sau khi phiên Kaggle kết thúc, lưu output của notebook hoặc tải
thư mục kết quả về.
