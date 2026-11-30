# SAC + AES

## Kaggle

Mở `kaggle.ipynb`, bật Internet và chạy các cell theo thứ tự. Cell chọn thí
nghiệm có 10 dòng; chỉ bỏ comment một dòng. Hai cell sau chạy lần lượt SAC và
SAC+AES. URL mặc định trỏ tới repo GitHub của dự án.

## Terminal

```bash
pip install -r requirements.txt
python train.py env=hopper drift=abrupt variant=sac seed=1
python train.py env=hopper drift=abrupt variant=sac_aes seed=1
```

`env`: `halfcheetah` hoặc `hopper`. `drift`: `steady`, `abrupt`, `linear`,
`periodic`, `mixed`. `variant`: `sac` hoặc `sac_aes`. Có thể ghi đè tham số
Hydra, ví dụ `sac.total_timesteps=1000000 sac.learning_starts=5000`.

## Kết quả

Mỗi run lưu tại `results/<environment>/<drift>/<variant>/seed_<seed>/`:
`run.json` chứa cấu hình, `evaluations.jsonl` chứa return đánh giá,
`summary.json` chứa AUC chưa chuẩn hóa sau khi hoàn thành, `final.pt` chứa
trọng số và trạng thái scheduler. Thư mục còn có TensorBoard logs. Các run
không cần kết quả steady và không ghi đè run đã tồn tại. Trên Kaggle, lưu
output hoặc tải thư mục `results` về trước khi phiên kết thúc.

## Nguồn

SAC và drift dựa trên portable release của tác giả tại commit
`44db8ef79061bf26a17f2b5f330c1ec5201e2e3c`, xem giấy phép trong
`sac_repro/LICENSE` và `sac_repro/LICENSE.cleanrl`. Release này là bản tái dựng có thể chạy; chính tác giả
ghi rõ cấu hình gốc và kết quả số trong paper chưa được khôi phục đầy đủ.
Horizon 1 triệu bước là lựa chọn tái dựng của release, không phải thông số
được xác nhận cho từng task trong paper. Wrapper gốc nhân `dof_frictionloss`;
nếu hệ số gốc bằng 0 thì kênh friction không đổi.
