import os
import pandas as pd

# Đường dẫn CSV cũ và thư mục chứa ảnh
paired_csv = "paired_same_view_filtered.csv"
DATA_ROOT = "images_3"
output_csv = "paired_existing_images_3.csv"

# Load CSV
df_pairs = pd.read_csv(paired_csv)

# Lấy danh sách file có trong thư mục
existing_files = set([f for f in os.listdir(DATA_ROOT) if f.lower().endswith(".png")])
print(f"Tìm thấy {len(existing_files)} file PNG trong thư mục {DATA_ROOT}.")

# Kiểm tra từng cặp
def exists_in_folder(row):
    return row['Image Index_no'] in existing_files and row['Image Index_disease'] in existing_files

df_pairs['exists'] = df_pairs.apply(exists_in_folder, axis=1)

# Chỉ giữ cặp tồn tại cả 2 ảnh
df_existing = df_pairs[df_pairs['exists']].drop(columns=['exists'])
print(f"Số cặp còn tồn tại trong thư mục: {len(df_existing)}")

# Ghi ra CSV mới
df_existing.to_csv(output_csv, index=False)
print(f"Đã ghi các cặp tồn tại ra file: {output_csv}")
