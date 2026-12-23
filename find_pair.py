import pandas as pd
import os
import numpy as np

# --- THIẾT LẬP CÁC HẰNG SỐ ---
csv_path = "Data_Entry_2017.csv"
# Danh sách thư mục ảnh
IMAGE_ROOTS = ["images_1", "images_2", "images_3"] 

# --- HÀM HỖ TRỢ: LẤY ĐƯỜNG DẪN TƯƠNG ĐỐI THỰC TẾ ---
def get_actual_relative_path(image_filename, root_dirs):
    """
    Tìm file ảnh và trả về đường dẫn tương đối thực tế (e.g., images_3/file.png).
    """
    for root_dir in root_dirs:
        potential_path = os.path.join(root_dir, image_filename)
        # Chỉ cần kiểm tra đường dẫn tương đối (vì root_dirs là các thư mục con)
        if os.path.exists(potential_path):
            return potential_path # Trả về đường dẫn tương đối chính xác
    return None # Trả về None nếu không tìm thấy

# --- BƯỚC 1: TẢI DỮ LIỆU GỐC ---
df = pd.read_csv(csv_path)
df['PatientID'] = df['Image Index'].str[:8]

# --- 2. KIỂM TRA, LỌC VÀ LƯU ĐƯỜNG DẪN THỰC TẾ ---
print(f"[INFO] Tổng số dòng ban đầu: {len(df)}")

# Thêm cột đường dẫn tương đối thực tế (nếu tồn tại)
df['ActualPath'] = df['Image Index'].apply(lambda x: get_actual_relative_path(x, IMAGE_ROOTS))
df_valid = df[df['ActualPath'].notna()].copy()
print(f"[INFO] Số dòng còn lại sau khi kiểm tra file tồn tại: {len(df_valid)}")

# --- 3. CHIA VÀ MERGE (Sử dụng ActualPath thay vì Image Index) ---
COLUMNS_NO = ['PatientID', 'ActualPath', 'Finding Labels', 
              'Patient Age', 'Patient Gender', 'View Position']
# Chúng ta sử dụng ActualPath thay cho Image Index trong merge
df_no_finding = df_valid[df_valid['Finding Labels'] == 'No Finding'][COLUMNS_NO]

COLUMNS_DISEASE = ['PatientID', 'ActualPath', 'Finding Labels', 'View Position']
df_finding = df_valid[df_valid['Finding Labels'] != 'No Finding'][COLUMNS_DISEASE]

# Merge ban đầu
merged_all = pd.merge(
    df_no_finding,
    df_finding,
    on='PatientID',
    # Các cột ActualPath, Finding Labels, View Position sẽ có hậu tố
    suffixes=('_no', '_disease')
)
# Đổi tên ActualPath thành Image Index (để DataLoader dễ đọc)
merged_all.rename(columns={'ActualPath_no': 'Image Index_no', 
                           'ActualPath_disease': 'Image Index_disease',
                           'Finding Labels': 'Finding Labels_no'}, inplace=True, errors='ignore')

# --- 4. LỌC VIEW VÀ LOẠI BỎ TRÙNG LẶP ---
print(f"\n[INFO] Số cặp ban đầu: {len(merged_all)}")

# Lọc: Cùng View Position
merged_same_view = merged_all[merged_all['View Position_no'] == merged_all['View Position_disease']].copy()
print(f"[INFO] Số cặp sau khi lọc cùng View Position: {len(merged_same_view)}")

# Loại bỏ trùng lặp (1 ảnh Bệnh chỉ ghép với 1 ảnh Khỏe ngẫu nhiên)
def select_unique_pair(group):
    return group.sample(n=1)

merged_final = merged_same_view.groupby(
    ['Image Index_disease', 'Finding Labels_disease'] 
).apply(select_unique_pair).reset_index(drop=True)

print(f"[INFO] Số cặp cuối cùng sau khi lọc và loại bỏ trùng lặp: {len(merged_final)}")

# --- 5. GHI RA FILE CSV CUỐI CÙNG ---

output_csv_final = "paired_cleaned_actual_relative_paths.csv" 
merged_final.to_csv(output_csv_final, index=False)
print(f"\nWrited final file: {output_csv_final}")

print("\n--- 5 Cặp Ảnh Đầu tiên (Đường dẫn tương đối THỰC TẾ) ---")
print(merged_final[['Image Index_no', 'Image Index_disease', 'Finding Labels_disease', 'Patient Age']].head())