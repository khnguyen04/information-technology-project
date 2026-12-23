import os
import pandas as pd

# Danh sách thư mục chứa ảnh
IMAGE_ROOTS = ["images_1", "images_2", "images_3"]
# Đọc CSV
df = pd.read_csv("Data_Entry_2017.csv")

# Lấy danh sách tất cả các file ảnh trong IMAGE_ROOTS
all_images = set()
for folder in IMAGE_ROOTS:
    for filename in os.listdir(folder):
        all_images.add(filename)

# Lọc các hàng chỉ có 1 nhãn (không chứa '|') và ảnh tồn tại trong các thư mục
single_label_df = df[
    df['Finding Labels'].apply(lambda x: '|' not in x) &
    df['Image Index'].isin(all_images)
]

# Nhóm theo nhãn và đếm số bệnh nhân duy nhất
patient_counts = single_label_df.groupby('Finding Labels')['Patient ID'].nunique()

# In ra số bệnh nhân theo nhãn
print(patient_counts)

# Cộng tổng số bệnh nhân trong tất cả các nhãn
total_patients = patient_counts.sum()
print("Total", total_patients)

import pandas as pd
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt

# Thống kê hiện tại
label_stats = {
    'Atelectasis': 583, 'Cardiomegaly': 223, 'Consolidation': 190, 'Edema': 68,
    'Effusion': 423, 'Emphysema': 157, 'Fibrosis': 237, 'Hernia': 24,
    'Infiltration': 976, 'Mass': 241, 'No Finding': 5507, 'Nodule': 431,
    'Pleural_Thickening': 222, 'Pneumonia': 65, 'Pneumothorax': 242
}

total_samples = 9589

# Tính tỷ lệ
label_ratios = {k: v/total_samples for k, v in label_stats.items()}
print("Ty le cac lop:")
for label, ratio in label_ratios.items():
    print(f"{label}: {ratio:.3f}")

# # Vẽ biểu đồ
# plt.figure(figsize=(12, 6))
# plt.bar(label_stats.keys(), label_stats.values())
# plt.xticks(rotation=45, ha='right')
# plt.title('Class Distribution')
# plt.tight_layout()
# plt.show()

# Kiểm tra distribution của data
# def analyze_data_distribution():
#     df = pd.read_csv("Data_Entry_2017.csv")
#     IMAGE_ROOTS = ["images_1", "images_2", "images_3"]
    
#     # Lọc ảnh có 1 nhãn và tồn tại
#     all_images = set()
#     for folder in IMAGE_ROOTS:
#         if os.path.exists(folder):
#             for filename in os.listdir(folder):
#                 all_images.add(filename)
    
#     single_label_df = df[
#         df['Finding Labels'].apply(lambda x: '|' not in str(x)) &
#         df['Image Index'].isin(all_images)
#     ].copy()
    
#     # Phân bố classes
#     class_distribution = single_label_df['Finding Labels'].value_counts()
#     print("Class Distribution:")
#     print(class_distribution)
    
#     # Tính tỷ lệ
#     total = len(single_label_df)
#     print(f"\nClass Percentages:")
#     for label, count in class_distribution.items():
#         percentage = (count / total) * 100
#         print(f"  {label}: {count} samples ({percentage:.2f}%)")
    
#     return class_distribution

# # Chạy phân tích
# class_dist = analyze_data_distribution()