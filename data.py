import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.preprocessing import MultiLabelBinarizer
from torchvision.transforms import ToTensor, Lambda, Compose 

# Danh sách các thư mục chứa ảnh (Không còn cần thiết trong Dataset, nhưng giữ lại cho DataLoader)
# Nếu bạn đã lưu đường dẫn tương đối, hãy đảm bảo script chạy ở thư mục chứa images_1, images_2, v.v.
CSV_PATH = "paired_cleaned_actual_relative_paths.csv" 
IMG_SIZE = 256
BATCH_SIZE = 8

# --- HÀM PHỤ TRỢ: MỞ RỘNG KÊNH ---
# Chuyển từ ảnh 1 kênh (Grayscale) sang 3 kênh (RGB) bằng cách lặp lại kênh
def expand_channels(x):
    if x.shape[0] == 1:
        return x.repeat(3, 1, 1)
    return x

class XrayPairedDataset(Dataset):
    
    # Kích thước Vector Điều kiện Bổ sung: Age (1) + Gender (1) + View Position (1)
    COND_META_DIM = 3

    def __init__(self, csv_path=CSV_PATH, img_size=256):
        # self.root_dirs không còn cần thiết
        self.img_size = img_size

        # 1. Đọc CSV
        self.df = pd.read_csv(csv_path)
        print(f"[INFO] {len(self.df)} cặp ảnh có trong CSV")

        # 2. Xử lý nhãn bệnh lý (One-Hot Encoding)
        all_labels = set()
        for labels in self.df['Finding Labels_disease']:
            if isinstance(labels, str):
                for l in labels.split('|'):
                    if l != 'No Finding': 
                        all_labels.add(l)
        
        self.label_names = sorted(list(all_labels))
        self.num_classes = len(self.label_names) 
        
        # TÍNH TỔNG KÍCH THƯỚC VECTOR ĐIỀU KIỆN
        self.total_cond_dim = self.num_classes + self.COND_META_DIM
        print(f"[INFO] Kích thước One-Hot Labels: {self.num_classes}")
        print(f"[INFO] Tổng kích thước Condition Vector: {self.total_cond_dim}")

        self.mlb = MultiLabelBinarizer(classes=self.label_names)
        self.mlb.fit([self.label_names])

        # 3. Transforms
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(), 
            Lambda(expand_channels), 
            transforms.Normalize([0.5], [0.5])
        ])

    # HÀM _find_image_path ĐÃ ĐƯỢC LOẠI BỎ!
    
    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # 1. Load và Transform Ảnh (Sử dụng đường dẫn trực tiếp từ CSV)
        img_cond_path = row['Image Index_no']
        img_target_path = row['Image Index_disease']
        
        # Load ảnh. KHÔNG CẦN kiểm tra os.path.exists()
        img_cond = Image.open(img_cond_path).convert("L")
        img_target = Image.open(img_target_path).convert("L")

        img_cond = self.transform(img_cond)
        img_target = self.transform(img_target)
        
        # 2. XỬ LÝ VECTOR ĐIỀU KIỆN CUỐI CÙNG
        
        # a) One-Hot Labels cho bệnh lý
        labels = row['Finding Labels_disease'].split('|')
        labels = [l for l in labels if l in self.label_names] 
        labels_tensor = torch.tensor(self.mlb.transform([labels])[0], dtype=torch.float32)
        
        # b) Vector Meta-data Bổ sung
        meta_tensor = torch.zeros(self.COND_META_DIM, dtype=torch.float32)
        
        # b.1) Tuổi (Chuẩn hóa: Chia cho 100)
        age = row['Patient Age'] / 100.0
        meta_tensor[0] = age 
        
        # b.2) Giới tính (M=1.0, F=0.0)
        gender = 1.0 if row['Patient Gender'].upper() == 'M' else 0.0
        meta_tensor[1] = gender
        
        # b.3) Góc chụp (PA=1.0, AP=0.0)
        view_pos = 1.0 if row['View Position_disease'].upper() == 'PA' else 0.0 
        meta_tensor[2] = view_pos
        
        # c) Nối hai tensor lại với nhau
        condition_tensor = torch.cat((labels_tensor, meta_tensor), dim=0)

        return img_cond, img_target, condition_tensor

def load_data(csv_path=CSV_PATH, batch_size=BATCH_SIZE, img_size=IMG_SIZE, shuffle=True):
    # self.root_dirs không còn cần thiết cho việc khởi tạo Dataset
    dataset = XrayPairedDataset(csv_path, img_size) 
    total_cond_dim = dataset.total_cond_dim 
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return loader, total_cond_dim


if __name__ == "__main__":
    # Test DataLoader:
    try:
        loader, total_cond_dim = load_data()
        print(f"\n[INFO] Kích thước Vector Điều kiện TỔNG (Dùng cho UNet): {total_cond_dim}")
        
        sample_batch = next(iter(loader))
        x_cond, x_target, cond_vec = sample_batch

        print(f"\n🧪 Test Batch Output:")
        print(f"  x_cond shape: {x_cond.shape}")
        print(f"  x_target shape: {x_target.shape}")
        print(f"  cond_vec shape: {cond_vec.shape}")
        
        print("  Dữ liệu Meta-data đã được Chuẩn hóa (3 cột cuối của cond_vec):")
        print(cond_vec[0, -3:])
        
    except FileNotFoundError as e:
        print(f"\n❌ LỖI: {e}")
        print("Vui lòng đảm bảo file CSV và các thư mục ảnh con (images_1,...) nằm đúng vị trí tương đối.")
    except Exception as e:
        print(f"\n❌ LỖI KHÔNG XÁC ĐỊNH: {e}")