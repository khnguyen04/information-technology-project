import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.preprocessing import MultiLabelBinarizer

# --- Cấu hình ---
DATA_ROOT = "images_1"
METADATA_PATH = "Data_Entry_2017.csv"
IMG_SIZE = 256
BATCH_SIZE = 1

class XrayImageToImageDataset(Dataset):
    """
    Dataset trả về: img_cond, img_target, label_vector
    img_cond: ảnh input cho image-to-image
    img_target: ảnh mục tiêu
    label_vector: one-hot nhãn bệnh
    """
    def __init__(self, root_dir, metadata_path, img_size=256):
        self.root_dir = root_dir
        self.img_size = img_size

        # Load metadata
        self.metadata_full = pd.read_csv(metadata_path)

        # Lọc các file tồn tại
        existing_files = set([f for f in os.listdir(root_dir) if f.lower().endswith(".png")])
        if not existing_files:
            raise ValueError(f"Không tìm thấy file ảnh PNG trong thư mục: {root_dir}")
        print(f"Tìm thấy {len(existing_files)} file ảnh trong '{root_dir}'.")

        self.metadata = self.metadata_full[self.metadata_full['Image Index'].isin(existing_files)].reset_index(drop=True)
        if len(self.metadata) == 0:
            raise ValueError("Không tìm thấy sự khớp giữa metadata và ảnh.")

        # Xử lý nhãn
        self.metadata['LabelsList'] = self.metadata['Finding Labels'].apply(lambda x: x.split('|'))
        self.mlb = MultiLabelBinarizer()
        self.labels_encoded = self.mlb.fit_transform(self.metadata['LabelsList'])
        self.label_names = self.mlb.classes_
        self.num_classes = len(self.label_names)

        # Danh sách file ảnh
        self.image_files = self.metadata['Image Index'].tolist()

        # Transforms
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.root_dir, img_name)

        # Load ảnh
        img = Image.open(img_path).convert("L")
        img_tensor = self.transform(img)

        # Nhãn one-hot
        label_vector = self.labels_encoded[idx]
        condition_tensor = torch.tensor(label_vector, dtype=torch.float32)

        # Trong trường hợp bạn muốn image-to-image, ta có thể dùng cùng ảnh
        img_cond = img_tensor.clone()  # input image
        img_target = img_tensor.clone()  # target image (có thể thay đổi augmentation nếu cần)

        return img_cond, img_target, condition_tensor

def load_data():
    dataset = XrayImageToImageDataset(
        root_dir=DATA_ROOT,
        metadata_path=METADATA_PATH,
        img_size=IMG_SIZE
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    return loader
