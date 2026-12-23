import matplotlib.pyplot as plt
import matplotlib.image as mpimg

def show_hypotheses_grid(x0_path, noisy_paths, recon_paths):
    """
    Hiển thị 1 ảnh x0 và 5 hypothesis noisy & reconstructed.
    
    Parameters:
        x0_path : str
            Đường dẫn ảnh gốc x0
        noisy_paths : list of str
            Danh sách 5 ảnh noisy
        recon_paths : list of str
            Danh sách 5 ảnh reconstructed
    """
    n_hypotheses = len(noisy_paths)
    assert len(recon_paths) == n_hypotheses, "Số lượng noisy và recon phải bằng nhau"

    plt.figure(figsize=(12, 3 * n_hypotheses))

    # Load ảnh x0
    x0 = mpimg.imread(x0_path)

    for i in range(n_hypotheses):
        # Column 1: Original (chỉ hiển thị 1 lần ở hàng đầu tiên)
        if i == 0:
            plt.subplot(n_hypotheses, 3, 3*i+1)
            plt.imshow(x0)
            plt.title("Original")
            plt.axis('off')
        else:
            plt.subplot(n_hypotheses, 3, 3*i+1)
            plt.axis('off')

        # Column 2: Noisy
        noisy_img = mpimg.imread(noisy_paths[i])
        plt.subplot(n_hypotheses, 3, 3*i+2)
        plt.imshow(noisy_img)
        plt.title("Noisy" if i==0 else "")
        plt.axis('off')

        # Column 3: Reconstructed
        recon_img = mpimg.imread(recon_paths[i])
        plt.subplot(n_hypotheses, 3, 3*i+3)
        plt.imshow(recon_img)
        plt.title("Reconstructed" if i==0 else "")
        plt.axis('off')

    plt.tight_layout()
    plt.show()

import os
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np

def visualize_noisy_variation_all(dir, num_hypotheses=5):
    """
    Visualize sự khác nhau giữa tất cả 5 ảnh noisy.
    
    Parameters:
        dir : str
            Thư mục chứa ảnh noisy: hypothesis_{idx}_noisy.png
        num_hypotheses : int
            Số lượng hypothesis
    """
    # Load tất cả ảnh noisy
    imgs = []
    for i in range(num_hypotheses):
        path = os.path.join(dir, f"hypothesis_{i+1}_noisy.png")
        img = mpimg.imread(path)
        if img.ndim == 3:
            img = img.mean(axis=2)  # convert to grayscale
        imgs.append(img)
    
    imgs = np.stack(imgs, axis=0)  # shape (5, H, W)
    
    # Tính std theo pixel -> vùng thay đổi nhiều sẽ sáng hơn
    std_map = np.std(imgs, axis=0)
    
    plt.figure(figsize=(10, 4))
    
    # Hiển thị 5 noisy images
    for i in range(num_hypotheses):
        plt.subplot(2, num_hypotheses, i+1)
        plt.imshow(imgs[i], cmap='gray')
        plt.title(f"Noisy {i+1}")
        plt.axis('off')
    
    # Hiển thị std heatmap
    plt.subplot(2, 1, 2)
    plt.imshow(std_map, cmap='hot')
    plt.title("Pixel-wise variability (Std) among 5 noisy images")
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

import os
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import matplotlib.patches as mpatches

def overlay_noisy_colors(dir, num_hypotheses=5):
    """
    Overlay 5 noisy images với 5 màu khác nhau để trực quan hóa sự khác nhau.
    
    Parameters:
        dir : str
            Thư mục chứa ảnh noisy: hypothesis_{idx}_noisy.png
        num_hypotheses : int
            Số lượng hypothesis
    """
    # Chọn 5 màu (RGB)
    colors = np.array([
        [1,0,0],   # đỏ
        [0,1,0],   # xanh lá
        [0,0,1],   # xanh dương
        [1,1,0],   # vàng
        [1,0,1]    # tím
    ])
    
    # Load ảnh
    imgs_colored = []
    for i in range(num_hypotheses):
        path = os.path.join(dir, f"hypothesis_{i+1}_noisy.png")
        img = mpimg.imread(path)
        if img.ndim == 3:
            img = img.mean(axis=2)  # convert to grayscale
        img = (img - img.min()) / (img.max() - img.min())  # normalize to [0,1]
        # map grayscale -> color
        colored_img = img[..., None] * colors[i % len(colors)]
        imgs_colored.append(colored_img)
    
    # Overlay: cộng tất cả ảnh
    overlay = np.clip(np.sum(imgs_colored, axis=0), 0, 1)
    
    plt.figure(figsize=(6,6))
    plt.imshow(overlay)
    plt.title("Overlay of 5 noisy hypotheses with different colors")
    plt.axis('off')
     # Tạo legend
    patches = [mpatches.Patch(color=colors[i], label=f"Hypothesis {i+1}") for i in range(num_hypotheses)]
    plt.legend(handles=patches, bbox_to_anchor=(1.05, 1), loc='upper left')

    plt.tight_layout()
    plt.show()

#########################################################################
dir = "test_results_update"
x0_path = f"{dir}/x0.png"
noisy_paths = [f"{dir}/hypothesis_{i+1}_noisy.png" for i in range(5)]
recon_paths = [f"{dir}/hypothesis_{i+1}.png" for i in range(5)]

show_hypotheses_grid(x0_path, noisy_paths, recon_paths)
# visualize_noisy_variation_all("test_results", num_hypotheses=5)
overlay_noisy_colors(dir, num_hypotheses=5)

