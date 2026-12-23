import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# --- CÁC HẰNG SỐ CẦN THIẾT ---
# Dành cho ảnh X-quang Grayscale (1 kênh)
IMG_CHANNELS = 1 
# Kích thước không gian latent (thường là 4 trong Latent Diffusion Models)
LATENT_CHANNELS = 4 
# Kích thước của vector nhãn bệnh lý (tìm thấy là 15)
CONDITION_DIM = 15 
# Kích thước của vector điều kiện sau khi mã hóa (Context Embedding)
CONTEXT_DIM = 768 
# Kích thước của nhúng thời gian (Time Step)
TIME_EMBED_DIM = 256 
# Kích thước đầu vào/ra của U-Net
UNET_LATENT_INPUT_SIZE = 4 # Latent Channels
# Kích thước ảnh latent (Ví dụ: 256x256 -> 32x32)
LATENT_SPATIAL_SIZE = 32 
UNET_BASE_CHANNELS = 64
# ------------------------------

## ----------------------------------------------------------------------
## 1. VAE ENCODER (BỘ MÃ HÓA) - ĐẦU VÀO 1 KÊNH
## ----------------------------------------------------------------------

class VAEEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Kênh cơ sở của VAE (ví dụ: 64)
        base_channels = 64
        
        # Lớp Convolution đầu tiên: Từ 1 kênh (Grayscale) -> base_channels
        self.conv_in = nn.Conv2d(
            in_channels=IMG_CHANNELS, # !!! ĐÃ ĐIỀU CHỈNH: 1 kênh
            out_channels=base_channels, 
            kernel_size=3, padding=1
        )
        
        # Các lớp downsample và block trung gian (đã được đơn giản hóa)
        # Trong thực tế, đây là một chuỗi các khối ResNet và downsampling
        # Kích thước: 256 -> 128
        self.down_block_1 = self._make_block(base_channels, base_channels * 2) 
        # Kích thước: 128 -> 64
        self.down_block_2 = self._make_block(base_channels * 2, base_channels * 4)
        # Kích thước: 64 -> 32 !!! KHỐI THÊM VÀO
        self.down_block_3 = self._make_block(base_channels * 4, base_channels * 8)

        # Lớp trung tâm (bottleneck)
        # Giả định đầu ra cuối cùng trước khi phân tách mu và sigma là 8 kênh
        self.mid_conv = nn.Conv2d(base_channels * 8, LATENT_CHANNELS * 2, kernel_size=3, padding=1)
        
        # Kích thước latent đầu ra: LATENT_CHANNELS (mu) + LATENT_CHANNELS (log_var)
        
    def _make_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, stride=2), # Downsample
            nn.BatchNorm2d(out_c),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, x):
        h = self.conv_in(x)
        h = self.down_block_1(h)
        h = self.down_block_2(h)
        h = self.down_block_3(h) # !!! DÙNG KHỐI THÊM VÀO
        h = self.mid_conv(h) 
        mu, log_var = torch.chunk(h, 2, dim=1)
        return mu, log_var

## ----------------------------------------------------------------------
## 2. VAE DECODER (BỘ GIẢI MÃ) - ĐẦU RA 1 KÊNH
## ----------------------------------------------------------------------

class VAEDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        
        base_channels = 64
        
        # Lớp trung tâm (bottleneck)
        self.mid_conv = nn.Conv2d(LATENT_CHANNELS, base_channels * 8, kernel_size=3, padding=1)

        # Các lớp upsample (đã được đơn giản hóa)
        self.up_block_3 = self._make_block(base_channels * 8, base_channels * 4)
        self.up_block_2 = self._make_block(base_channels * 4, base_channels * 2)
        self.up_block_1 = self._make_block(base_channels * 2, base_channels)
        
        # Lớp Convolution cuối cùng: Từ base_channels -> 1 kênh (Grayscale)
        self.conv_out = nn.Conv2d(
            in_channels=base_channels, 
            out_channels=IMG_CHANNELS, # !!! ĐÃ ĐIỀU CHỈNH: 1 kênh
            kernel_size=3, padding=1
        )

    def _make_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'), # Upsample
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, z):
        h = self.mid_conv(z)
        h = self.up_block_3(h)
        h = self.up_block_2(h)
        h = self.up_block_1(h)
        
        # Đầu ra: 1 kênh (Grayscale)
        x_recon = self.conv_out(h) 
        x_recon = torch.tanh(x_recon) # Tanh để đảm bảo giá trị nằm trong [-1, 1]
        return x_recon

## ----------------------------------------------------------------------
## 3. CONDITIONAL U-NET (CƠ CHẾ ĐIỀU KIỆN)
## ----------------------------------------------------------------------
# Ta sẽ chỉ tập trung vào cơ chế điều kiện

class ConditionProjector(nn.Module):
    """
    Ánh xạ vector điều kiện (15D) lên không gian ngữ cảnh (CONTEXT_DIM)
    """
    def __init__(self):
        super().__init__()
        # Sử dụng MLP đơn giản để chuyển 15D lên 768D (hoặc 1024D)
        self.projection = nn.Sequential(
            nn.Linear(CONDITION_DIM, CONTEXT_DIM * 2),
            nn.GELU(),
            nn.Linear(CONTEXT_DIM * 2, CONTEXT_DIM)
        )

    def forward(self, condition_vector):
        # Input shape: [Batch, 15]
        context = self.projection(condition_vector)
        # Output shape: [Batch, 768] (hoặc CONTEXT_DIM)
        return context.unsqueeze(1) # Thêm dimension cho sequence length: [Batch, 1, CONTEXT_DIM]

class CrossAttention(nn.Module):
    """
    Một khối Attention cơ bản sử dụng Context C để điều kiện hóa Latent Z.
    """
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=4, num_channels=channels) # Chuẩn hóa theo nhóm
        
        # Đầu vào/ra của Attention Block là features của U-Net: [B, C, H, W]
        # Ta cần chuyển nó về dạng sequence: [B, H*W, C]
        self.query = nn.Linear(channels, channels)
        self.key = nn.Linear(CONTEXT_DIM, channels) # Key từ Context
        self.value = nn.Linear(CONTEXT_DIM, channels) # Value từ Context
        
        self.proj_out = nn.Linear(channels, channels)

    def forward(self, features, context):
        # features: [B, C, H, W] -> latent features từ U-Net
        # context: [B, 1, CONTEXT_DIM] -> vector điều kiện (đã chiếu)

        B, C, H, W = features.shape
        
        # 1. Chuẩn bị Query (Q) từ U-Net features
        flat_features = self.norm(features).permute(0, 2, 3, 1).reshape(B, H * W, C)
        Q = self.query(flat_features) # Q: [B, H*W, C]

        # 2. Key (K) và Value (V) từ Context (Điều kiện 15D đã chiếu)
        # K, V: [B, 1, C]
        K = self.key(context) 
        V = self.value(context)

        # 3. Tính Attention Score (Cross-Attention)
        # Q * K.T : [B, H*W, C] @ [B, C, 1] -> [B, H*W, 1] (score)
        attention_score = (Q @ K.transpose(-2, -1)) * (C ** -0.5) 
        attention_weights = F.softmax(attention_score, dim=-1) # [B, H*W, 1]
        
        # 4. Tính đầu ra: (weights * V)
        # attention_weights * V: [B, H*W, 1] * [B, 1, C] -> [B, H*W, C]
        attention_output = attention_weights @ V

        # 5. Chiếu ngược về không gian U-Net
        output = self.proj_out(attention_output)
        
        # 6. Thêm vào đầu vào (skip connection)
        output = output.reshape(B, H, W, C).permute(0, 3, 1, 2)
        
        # Thêm kết quả vào đầu vào (residual connection)
        return features + output


class ConditionalUNet(nn.Module):
    """
    Mô hình U-Net (Khái niệm) - Nhận latent, time step và condition vector
    """
    def __init__(self):
        super().__init__()
        
        # 1. Mạng nhúng thời gian (Time Embedding)
        self.time_mlp = nn.Sequential(
            nn.Linear(TIME_EMBED_DIM, TIME_EMBED_DIM * 4),
            nn.GELU(),
            nn.Linear(TIME_EMBED_DIM * 4, TIME_EMBED_DIM)
        )
        # Thêm Mạng chiếu cho Time Embedding (256D -> 64D)
        self.time_emb_proj = nn.Sequential(
            nn.SiLU(), # Hàm kích hoạt SiLU (thường dùng trong Diffusion)
            nn.Linear(TIME_EMBED_DIM, UNET_BASE_CHANNELS) # Chiếu lên số kênh của U-Net
        )
        # 2. Mạng chiếu điều kiện (Condition Projection)
        self.condition_proj = ConditionProjector()
        
        # 3. Các khối Downsampling/Upsampling của U-Net
        # Lưu ý: Các khối này phải bao gồm khối CrossAttention bên trong
        
        # Khối Attention ví dụ
        self.attn_block = CrossAttention(channels=64)
        
        # Khối đầu vào/đầu ra (đơn giản hóa)
        self.conv_in = nn.Conv2d(UNET_LATENT_INPUT_SIZE, 64, kernel_size=3, padding=1)
        self.conv_out = nn.Conv2d(64, UNET_LATENT_INPUT_SIZE, kernel_size=3, padding=1)

    def forward(self, z_t, t_encoded, context_already_projected):
        # z_t: [Batch, 4, H, W] (Latent bị nhiễu)
        # t: [Batch] (Time step)
        # condition_vector: [Batch, 15] (Nhãn bệnh lý)
        
        # 1. Nhúng Thời gian (Time Embedding)
        time_emb = self.time_mlp(t_encoded)
        
        # 2. Nhúng Điều kiện (Condition Embedding - Context)
        context = context_already_projected # [Batch, 1, 768]
        
        # 3. U-Net Processing (Rất đơn giản hóa)
        h = self.conv_in(z_t)

        B, C, H, W = h.shape # Lấy kích thước B=Batch, C=64

        # 4. Áp dụng Time Embedding (Sau khi chiếu)
        # Chiếu 256D lên 64D (kênh của h)
        time_proj = self.time_emb_proj(time_emb) 
        
        # Mở rộng kích thước Time Projection để phù hợp với feature map (B, C, 1, 1)
        time_proj_expanded = time_proj.view(B, C, 1, 1) 
        
        # Cộng trực tiếp Time Projection vào feature map (Simple Skip Connection)
        h = h + time_proj_expanded # Đây là cách đơn giản để điều kiện hóa bằng thời gian
        
        # 5. Áp dụng Cross-Attention (Điều kiện hóa bằng Nhãn bệnh lý)
        h = self.attn_block(h, context) 
        
        # 6. Đầu ra: Nhiễu dự đoán epsilon_pred
        epsilon_pred = self.conv_out(h)

        return epsilon_pred
    
    

import torch.optim as optim
from tqdm import tqdm 
import os

# --- Hằng số Huấn luyện ---
NUM_TIMESTEPS = 1000 # Số bước thời gian (T)
LEARNING_RATE = 1e-4
EPOCHS = 10 # Chỉ dùng để minh họa, cần nhiều hơn
# -------------------------

class GaussianDiffusion(nn.Module):
    def __init__(self, model: ConditionalUNet, vae: VAEEncoder, vae_decoder: VAEDecoder, timesteps=NUM_TIMESTEPS):
        super().__init__()
        
        # 1. Các thành phần mô hình
        self.model = model  # Conditional U-Net
        self.vae = vae      # VAE Encoder (để lấy latent)
        self.vae_decoder = vae_decoder # VAE Decoder (chỉ dùng khi tạo sinh)
        
        # Đặt VAE ở chế độ eval và không cần tính gradient
        self.vae.eval()
        self.vae_decoder.eval()
        for param in self.vae.parameters():
            param.requires_grad = False
        for param in self.vae_decoder.parameters():
            param.requires_grad = False
        
        # 2. Định nghĩa Lịch trình Nhiễu (Noise Schedule)
        self.timesteps = timesteps
        
        # Sử dụng lịch trình tuyến tính (linear schedule) cho beta
        betas = torch.linspace(1e-4, 0.02, timesteps)
        
        # Tính toán alpha (giữ nguyên tỷ lệ tín hiệu)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        
        # Chuyển các hằng số này sang thiết bị (device)
        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))

    def get_latent_representation(self, x):
        """Mã hóa ảnh X-quang thành không gian latent z"""
        # Sử dụng VAE Encoder để lấy mu (bỏ qua log_var trong quá trình huấn luyện)
        mu, _ = self.vae(x)
        return mu

    def noise_and_sample(self, z_0, t):
        """Thực hiện quá trình Khuếch tán (Forward Process)"""
        # z_0: Latent sạch
        # t: Time step
        
        # Lấy alpha_bar (alphas_cumprod) tại thời điểm t
        # Reshape để broadcasting ( [B, 1, 1, 1] )
        alpha_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        one_minus_alpha_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        
        # Lấy mẫu nhiễu ngẫu nhiên
        epsilon = torch.randn_like(z_0)
        
        # Công thức thêm nhiễu (DDA)
        z_t = alpha_t * z_0 + one_minus_alpha_t * epsilon
        
        return z_t, epsilon

    def timestep_embedding(self, timesteps, dim, max_period=10000):
        """
        Tạo nhúng sinusoidal positional encoding cho thời gian.
        """
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(timesteps.device)
        
        # Thêm chiều: [B, 1] * [half] -> [B, half]
        args = timesteps[:, None] * freqs[None]
        
        # Kết hợp sin và cos
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        
        # Xử lý trường hợp dim là số lẻ
        if dim % 2 == 1:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
            
        return embedding


    def p_sample(self, z_t, t_idx, context, guidance_scale):
        """
        Thực hiện 1 bước Khuếch tán Ngược (t -> t-1) với CFG và mở rộng kích thước an toàn.
        """
        device = z_t.device
        B = z_t.shape[0] # Lấy kích thước Batch

        # --- ĐẢM BẢO TẤT CẢ TENSOR ĐỀU Ở CÙNG THIẾT BỊ/KIỂU ---

        # 1. Lấy hằng số Diffusion
        
        # Lấy giá trị vô hướng, buộc về device và float
        alpha_t_val = self.alphas_cumprod[t_idx].to(device).float() 
        sqrt_alpha_t_val = self.sqrt_alphas_cumprod[t_idx].to(device).float()
        one_minus_alpha_t_sqrt_val = self.sqrt_one_minus_alphas_cumprod[t_idx].to(device).float()

        # Tạo tensor chỉ mục t (chỉ dùng cho Positional Encoding)
        t = torch.full((B,), t_idx, dtype=torch.long, device=device)
        
        # Mở rộng các hằng số từ scalar thành [B, 1, 1, 1] để khớp với z_t
        # Sử dụng .expand() cho phép broadcast chính xác mà không tốn bộ nhớ
        alpha_t = alpha_t_val.view(1, 1, 1, 1).expand(B, -1, -1, -1)
        alpha_t_sqrt = sqrt_alpha_t_val.view(1, 1, 1, 1).expand(B, -1, -1, -1)
        one_minus_alpha_t_sqrt = one_minus_alpha_t_sqrt_val.view(1, 1, 1, 1).expand(B, -1, -1, -1)

        # Lấy mẫu ngẫu nhiên (dùng cho variance)
        z_noise = torch.randn_like(z_t) if t_idx > 0 else torch.zeros_like(z_t)

        # 2. Xử lý Vector Điều kiện (cho CFG)
        t_encoded = self.timestep_embedding(t, TIME_EMBED_DIM) 
        
        # Ghép latent và t_encoded cho Conditional và Unconditional
        z_t_input = torch.cat([z_t, z_t])
        t_input = torch.cat([t_encoded, t_encoded])
        
        # U-Net dự đoán nhiễu (context đã được chiếu và ghép [B*2, 1, 768] từ hàm sample)
        eps_pred_combined = self.model(z_t_input, t_input, context)
        eps_cond, eps_uncond = eps_pred_combined.chunk(2)

        # 3. Classifier-Free Guidance (CFG)
        eps_pred = eps_uncond + guidance_scale * (eps_cond - eps_uncond)

        # 4. Tính toán z_0 ước tính (x_start)
        z_0_pred = (z_t - one_minus_alpha_t_sqrt * eps_pred) / alpha_t_sqrt
        
        # 5. Tính toán z_t_minus_1
        
        if t_idx > 0: 
            # Lấy giá trị vô hướng alpha_bar tại thời điểm t-1 và chuyển thiết bị/kiểu
            alpha_t_minus_1_val = self.alphas_cumprod[t_idx - 1].to(device).float()
        else:
            # Nếu t_idx = 0, alpha_t_minus_1 là 1
            alpha_t_minus_1_val = torch.tensor(1.0, device=device).float() 

        # Mở rộng các hằng số t-1
        alpha_t_minus_1 = alpha_t_minus_1_val.view(1, 1, 1, 1).expand(B, -1, -1, -1)

        # Các phép toán căn bậc hai phải được thực hiện trên các tensor đã mở rộng
        sqrt_alpha_t_minus_1 = torch.sqrt(alpha_t_minus_1)
        sqrt_one_minus_alpha_t_minus_1 = torch.sqrt(1. - alpha_t_minus_1)
        
        # Công thức lấy mẫu cuối cùng
        # TẤT CẢ CÁC TENSOR TRONG DÒNG NÀY ĐỀU ĐÃ ĐƯỢC ĐẶT TRÊN CÙNG THIẾT BỊ/KIỂU
        z_t_minus_1 = (sqrt_alpha_t_minus_1 * z_0_pred) + (sqrt_one_minus_alpha_t_minus_1 * eps_pred) * z_noise
        
        return z_t_minus_1  

    @torch.no_grad()
    def sample(self, condition_vector, num_images=1, guidance_scale=7.5, device='cuda'):
        """
        Thực hiện vòng lặp lấy mẫu ngược để tạo ảnh mới.
        """
        self.eval() # Đặt mô hình ở chế độ đánh giá
        
        # 1. Khởi tạo Nhiễu Ngẫu nhiên (Seed)
        latent_shape = (num_images, LATENT_CHANNELS, LATENT_SPATIAL_SIZE, LATENT_SPATIAL_SIZE)
        z_t = torch.randn(latent_shape, device=device)

        # Xử lý Vector Điều kiện 
        uncond_vector = torch.zeros_like(condition_vector).to(device)
        context_input = torch.cat([condition_vector, uncond_vector]) # [B*2, 15]
        
        # MÃ HÓA CONTEXT MỘT LẦN DUY NHẤT: [B*2, 15] -> [B*2, 1, 768]
        context = self.model.condition_proj(context_input)

        # Lặp ngược từ T-1 xuống 0
        for i in tqdm(reversed(range(self.timesteps)), desc="Sampling", total=self.timesteps):
            # 2. Thực hiện 1 bước khử nhiễu
            z_t = self.p_sample(z_t, i, context, guidance_scale)

        # 3. Giải mã VAE
        final_image = self.vae_decoder(z_t)
        
        # 4. Giải chuẩn hóa và giới hạn giá trị về dải [0, 1]
        final_image = (final_image.clamp(-1., 1.) + 1.) / 2.
        
        self.train() # Trở về chế độ huấn luyện
        return final_image
    import torch

    @torch.no_grad()
    def sample_i2i(self, input_image, condition_vector, strength=0.6, guidance_scale=7.5, device='cuda'):
        """
        Thực hiện quá trình tạo sinh Image-to-Image (I2I) có điều kiện.

        Args:
            input_image (Tensor): Ảnh X-quang đầu vào [1, 1, H, W].
            condition_vector (Tensor): Vector nhãn bệnh lý (15D).
            strength (float): Kiểm soát mức độ thay đổi (0.0: giữ nguyên, 1.0: T2I thuần túy).
            guidance_scale (float): Hệ số hướng dẫn CFG.
            device (str): Thiết bị chạy.

        Returns:
            Tensor: Ảnh X-quang đã tạo sinh (1 ảnh).
        """
        self.eval() 
        
        # Kích thước Batch: Mặc định là 1 (chỉ xử lý 1 ảnh input tại một thời điểm)
        B = input_image.shape[0] 
        
        # Đảm bảo các tensor đầu vào đúng thiết bị
        input_image = input_image.to(device)
        condition_vector = condition_vector.to(device)

        # 1. Mã hóa Ảnh Đầu vào và Xác định Bước Bắt đầu (t_start)
        
        # 1.1. Mã hóa Ảnh Input thành latent (z_input)
        z_input = self.get_latent_representation(input_image) # [B, 4, 32, 32]

        # 1.2. Tính toán bước thời gian bắt đầu (t_start)
        # t_start càng lớn thì ảnh đầu ra càng khác ảnh gốc (nhiều thay đổi hơn)
        t_start = int(self.timesteps * strength)
        t_start = max(1, t_start) # Đảm bảo t_start >= 1

        # 1.3. Thêm Nhiễu vào z_input để có điểm khởi đầu z_t_start
        if t_start >= self.timesteps: # Nếu strength = 1.0 (T2I thuần túy)
            z_t = torch.randn_like(z_input)
            t_start = self.timesteps # Bắt đầu từ T
        else:
            # Công thức thêm nhiễu (Forward Process)
            noise = torch.randn_like(z_input)
            alpha_bar_sqrt = self.sqrt_alphas_cumprod[t_start].view(-1, 1, 1, 1)
            one_minus_alpha_bar_sqrt = self.sqrt_one_minus_alphas_cumprod[t_start].view(-1, 1, 1, 1)
            
            # z_t = sqrt(alpha_bar) * z_input + sqrt(1 - alpha_bar) * noise
            z_t = alpha_bar_sqrt * z_input + one_minus_alpha_bar_sqrt * noise

        # 2. Xử lý Vector Điều kiện (CFG Context)
        
        # Vector điều kiện không nhãn (Unconditional context: [B, 15] zero)
        uncond_vector = torch.zeros_like(condition_vector).to(device)
        context_input = torch.cat([condition_vector, uncond_vector]) # [B*2, 15]

        # MÃ HÓA CONTEXT MỘT LẦN DUY NHẤT: [B*2, 15] -> [B*2, 1, 768]
        context = self.model.condition_proj(context_input) 

        # 3. Vòng lặp Khử Nhiễu (Reverse Process)
        
        # Lặp ngược từ t_start-1 xuống 0
        # i là chỉ số thời gian t_idx hiện tại
        for i in tqdm(reversed(range(t_start)), desc=f"I2I Sampling (t={t_start})", total=t_start):
            # p_sample cần t_idx (i) và context đã chiếu
            z_t = self.p_sample(z_t, i, context, guidance_scale) 
            
        # 4. Giải mã VAE
        final_image = self.vae_decoder(z_t)
        
        # 5. Giải chuẩn hóa và giới hạn giá trị về dải [0, 1]
        final_image = (final_image.clamp(-1., 1.) + 1.) / 2.
        
        self.train() 
        return final_image

    def forward(self, x, condition_vector):
        # 1. Mã hóa ảnh X-quang thành latent z_0
        z_0 = self.get_latent_representation(x)
        
        # 2. Lấy mẫu ngẫu nhiên Time step t
        device = x.device
        B = x.shape[0]
        t = torch.randint(0, self.timesteps, (B,), device=device).long()
        
        # 3. Thêm nhiễu vào z_0
        z_t, epsilon_real = self.noise_and_sample(z_0, t)
        
        # 4. Mã hóa Positional Encoding cho thời gian t
        # SỬA LỖI: Mã hóa t thành vector 256 chiều
        t_encoded = self.timestep_embedding(t, TIME_EMBED_DIM) # [B, 256]

        # 5. U-Net dự đoán nhiễu (Dùng t_encoded thay cho t.float())
        epsilon_pred = self.model(z_t, t_encoded, condition_vector)
        
        # 6. Tính Hàm Mất Mát L2 (MSE)
        loss = F.mse_loss(epsilon_pred, epsilon_real)
        return loss
    
def train_diffusion_model(diffusion_model, data_loader, epochs, save_dir, device):
    
    # Chỉ tối ưu hóa các tham số của U-Net
    optimizer = optim.AdamW(diffusion_model.model.parameters(), lr=LEARNING_RATE)
    
    diffusion_model.to(device)
    
    
    for epoch in range(1, epochs+1):
        diffusion_model.train()
        total_loss = 0
        
        # Sử dụng tqdm để hiển thị thanh tiến trình đẹp hơn
        pbar = tqdm(data_loader, desc=f"Epoch {epoch}/{epochs}")
        
        for images, conditions in pbar:
            images = images.to(device)
            conditions = conditions.to(device)
            
            optimizer.zero_grad()
            
            # Tính loss
            loss = diffusion_model(images, conditions)
            total_loss += loss.item()
            
            # Backpropagation
            loss.backward()
            optimizer.step()
            
            # Cập nhật thanh tiến trình
            pbar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / len(data_loader)
        print(f"[Epoch {epoch}/{epochs}] Average Loss: {avg_loss:.4f}")

        # Save checkpoint 
        save_path = os.path.join(save_dir, f"diffusion_model_epoch{epoch}.pt")
        torch.save(diffusion_model.state_dict(), save_path)
        print(f"Epoch {epoch} completed. Checkpoint saved to {save_path}")
        
        


# --- Khởi tạo và Chạy (RUN) ---

# Cần đảm bảo các lớp VAEEncoder, VAEDecoder, ConditionalUNet đã được định nghĩa
# và data_loader (từ XrayConditionedDataset) đã được tạo.

# 1. Xác định thiết bị
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Khởi tạo các thành phần
vae_enc = VAEEncoder().to(device)
vae_dec = VAEDecoder().to(device)
unet = ConditionalUNet().to(device) # Đây là mô hình chính cần train

# 3. Khởi tạo Diffusion Model
diffusion_model = GaussianDiffusion(
    model=unet, 
    vae=vae_enc, 
    vae_decoder=vae_dec,
    timesteps=NUM_TIMESTEPS
)

from z import load_data
data_loader = load_data()


# 4. Bắt đầu Huấn luyện
# train_diffusion_model(diffusion_model, data_loader, epochs=EPOCHS, save_dir="test_results", device=device)

import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
import os

# --- Khai báo Hằng số (Cần được khai báo ở phạm vi global hoặc truyền vào) ---
IMG_SIZE = 256
# --------------------------------------------------------------------------

def preprocess_input_image(image_path, device, img_size=IMG_SIZE):
    """Tải và tiền xử lý ảnh X-quang đầu vào cho I2I."""
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]), # Phải chuẩn hóa giống như khi huấn luyện
    ])
    try:
        img = Image.open(image_path).convert("L") # Ảnh X-quang: Grayscale
        img_tensor = transform(img).unsqueeze(0).to(device) # Thêm Batch dimension
        return img_tensor
    except FileNotFoundError:
        print(f"LỖI: Không tìm thấy file ảnh đầu vào tại {image_path}")
        return None

def test_i2i(diffusion_model):
    # Đường dẫn ảnh X-quang gốc (CẦN THAY THẾ BẰNG ĐƯỜNG DẪN THỰC TẾ CỦA BẠN)
    INPUT_IMAGE_PATH = "images_1/00000001_000.png" 
    
    # Tải trọng số
    checkpoint_path = "test_results/diffusion_model_epoch10.pt"
    diffusion_model.load_state_dict(torch.load(checkpoint_path))

    # Đặt mô hình ở chế độ đánh giá
    diffusion_model.eval()
    
    # 1. Khởi tạo Tham số
    num_hypotheses = 4
    C_dim = 15
    I2I_STRENGTH = 0.5 # Mức độ thay đổi: 0.0 (giữ nguyên) đến 1.0 (thay đổi hoàn toàn)
    GUIDANCE_SCALE = 5.0 # Điều chỉnh để có kết quả tốt hơn (thường thấp hơn 7.5)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 2. Tiền xử lý Ảnh Đầu vào
    input_image_tensor = preprocess_input_image(INPUT_IMAGE_PATH, device)
    if input_image_tensor is None:
        return

    # 3. Chuẩn bị Vector Điều kiện (Nhãn C)
    condition_vector = torch.zeros(num_hypotheses, C_dim).to(device)
    # Bật nhãn số 4 (Effusion). Giả định: 4
    EFFUSION_INDEX = 4 
    condition_vector[:, EFFUSION_INDEX] = 1.0
    
    # 4. Đặt Seed và Lặp lại cho Đa Giả Thuyết
    
    # KHỞI TẠO BATCH ĐIỀU KIỆN
    # Ta sẽ nhân bản ảnh đầu vào 4 lần để khớp với Batch Size của điều kiện
    input_images_batch = input_image_tensor.repeat(num_hypotheses, 1, 1, 1)

    # Đặt Seed cố định để 4 lần chạy có thể được tái tạo
    torch.manual_seed(1234) 

    print(f"Bắt đầu tạo sinh I2I với Strength={I2I_STRENGTH} và Condition='Effusion'...")
    
    # 5. Gọi hàm sample_i2i
    generated_images = diffusion_model.sample_i2i(
        input_image=input_images_batch, 
        condition_vector=condition_vector, 
        strength=I2I_STRENGTH,
        guidance_scale=GUIDANCE_SCALE, 
        device=device
    )

    # 6. Hiển thị Kết quả
    images_np = generated_images.cpu().numpy() 

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.suptitle(f"I2I: 4 Giả thuyết Tạo sinh cho Bệnh lý: Effusion (Strength={I2I_STRENGTH})")

    # Hiển thị ảnh gốc
    axes[0].imshow(input_image_tensor[0, 0].cpu().numpy(), cmap='gray')
    axes[0].set_title("Ảnh Gốc")
    axes[0].axis('off')

    # Hiển thị 4 giả thuyết
    for i in range(num_hypotheses):
        img = images_np[i, 0, :, :] 
        axes[i+1].imshow(img, cmap='gray')
        axes[i+1].set_title(f"Giả thuyết {i+1}")
        axes[i+1].axis('off')

    plt.show()

test_i2i(diffusion_model)