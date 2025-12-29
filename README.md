# HMLET - Hybrid Method of Linear and Non-linear Collaborative Filtering

[![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.8+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Paper**: "Linear, or Non-Linear, That is the Question!" - WSDM'22

---

## 📋 Mục Lục

- [Giới Thiệu](#-giới-thiệu)
- [Mục Đích](#-mục-đích)
- [Thuật Toán Chi Tiết](#-thuật-toán-chi-tiết)
- [Kiến Trúc Mô Hình](#-kiến-trúc-mô-hình)
- [Cài Đặt](#-cài-đặt)
- [Hướng Dẫn Sử Dụng](#-hướng-dẫn-sử-dụng)
- [Datasets](#-datasets)
- [Tham Số Cấu Hình](#-tham-số-cấu-hình)

---

## 🎯 Giới Thiệu

**HMLET** (Hybrid Method of Linear and non-linEar collaborative filTering) là một phương pháp học sâu tiên tiến cho hệ thống gợi ý (Recommender Systems). Thuật toán này kết hợp linh hoạt giữa **lan truyền tuyến tính (Linear)** và **phi tuyến tính (Non-linear)** trên đồ thị tương tác user-item.

### Điểm nổi bật:
- 🔄 **Tự động lựa chọn** phương pháp lan truyền tối ưu cho từng node
- 🧠 **Gating Network với Gumbel-Softmax** để quyết định thông minh
- 📊 **4 biến thể** phù hợp với các tình huống khác nhau
- ⚡ **Hiệu suất cao** trên các benchmark datasets

---

## 🎯 Mục Đích

### Vấn đề cần giải quyết:

Trong các hệ thống gợi ý dựa trên Graph Neural Networks (GNN), có hai cách lan truyền thông tin:

| Phương pháp | Công thức | Đặc điểm |
|-------------|-----------|----------|
| **Linear** | $E^{(l+1)} = \tilde{A} \cdot E^{(l)}$ | Đơn giản, tránh over-smoothing |
| **Non-linear** | $E^{(l+1)} = \sigma(\tilde{A} \cdot E^{(l)})$ | Biểu diễn phức tạp hơn |

**Câu hỏi đặt ra**: *"Linear hay Non-linear, đâu là lựa chọn tốt hơn?"*

**Câu trả lời của HMLET**: *"Tùy thuộc vào từng node và từng layer!"*

### Mục tiêu:
1. **Cá nhân hóa** phương pháp lan truyền cho từng user/item
2. **Tối ưu hóa** tự động việc chọn linear/non-linear
3. **Cải thiện** độ chính xác gợi ý (Recall, NDCG)

---

## 🧮 Thuật Toán Chi Tiết

### 1. Biểu Diễn Đồ Thị User-Item

Đồ thị tương tác được biểu diễn dưới dạng ma trận kề chuẩn hóa:

$$\tilde{A} = D^{-1/2} \cdot A \cdot D^{-1/2}$$

Trong đó:
- $A$ là ma trận kề của đồ thị user-item
- $D$ là ma trận bậc (degree matrix)

### 2. Embedding Propagation

#### Layer 0-2: Linear Propagation
```
E⁽⁰⁾ = [E_user ; E_item]           # Khởi tạo embeddings
E⁽¹⁾ = Ã · E⁽⁰⁾                     # Layer 1: Linear
E⁽²⁾ = Ã · E⁽¹⁾                     # Layer 2: Linear
```

#### Layer 3-4: Gating Decision

Tại layer 3 và 4, mô hình **tự động chọn** giữa:
- **Linear**: $E_{lin}^{(l)} = \tilde{A} \cdot E^{(l-1)}$
- **Non-linear**: $E_{non}^{(l)} = \sigma(\tilde{A} \cdot E^{(l-1)})$

### 3. Gating Network với Gumbel-Softmax

#### Kiến trúc Gating Network:
```
Input: [E_linear || E_nonlinear]  (concatenation)
   ↓
MLP: 2d → 512 → 128 → 64 → 2
   ↓
Gumbel-Softmax (temperature τ)
   ↓
Output: [p_linear, p_nonlinear]
```

#### Gumbel-Softmax Trick:

$$y_i = \frac{\exp((\log \pi_i + g_i) / \tau)}{\sum_j \exp((\log \pi_j + g_j) / \tau)}$$

Trong đó:
- $g_i \sim Gumbel(0,1)$ là noise
- $\tau$ là temperature (giảm dần trong training)
- $\pi_i$ là output của MLP

#### Lựa chọn cuối cùng:
$$E^{(l)} = p_{linear} \cdot E_{lin}^{(l)} + p_{nonlinear} \cdot E_{non}^{(l)}$$

### 4. Layer Aggregation

Kết hợp embeddings từ tất cả layers:

$$E_{final} = \frac{1}{L+1} \sum_{l=0}^{L} E^{(l)}$$

### 5. Loss Function: BPR Loss

$$\mathcal{L}_{BPR} = -\sum_{(u,i,j)} \log \sigma(\hat{y}_{ui} - \hat{y}_{uj}) + \lambda \|\Theta\|^2$$

Trong đó:
- $(u, i, j)$: user $u$, positive item $i$, negative item $j$
- $\hat{y}_{ui} = E_u^T \cdot E_i$: predicted score
- $\lambda$: regularization weight

---

## 🏗️ Kiến Trúc Mô Hình

### 4 Biến Thể HMLET:

| Biến thể | Vị trí Gating | Mô tả |
|----------|---------------|-------|
| **HMLET_End** | Layer 3, 4 | ⭐ Hiệu suất tốt nhất |
| **HMLET_Middle** | Layer 2, 3 | Gating ở giữa |
| **HMLET_Front** | Layer 1, 2 | Gating ở đầu |
| **HMLET_All** | Layer 1, 2, 3, 4 | Gating toàn bộ |

### Workflow của HMLET_End:

```
┌─────────────────────────────────────────────────────────────┐
│                    HMLET_End Architecture                    │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  E⁽⁰⁾ ──Linear──► E⁽¹⁾ ──Linear──► E⁽²⁾                     │
│                                      │                       │
│                                      ▼                       │
│                              ┌───────────────┐               │
│                              │   Layer 3     │               │
│                              │ ┌───────────┐ │               │
│                              │ │  Linear   │ │               │
│                              │ └─────┬─────┘ │               │
│                              │       │       │               │
│                              │ ┌─────▼─────┐ │               │
│                              │ │  Gating   │◄── Gumbel-Softmax
│                              │ │  Network  │ │               │
│                              │ └─────┬─────┘ │               │
│                              │       │       │               │
│                              │ ┌─────▼─────┐ │               │
│                              │ │Non-linear │ │               │
│                              │ └───────────┘ │               │
│                              └───────┬───────┘               │
│                                      │                       │
│                                      ▼                       │
│                              ┌───────────────┐               │
│                              │   Layer 4     │               │
│                              │  (Same as 3)  │               │
│                              └───────┬───────┘               │
│                                      │                       │
│                                      ▼                       │
│                              Mean Aggregation                │
│                                      │                       │
│                                      ▼                       │
│                              Final Embeddings                │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

---

## 💻 Cài Đặt

### Yêu cầu:
- Python 3.7+
- PyTorch 1.8+
- CUDA (khuyến nghị)

### Cài đặt dependencies:

```bash
pip install torch numpy scipy pandas tensorboardX scikit-learn
```

### Sử dụng Docker:

```bash
# Pull image
docker pull pytorch/pytorch

# Run container
docker run --gpus all -it --rm -v $(pwd):/HMLET pytorch/pytorch bash
cd /HMLET
pip install pandas scipy scikit-learn tensorboardX
```

---

## 🚀 Hướng Dẫn Sử Dụng

### Training cơ bản:

```bash
# Train với dataset Gowalla
python train.py --dataset gowalla --model HMLET_End

# Train với dataset Yelp2018
python train.py --dataset yelp2018 --model HMLET_End

# Train với dataset Amazon-Book
python train.py --dataset amazon-book --model HMLET_End
```

### Training với tham số tùy chỉnh:

```bash
python train.py \
    --dataset gowalla \
    --model HMLET_End \
    --epochs 1000 \
    --lr 0.001 \
    --embedding_dim 64 \
    --bpr_batch 2048 \
    --decay 1e-4
```

### Các biến thể mô hình:

```bash
# HMLET_End (khuyến nghị)
python train.py --model HMLET_End --dataset gowalla

# HMLET_Front
python train.py --model HMLET_Front --dataset gowalla

# HMLET_Middle
python train.py --model HMLET_Middle --dataset gowalla

# HMLET_All
python train.py --model HMLET_All --dataset gowalla
```

---

## 📊 Datasets

| Dataset | Users | Items | Interactions | Density |
|---------|-------|-------|--------------|---------|
| **Gowalla** | 29,858 | 40,981 | 1,027,370 | 0.084% |
| **Yelp2018** | 31,668 | 38,048 | 1,561,406 | 0.130% |
| **Amazon-Book** | 52,643 | 91,599 | 2,984,108 | 0.062% |

### Cấu trúc dữ liệu:

```
data/
├── gowalla/
│   ├── train.txt    # user_id item_id1 item_id2 ...
│   ├── val.txt      # validation set
│   └── test.txt     # test set
├── yelp2018/
│   └── ...
└── amazon-book/
    └── ...
```

---

## ⚙️ Tham Số Cấu Hình

### Tham số chính:

| Tham số | Mặc định | Mô tả |
|---------|----------|-------|
| `--epochs` | 1000 | Số epochs training |
| `--lr` | 0.001 | Learning rate |
| `--embedding_dim` | 64 | Kích thước embedding |
| `--bpr_batch` | 2048 | Batch size cho BPR |
| `--decay` | 1e-4 | L2 regularization |

### Tham số Gumbel-Softmax:

| Tham số | Mặc định | Mô tả |
|---------|----------|-------|
| `--ori_temp` | 1.0 | Temperature ban đầu |
| `--min_temp` | 0.1 | Temperature tối thiểu |
| `--gum_temp_decay` | 0.005 | Tốc độ giảm temperature |
| `--epoch_temp_decay` | 50 | Epochs giữa mỗi lần giảm |

### Tham số Gating Network:

| Tham số | Mặc định | Mô tả |
|---------|----------|-------|
| `gating_mlp_dims` | [512, 128, 64, 2] | Kiến trúc MLP |
| `--gating_dropout_prob` | 0.5 | Dropout probability |

---

## 📈 Metrics Đánh Giá

- **Recall@K**: Tỷ lệ items đúng trong top-K recommendations
- **NDCG@K**: Normalized Discounted Cumulative Gain

---

## 📁 Cấu Trúc Project

```
HMLET/
├── train.py              # Script training chính
├── dataloader.py         # Load và xử lý dữ liệu
├── procedure.py          # Training & testing procedures
├── utils.py              # Utility functions
├── world.py              # Global configurations
├── parse.py              # Argument parser
├── models/
│   ├── HMLET_END.py      # HMLET End variant
│   ├── HMLET_FRONT.py    # HMLET Front variant
│   ├── HMLET_MIDDLE.py   # HMLET Middle variant
│   ├── HMLET_ALL.py      # HMLET All variant
│   └── gating/
│       └── gating_network.py  # Gating network với Gumbel-Softmax
└── data/
    ├── gowalla/
    ├── yelp2018/
    └── amazon-book/
```

---

## 📚 Tài Liệu Tham Khảo

- **Paper gốc**: "Linear, or Non-Linear, That is the Question!" (WSDM'22)
- **LightGCN**: He et al., "LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation"
- **Gumbel-Softmax**: Jang et al., "Categorical Reparameterization with Gumbel-Softmax"

---

## 📝 License

MIT License - Xem file [LICENSE](LICENSE) để biết thêm chi tiết.

---

## 🙏 Acknowledgments

Cảm ơn các tác giả của paper gốc và cộng đồng nghiên cứu Recommender Systems.
  
