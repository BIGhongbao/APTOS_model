# DR Classification

糖尿病视网膜病变分类模型

## 环境要求

- Ubuntu 22.04
- Python 3.12
- RTX 4090 × 2

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 训练

```bash
# 双卡训练
torchrun --nproc_per_node=2 train.py --mode distributed
```

运行后按提示输入：
- 图片文件夹路径
- CSV文件路径

### 3. 测试

```bash
python test.py
```

运行后按提示输入：
- 权重文件路径
- 图片文件夹路径  
- 测试CSV路径

## 输出

- 权重保存在 `checkpoints/best_model.pth`
- 测试结果保存在 `results/`
