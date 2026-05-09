# 蒸馏 BERT 模型 (Distilled BERT)

从 `google-bert/bert-base-chinese` 蒸馏的中文 BERT 模型，采用先进知识蒸馏技术。

## 模型信息

| 指标 | 教师模型 | 蒸馏模型 | 减少 |
|------|---------|---------|------|
| **参数量** | 102.27M | 30.65M | **70%** |
| **层数** | 12 | 6 | **50%** |
| **隐藏层** | 768 | 512→768 | **33%** |
| **模型大小** | 409MB | 29.4MB | **93%** |

## 文件结构

```
distilled_bert_advanced/
├── optimized_inference.py   推理引擎（核心模块）
├── app_visualization.py     Web 可视化界面
├── export_onnx.py           ONNX 导出和量化脚本
├── benchmark_gpu.py         GPU 性能基准测试
├── fine_tune_features.py    特征微调工具（异常处理）
├── config.json              模型配置
├── model.safetensors        模型权重 (115MB)
├── projection_layer.pt      投影层权重 (1.5MB)
├── vocab.txt / tokenizer*   分词器文件
├── onnx_models/
│   ├── bert_quantized.onnx  INT8 量化模型 (29.4MB) ⭐
│   └── bert_base.onnx       原始 ONNX
└── README.md                本文档
```

## 快速开始

### 启动可视化界面

```bash
pip install gradio matplotlib
python app_visualization.py
# 浏览器访问 http://localhost:7860
```

### 在代码中使用

```python
from optimized_inference import OptimizedBERT

engine = OptimizedBERT()

# 单次推理
features, time_ms = engine.infer("你好", return_time=True)
print(f"输出维度: {features.shape}, 耗时: {time_ms:.2f}ms")

# 文本相似度
sim = engine.compute_similarity("我喜欢机器学习", "我对深度学习感兴趣")
print(f"相似度: {sim:.4f}")
```

### 导出 ONNX 模型

```bash
pip install onnx onnxruntime
python export_onnx.py
```

## 可视化界面功能

| 标签页 | 功能 |
|--------|------|
| **单文本特征提取** | 输入文本 → 查看 CLS/平均/Token 特征可视化 |
| **文本相似度计算** | 输入两段文本 → 计算余弦相似度 |

### 默认启用的优化

- ✅ **投影层** (512→768)：输出维度与教师模型一致
- ✅ **组合异常优化**：Z-Score 检测 → 插值修正 → 高斯平滑
- ✅ **GPU 加速**：自动检测 CUDA/DirectML
- ✅ **INT8 量化**：模型体积压缩 74%

## 高级用法

### 自定义引擎配置

```python
engine = OptimizedBERT(
    use_gpu=True,              # GPU 加速
    use_projection=True,       # 投影层 (512→768)
    use_outlier_smooth=True    # 异常优化
)

# 批量推理
texts = ["文本 1", "文本 2", "文本 3"]
features, time_ms = engine.infer_batch(texts, return_time=True)

# 查看统计
stats = engine.get_stats()
```

### 性能基准测试

```bash
python benchmark_gpu.py
```

## 蒸馏技术

| 技术 | 说明 |
|------|------|
| **多层蒸馏** | 6 层学生映射 12 层教师（TinyBERT 风格） |
| **注意力蒸馏** | 注意力矩阵知识转移 |
| **关系知识蒸馏** | 距离 + 角度关系保持 |
| **动态温度** | 余弦退火 (10.0 → 1.0) |

## API 参考

### OptimizedBERT

```python
class OptimizedBERT:
    def __init__(self, model_path=None, use_gpu=True, use_projection=True, use_outlier_smooth=True)
    def infer(self, text, max_length=128, return_time=False) → features
    def infer_batch(self, texts, max_length=128, return_time=False) → features
    def compute_similarity(self, text1, text2) → float
    def get_sentence_embedding(self, text, pooling='cls') → ndarray
    def get_stats(self) → dict
    def clear_cache(self)
```

## 性能指标

| 阶段 | 推理速度 | 模型大小 |
|------|---------|---------|
| 原始 PyTorch | ~25ms | 117MB |
| + ONNX | ~13ms | 115MB |
| + INT8 量化 | ~12ms | **29.4MB** |
| + GPU (DirectML) | ~5ms | 29.4MB |

## 训练来源

- **训练脚本**: `advanced_bert_distillation/train_advanced.py`
- **教师模型**: google-bert/bert-base-chinese

## 许可证

Apache 2.0（与 bert-base-chinese 一致）
