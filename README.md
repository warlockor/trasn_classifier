# 🗑️ 垃圾分类智能识别系统

基于深度学习的垃圾分类系统，结合图片和重量信息进行智能分类，支持垃圾类型识别和垃圾桶容量推荐。

## 📋 项目概述

本项目使用PyTorch构建了一个多模态深度学习模型，能够：
- 根据图片内容识别垃圾类型（玻璃、金属、塑料、纸片）
- 根据重量信息推荐合适的垃圾桶容量（120L、240L、660L）
- 提供Web API服务进行实时预测
- 支持模型文件上传和动态加载

## 🏗️ 项目结构

```
trash_classifier/
├── 📁 Glass_datas/          # 玻璃垃圾数据
│   ├── 120L,Glass/
│   ├── 240L,Glass/
│   └── 660L,Glass/
├── 📁 Metal_datas/          # 金属垃圾数据
│   ├── 120L,Metal/
│   ├── 240L,Metal/
│   └── 660L,Metal/
├── 📁 Paper_datas/          # 纸片垃圾数据
│   ├── 120L,Paper/
│   ├── 240L,Paper/
│   └── 660L,Paper/
├── 📁 Platic_datas/         # 塑料垃圾数据
│   ├── 120L,Platic/
│   ├── 240L,Platic/
│   └── 660L,Platic/
├── 📁 .vscode/              # VS Code调试配置
│   └── launch.json
├── 📄 dataset_process.py    # 数据处理脚本
├── 📄 trash_classifier_model.py  # 模型训练脚本
├── 📄 server_final.py       # FastAPI Web服务
├── 📄 fix_model.py          # 模型修复工具
├── 📄 requirements.txt      # 项目依赖
└── 📄 README.md            # 项目说明
```

## 🚀 快速开始

### 1. 环境准备

#### 使用Conda环境（推荐）
```bash
# 激活conda环境
conda activate deep_env

# 安装依赖
pip install -r requirements.txt
```

#### 使用虚拟环境
```bash
# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate     # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 数据处理

首先运行数据处理脚本，生成训练所需的标签文件：

```bash
python dataset_process.py
```

这将生成以下文件：
- `all_labels.csv` - 完整数据集标签
- `train_labels.csv` - 训练集标签
- `val_labels.csv` - 验证集标签
- `test_labels.csv` - 测试集标签

### 3. 模型训练

```bash
python trash_classifier_model.py
```

训练完成后会生成：
- `best_trash_classifier.pth` - 最佳模型文件
- `training_curves.png` - 训练曲线图

### 4. 启动Web服务

```bash
python server_final.py
```

服务启动后访问：http://localhost:8000

## 🔧 调试配置

项目已配置VS Code调试环境，支持以下调试模式：

1. **Python: 当前文件 (deep_env)** - 调试当前打开的Python文件
2. **FastAPI服务器调试 (deep_env)** - 调试Web服务
3. **数据处理脚本调试 (deep_env)** - 调试数据处理流程
4. **模型训练调试 (deep_env)** - 调试模型训练过程
5. **Uvicorn模块调试 (deep_env)** - 调试Uvicorn服务器

### 调试步骤：
1. 在Cursor中打开项目
2. 按 `F5` 或点击调试按钮
3. 选择对应的调试配置
4. 设置断点开始调试

## 📊 数据格式

### 图片命名规范
```
{垃圾类别}_{垃圾桶容量类别}_{重量}.jpg
```

示例：
- `Glass_120L_33.31kg.jpg`
- `Metal_240L_18.58kg.jpg`
- `Paper_660L_45.73kg.jpg`
- `Platic_120L_10.00kg.jpg`

### 标签文件格式
CSV文件包含以下列：
- `image_path` - 图片文件路径
- `trash_type` - 垃圾类型（Glass, Metal, Paper, Plastic）
- `bin_capacity` - 垃圾桶容量（120L, 240L, 660L）
- `weight` - 重量（kg）
- `original_filename` - 原始文件名

## 🤖 模型架构

### 多模态融合模型
- **图片特征提取**: ResNet-50预训练模型
- **重量特征处理**: 全连接网络
- **特征融合**: 拼接后通过全连接层
- **双任务输出**: 垃圾类型分类 + 垃圾桶容量分类

### 模型特点
- 支持图片和重量信息的联合学习
- 使用预训练模型提高特征提取能力
- 双任务学习提高模型泛化性能
- 支持动态模型加载和更新

## 🌐 API接口

### 1. 图片分类预测
```http
POST /predict
Content-Type: multipart/form-data

参数:
- image: 图片文件
- weight: 重量（float）
```

响应示例：
```json
{
  "success": true,
  "predictions": {
    "trash_type": "Glass",
    "bin_capacity": "120L",
    "trash_confidence": 0.9234,
    "bin_confidence": 0.8765
  },
  "input": {
    "image_filename": "test.jpg",
    "weight": 25.5
  }
}
```

### 2. 模型上传
```http
POST /upload_model
Content-Type: multipart/form-data

参数:
- model_file: 模型文件(.pth)
```

### 3. 模型状态查询
```http
GET /model_status
```

### 4. 健康检查
```http
GET /health
```

## 🛠️ 故障排除

### 模型加载问题
如果遇到模型加载错误，可以使用修复工具：

```bash
python fix_model.py
```

### 常见问题

1. **PyTorch版本兼容性**
   - 确保PyTorch版本 >= 2.0.0
   - 使用 `weights_only=False` 参数加载模型

2. **依赖安装问题**
   - 确保Python版本 >= 3.8
   - 使用conda环境避免依赖冲突

3. **CUDA支持**
   - 自动检测GPU可用性
   - 支持CPU和GPU推理

## 📈 性能指标

### 数据集统计
- 总样本数: 96张图片
- 垃圾类型: 4类（玻璃、金属、塑料、纸片）
- 垃圾桶容量: 3种（120L、240L、660L）
- 数据分割: 训练集60% / 验证集20% / 测试集20%

### 模型性能
- 支持实时推理
- 内存占用: ~500MB
- 推理时间: <100ms（GPU）

## 🔮 未来计划

- [ ] 增加更多垃圾类型
- [ ] 优化模型架构
- [ ] 添加批量预测功能
- [ ] 支持视频流处理
- [ ] 移动端适配

## 📝 许可证

本项目采用MIT许可证，详见LICENSE文件。

## 🤝 贡献

欢迎提交Issue和Pull Request来改进项目！

## 📞 联系方式

如有问题，请通过以下方式联系：
- 提交GitHub Issue
- 发送邮件至项目维护者

---

**注意**: 本项目仅用于学习和研究目的，实际应用请根据具体需求进行调整和优化。
