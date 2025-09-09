from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io
import os
import uvicorn
import logging
import pickle

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 全局变量存储模型和编码器
model = None
trash_encoder = None
bin_encoder = None
weight_mean = None
weight_std = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 模型类定义（与训练代码保持一致）
class TrashClassifier(nn.Module):
    """
    垃圾分类模型：融合图片特征和重量特征
    """
    def __init__(self, num_trash_classes=4, num_bin_classes=3, pretrained=True):
        super(TrashClassifier, self).__init__()
        
        # 使用预训练的ResNet作为图片特征提取器
        self.image_backbone = models.resnet50(pretrained=pretrained)
        # 移除最后的分类层
        self.image_backbone = nn.Sequential(*list(self.image_backbone.children())[:-1])
        
        # 图片特征维度
        image_feature_dim = 2048
        
        # 重量特征处理
        self.weight_fc = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # 特征融合
        self.fusion_fc = nn.Sequential(
            nn.Linear(image_feature_dim + 128, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # 分类头
        self.trash_classifier = nn.Linear(256, num_trash_classes)
        self.bin_classifier = nn.Linear(256, num_bin_classes)
        
    def forward(self, image, weight):
        # 提取图片特征
        image_features = self.image_backbone(image)
        image_features = image_features.view(image_features.size(0), -1)
        
        # 处理重量特征
        weight_features = self.weight_fc(weight.unsqueeze(1))
        
        # 特征融合
        combined_features = torch.cat([image_features, weight_features], dim=1)
        fused_features = self.fusion_fc(combined_features)
        
        # 分类
        trash_output = self.trash_classifier(fused_features)
        bin_output = self.bin_classifier(fused_features)
        
        return trash_output, bin_output

def load_model(model_path: str):
    """
    加载模型和相关的编码器 - 修复版本
    """
    global model, trash_encoder, bin_encoder, weight_mean, weight_std
    import torch
    try:
        logger.info(f"开始加载模型: {model_path}")

        # 方法1: 尝试使用weights_only=False加载（适用于PyTorch 2.6+）
        try:
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
            logger.info("✅ 使用weights_only=False成功加载模型")
        except Exception as e1:
            logger.warning(f"❌ 使用weights_only=False加载失败: {e1}")

            # 方法2: 尝试使用安全全局变量
            try:
                import torch.serialization
                # 添加sklearn相关类到安全全局变量
                torch.serialization.add_safe_globals([
                    'sklearn.preprocessing._label.LabelEncoder',
                    'sklearn.preprocessing._label',
                    'sklearn.preprocessing',
                    'sklearn'
                ])
                checkpoint = torch.load(model_path, map_location=device, weights_only=True)
                logger.info("✅ 使用安全全局变量成功加载模型")
            except Exception as e2:
                logger.warning(f"❌ 使用安全全局变量加载失败: {e2}")

                # 方法3: 使用pickle直接加载，尝试不同编码
                checkpoint = None
                encodings = ['latin1', 'bytes', 'utf-8']

                for encoding in encodings:
                    try:
                        with open(model_path, 'rb') as f:
                            if encoding == 'bytes':
                                checkpoint = pickle.load(f, encoding=encoding)
                                # 转换bytes keys to strings
                                if isinstance(checkpoint, dict):
                                    new_checkpoint = {}
                                    for key, value in checkpoint.items():
                                        if isinstance(key, bytes):
                                            new_key = key.decode('utf-8', errors='ignore')
                                        else:
                                            new_key = key
                                        new_checkpoint[new_key] = value
                                    checkpoint = new_checkpoint
                            else:
                                checkpoint = pickle.load(f, encoding=encoding)
                        logger.info(f"✅ 使用pickle with {encoding}编码成功加载模型")
                        break
                    except Exception as e3:
                        logger.warning(f"❌ 使用pickle with {encoding}编码失败: {e3}")
                        continue

                if checkpoint is None:
                    raise Exception("所有加载方法都失败了")

        # 验证必要的数据
        required_keys = ['model_state_dict', 'trash_encoder', 'bin_encoder', 'weight_mean', 'weight_std']
        missing_keys = [key for key in required_keys if key not in checkpoint]

        if missing_keys:
            logger.error(f"❌ 模型文件缺少必要的键: {missing_keys}")
            return False

        # 创建模型实例
        model = TrashClassifier(num_trash_classes=4, num_bin_classes=3, pretrained=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()

        # 加载编码器和统计信息
        trash_encoder = checkpoint['trash_encoder']
        bin_encoder = checkpoint['bin_encoder']
        weight_mean = checkpoint['weight_mean']
        weight_std = checkpoint['weight_std']

        logger.info(f"✅ 模型加载成功: {model_path}")
        logger.info(f"🗑️ 垃圾类型: {trash_encoder.classes_}")
        logger.info(f"🗂️ 垃圾桶类型: {bin_encoder.classes_}")
        logger.info(f"⚖️ 重量统计 - 均值: {weight_mean}, 标准差: {weight_std}")

        return True

    except Exception as e:
        logger.error(f"❌ 模型加载失败: {str(e)}")
        return False

def create_dummy_model():
    """
    创建一个虚拟模型用于测试
    """
    try:
        from sklearn.preprocessing import LabelEncoder
        
        logger.info("创建虚拟模型...")
        
        # 创建虚拟模型
        class DummyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(10, 4)
            
            def forward(self, x):
                return self.linear(x)
        
        dummy_model = DummyModel()
        
        # 创建虚拟编码器
        trash_encoder = LabelEncoder()
        trash_encoder.fit(['Glass', 'Metal', 'Paper', 'Plastic'])
        
        bin_encoder = LabelEncoder()
        bin_encoder.fit(['120L', '240L', '660L'])
        
        # 创建检查点
        checkpoint = {
            'model_state_dict': dummy_model.state_dict(),
            'trash_encoder': trash_encoder,
            'bin_encoder': bin_encoder,
            'weight_mean': 30.0,
            'weight_std': 20.0,
            'epoch': 0
        }
        
        # 保存模型
        torch.save(checkpoint, 'dummy_model.pth', _use_new_zipfile_serialization=False)
        logger.info("✅ 虚拟模型创建完成: dummy_model.pth")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ 创建虚拟模型失败: {e}")
        return False

def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    """
    预处理图片
    """
    try:
        # 打开图片
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # 定义变换
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # 应用变换
        image_tensor = transform(image).unsqueeze(0)  # 添加batch维度
        
        return image_tensor
        
    except Exception as e:
        logger.error(f"图片预处理失败: {str(e)}")
        raise HTTPException(status_code=400, detail=f"图片预处理失败: {str(e)}")

def preprocess_weight(weight: float) -> torch.Tensor:
    """
    预处理重量数据
    """
    try:
        # 标准化重量
        weight_normalized = (weight - weight_mean) / weight_std
        weight_tensor = torch.tensor(weight_normalized, dtype=torch.float32).unsqueeze(0)
        
        return weight_tensor
        
    except Exception as e:
        logger.error(f"重量预处理失败: {str(e)}")
        raise HTTPException(status_code=400, detail=f"重量预处理失败: {str(e)}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    应用生命周期管理
    """
    # 启动时执行
    logger.info("🚀 应用启动中...")

    # 检查是否有默认模型文件
    default_model_path = "best_trash_classifier.pth"
    if os.path.exists(default_model_path):
        logger.info("📁 发现默认模型文件，正在加载...")
        print(torch.__version__)
        if load_model(default_model_path):
            logger.info("✅ 默认模型加载成功")
        else:
            logger.warning("❌ 默认模型加载失败，尝试创建虚拟模型...")
            if create_dummy_model():
                if load_model("dummy_model.pth"):
                    logger.info("✅ 虚拟模型加载成功")
                else:
                    logger.error("❌ 虚拟模型加载失败")
            else:
                logger.error("❌ 无法创建虚拟模型")
    else:
        logger.warning("⚠️ 未找到默认模型文件，创建虚拟模型...")
        if create_dummy_model():
            if load_model("dummy_model.pth"):
                logger.info("✅ 虚拟模型加载成功")
            else:
                logger.error("❌ 虚拟模型加载失败")
        else:
            logger.error("❌ 无法创建虚拟模型")
    
    logger.info("🎉 应用启动完成")
    
    yield
    
    # 关闭时执行
    logger.info("🛑 应用关闭中...")

# 创建FastAPI应用
app = FastAPI(
    title="垃圾分类API", 
    description="基于图片和重量的垃圾分类服务", 
    version="1.0.0",
    lifespan=lifespan
)

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", response_class=HTMLResponse)
async def root():
    """
    返回简单的HTML页面用于测试
    """
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>垃圾分类API</title>
        <meta charset="utf-8">
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; background-color: #f5f5f5; }
            .container { max-width: 800px; margin: 0 auto; background-color: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            .form-group { margin: 20px 0; }
            label { display: block; margin-bottom: 5px; font-weight: bold; color: #333; }
            input[type="file"], input[type="number"] { width: 100%; padding: 10px; border: 1px solid #ddd; border-radius: 5px; }
            input[type="submit"] { background-color: #4CAF50; color: white; padding: 12px 24px; border: none; cursor: pointer; border-radius: 5px; font-size: 16px; }
            input[type="submit"]:hover { background-color: #45a049; }
            .section { border: 1px solid #ddd; padding: 20px; margin: 20px 0; border-radius: 8px; background-color: #fafafa; }
            .status { padding: 15px; margin: 10px 0; border-radius: 5px; }
            .success { background-color: #d4edda; color: #155724; border: 1px solid #c3e6cb; }
            .error { background-color: #f8d7da; color: #721c24; border: 1px solid #f5c6cb; }
            .info { background-color: #d1ecf1; color: #0c5460; border: 1px solid #bee5eb; }
            h1 { color: #2c3e50; text-align: center; }
            h2 { color: #34495e; border-bottom: 2px solid #3498db; padding-bottom: 10px; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🗑️ 垃圾分类API服务</h1>
            
            <div class="section">
                <h2>📊 模型状态</h2>
                <div id="model-status">正在检查模型状态...</div>
            </div>
            
            <div class="section">
                <h2>🔍 功能1: 图片分类</h2>
                <form id="predict-form" enctype="multipart/form-data">
                    <div class="form-group">
                        <label for="image">上传图片:</label>
                        <input type="file" id="image" name="image" accept="image/*" required>
                    </div>
                    <div class="form-group">
                        <label for="weight">重量 (kg):</label>
                        <input type="number" id="weight" name="weight" step="0.01" required>
                    </div>
                    <div class="form-group">
                        <input type="submit" value="🔮 开始预测">
                    </div>
                </form>
                <div id="predict-result"></div>
            </div>
            
            <div class="section">
                <h2>📤 功能2: 上传模型</h2>
                <form id="upload-form" enctype="multipart/form-data">
                    <div class="form-group">
                        <label for="model_file">上传模型文件 (.pth):</label>
                        <input type="file" id="model_file" name="model_file" accept=".pth" required>
                    </div>
                    <div class="form-group">
                        <input type="submit" value="📥 上传并加载模型">
                    </div>
                </form>
                <div id="upload-result"></div>
            </div>
            
            <div class="section">
                <h2>📚 API文档</h2>
                <p><a href="/docs" target="_blank">📖 Swagger UI</a></p>
                <p><a href="/redoc" target="_blank">📋 ReDoc</a></p>
            </div>
        </div>

        <script>
            // 检查模型状态
            async function checkModelStatus() {
                try {
                    const response = await fetch('/model_status');
                    const data = await response.json();
                    const statusDiv = document.getElementById('model-status');
                    
                    if (data.model_loaded) {
                        statusDiv.innerHTML = `
                            <div class="status success">
                                ✅ 模型已加载<br>
                                📱 设备: ${data.device}<br>
                                🗑️ 垃圾类型: ${data.trash_classes ? data.trash_classes.join(', ') : 'N/A'}<br>
                                🗂️ 垃圾桶类型: ${data.bin_classes ? data.bin_classes.join(', ') : 'N/A'}
                            </div>
                        `;
                    } else {
                        statusDiv.innerHTML = `
                            <div class="status error">
                                ❌ 模型未加载，请先上传模型文件
                            </div>
                        `;
                    }
                } catch (error) {
                    document.getElementById('model-status').innerHTML = `
                        <div class="status error">
                            ❌ 无法获取模型状态: ${error.message}
                        </div>
                    `;
                }
            }

            // 预测表单处理
            document.getElementById('predict-form').addEventListener('submit', async function(e) {
                e.preventDefault();
                
                const formData = new FormData();
                const imageFile = document.getElementById('image').files[0];
                const weight = document.getElementById('weight').value;
                
                if (!imageFile || !weight) {
                    alert('请选择图片并输入重量');
                    return;
                }
                
                formData.append('image', imageFile);
                formData.append('weight', weight);
                
                const resultDiv = document.getElementById('predict-result');
                resultDiv.innerHTML = '<div class="status info">🔄 正在预测...</div>';
                
                try {
                    const response = await fetch('/predict', {
                        method: 'POST',
                        body: formData
                    });
                    
                    const data = await response.json();
                    
                    if (data.success) {
                        resultDiv.innerHTML = `
                            <div class="status success">
                                ✅ 预测成功！<br>
                                🗑️ 垃圾类型: <strong>${data.predictions.trash_type}</strong> (置信度: ${(data.predictions.trash_confidence * 100).toFixed(1)}%)<br>
                                🗂️ 垃圾桶类型: <strong>${data.predictions.bin_capacity}</strong> (置信度: ${(data.predictions.bin_confidence * 100).toFixed(1)}%)<br>
                                ⚖️ 输入重量: ${data.input.weight} kg
                            </div>
                        `;
                    } else {
                        resultDiv.innerHTML = `
                            <div class="status error">
                                ❌ 预测失败: ${data.detail || '未知错误'}
                            </div>
                        `;
                    }
                } catch (error) {
                    resultDiv.innerHTML = `
                        <div class="status error">
                            ❌ 请求失败: ${error.message}
                        </div>
                    `;
                }
            });

            // 上传表单处理
            document.getElementById('upload-form').addEventListener('submit', async function(e) {
                e.preventDefault();
                
                const formData = new FormData();
                const modelFile = document.getElementById('model_file').files[0];
                
                if (!modelFile) {
                    alert('请选择模型文件');
                    return;
                }
                
                formData.append('model_file', modelFile);
                
                const resultDiv = document.getElementById('upload-result');
                resultDiv.innerHTML = '<div class="status info">🔄 正在上传模型...</div>';
                
                try {
                    const response = await fetch('/upload_model', {
                        method: 'POST',
                        body: formData
                    });
                    
                    const data = await response.json();
                    
                    if (data.success) {
                        resultDiv.innerHTML = `
                            <div class="status success">
                                ✅ ${data.message}<br>
                                📁 文件名: ${data.model_filename}
                            </div>
                        `;
                        // 重新检查模型状态
                        checkModelStatus();
                    } else {
                        resultDiv.innerHTML = `
                            <div class="status error">
                                ❌ 上传失败: ${data.detail || '未知错误'}
                            </div>
                        `;
                    }
                } catch (error) {
                    resultDiv.innerHTML = `
                        <div class="status error">
                            ❌ 上传失败: ${error.message}
                        </div>
                    `;
                }
            });

            // 页面加载时检查模型状态
            checkModelStatus();
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.post("/predict")
async def predict(
    image: UploadFile = File(..., description="上传的图片文件"),
    weight: float = Form(..., description="重量(kg)")
):
    """
    预测垃圾类型和垃圾桶类型
    """
    # 检查模型是否已加载
    if model is None:
        raise HTTPException(status_code=500, detail="模型未加载，请先上传模型文件")
    
    # 检查文件类型
    if not image.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="文件必须是图片格式")
    
    try:
        # 读取图片数据
        image_bytes = await image.read()
        
        # 预处理图片和重量
        image_tensor = preprocess_image(image_bytes)
        weight_tensor = preprocess_weight(weight)
        
        # 移动到设备
        image_tensor = image_tensor.to(device)
        weight_tensor = weight_tensor.to(device)
        
        # 进行预测
        with torch.no_grad():
            trash_output, bin_output = model(image_tensor, weight_tensor)
            
            # 获取预测结果
            trash_probs = torch.softmax(trash_output, dim=1)
            bin_probs = torch.softmax(bin_output, dim=1)
            
            trash_pred = torch.argmax(trash_output, dim=1).item()
            bin_pred = torch.argmax(bin_output, dim=1).item()
            
            # 解码标签
            trash_type = trash_encoder.inverse_transform([trash_pred])[0]
            bin_capacity = bin_encoder.inverse_transform([bin_pred])[0]
            
            # 获取置信度
            trash_confidence = trash_probs[0][trash_pred].item()
            bin_confidence = bin_probs[0][bin_pred].item()
        
        # 返回结果
        result = {
            "success": True,
            "predictions": {
                "trash_type": trash_type,
                "bin_capacity": bin_capacity,
                "trash_confidence": round(trash_confidence, 4),
                "bin_confidence": round(bin_confidence, 4)
            },
            "input": {
                "image_filename": image.filename,
                "weight": weight
            }
        }
        
        logger.info(f"预测成功: {trash_type}, {bin_capacity}")
        return JSONResponse(content=result)
        
    except Exception as e:
        logger.error(f"预测失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"预测失败: {str(e)}")

@app.post("/upload_model")
async def upload_model(model_file: UploadFile = File(..., description="模型文件(.pth)")):
    """
    上传并加载新的模型文件
    """
    # 检查文件类型
    if not model_file.filename.endswith('.pth'):
        raise HTTPException(status_code=400, detail="文件必须是.pth格式")
    
    try:
        # 读取模型文件
        model_bytes = await model_file.read()
        
        # 保存到临时文件
        temp_model_path = f"temp_{model_file.filename}"
        with open(temp_model_path, "wb") as f:
            f.write(model_bytes)
        
        # 尝试加载模型
        if load_model(temp_model_path):
            # 加载成功，保存为新的默认模型
            new_model_path = "best_trash_classifier.pth"
            if os.path.exists(new_model_path):
                os.remove(new_model_path)
            os.rename(temp_model_path, new_model_path)
            
            result = {
                "success": True,
                "message": "模型上传并加载成功",
                "model_filename": model_file.filename
            }
            
            logger.info(f"模型上传成功: {model_file.filename}")
            return JSONResponse(content=result)
        else:
            # 加载失败，删除临时文件
            if os.path.exists(temp_model_path):
                os.remove(temp_model_path)
            raise HTTPException(status_code=400, detail="模型文件格式错误或损坏")
            
    except Exception as e:
        logger.error(f"模型上传失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"模型上传失败: {str(e)}")

@app.get("/model_status")
async def model_status():
    """
    获取模型状态
    """
    status = {
        "model_loaded": model is not None,
        "device": str(device),
        "trash_classes": trash_encoder.classes_.tolist() if trash_encoder else None,
        "bin_classes": bin_encoder.classes_.tolist() if bin_encoder else None,
        "weight_stats": {
            "mean": weight_mean,
            "std": weight_std
        } if weight_mean is not None else None
    }
    
    return JSONResponse(content=status)

@app.get("/health")
async def health_check():
    """
    健康检查
    """
    return {"status": "healthy", "model_loaded": model is not None}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)