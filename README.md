**【道路障碍检测行人检测数据集】
Obstacle-dataset数据集是一个用于道路障碍物检测等任务的数据集。
数据集包含5066（训练集）+1266（验证集）+1583（测试集）张图片。
txt格式标注。
标注类型如下：
交通标志与设施：stop_sign，reflective_cone、warning_column、spherical_roadblock、pole
交通工具：bicycle、bus、truck、car、motorbike、tricycle
公共设施与物品：ashcan、fire_hydrant
生物类：person、dog**

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d005374c50be4abf86588271488e84d2.png)
道路障碍检测与行人检测数据集（Obstacle-dataset）

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6bcfaf45894540d3b318da5a3ca6c1bb.png)

### ✅ 一、数据集基本信息表

| 项目 | 内容 |
|------|------|
| **数据集名称** | Obstacle-dataset |
| **总图像数量** | 7,915 张 |
| **数据划分** | - 训练集：5,066 张<br>- 验证集：1,266 张<br>- 测试集：1,583 张 |
| **标注格式** | YOLO 格式（`.txt` 文件，每张图像对应一个标签文件） |
| **类别数量（nc）** | 14 类 |
| **类别列表（names）** | `['stop_sign', 'reflective_cone', 'warning_column', 'spherical_roadblock', 'pole', 'bicycle', 'bus', 'truck', 'car', 'motorbike', 'tricycle', 'ashcan', 'fire_hydrant', 'person', 'dog']` |
| **应用场景** | 智能交通、自动驾驶、道路巡检、行人安全预警 |

---

### ✅ 二、类别中文对照表

| 英文类别名 | 中文含义 |
|-----------|---------|
| stop_sign | 停止标志 |
| reflective_cone | 反光锥桶 |
| warning_column | 警示柱 |
| spherical_roadblock | 球形路障 |
| pole | 杆状物（如电线杆） |
| bicycle | 自行车 |
| bus | 公交车 |
| truck | 卡车 |
| car | 小汽车 |
| motorbike | 摩托车 |
| tricycle | 三轮车 |
| ashcan | 垃圾桶 |
| fire_hydrant | 消防栓 |
| person | 行人 |
| dog | 狗 |

> 💡 注：该数据集可用于 **多类目标检测**，尤其适合城市道路环境下的障碍物识别和行人检测任务。

---

### ✅ 三、模型验证结果统计表（基于您提供的日志）

| 类别 | 图像数 | 实例数 | Box(P) | Recall(R) | mAP@0.5 | mAP@0.5:0.95 |
|------|--------|--------|--------|-----------|----------|---------------|
| all | 1266 | 7992 | 0.674 | 0.567 | 0.612 | 0.419 |
| stop_sign | 185 | 217 | 0.803 | 0.664 | 0.727 | 0.602 |
| person | 517 | 2219 | 0.671 | 0.416 | 0.496 | 0.259 |
| bicycle | 133 | 263 | 0.588 | 0.361 | 0.398 | 0.206 |
| bus | 127 | 199 | 0.622 | 0.388 | 0.468 | 0.35 |
| truck | 278 | 430 | 0.595 | 0.242 | 0.326 | 0.208 |
| car | 484 | 2026 | 0.707 | 0.477 | 0.555 | 0.342 |
| motorbike | 107 | 223 | 0.496 | 0.453 | 0.464 | 0.253 |
| reflective_cone | 135 | 462 | 0.781 | 0.794 | 0.840 | 0.618 |
| ashcan | 192 | 283 | 0.783 | 0.746 | 0.788 | 0.631 |
| warning_column | 83 | 315 | 0.614 | 0.762 | 0.763 | 0.584 |
| spherical_roadblock | 74 | 280 | 0.852 | 0.882 | 0.915 | 0.724 |
| pole | 396 | 661 | 0.603 | 0.475 | 0.517 | 0.254 |
| dog | 100 | 135 | 0.475 | 0.407 | 0.371 | 0.188 |
| tricycle | 136 | 154 | 0.829 | 0.799 | 0.862 | 0.625 |
| fire_hydrant | 119 | 125 | 0.783 | 0.634 | 0.687 | 0.517 |

> 📊 **整体性能分析**：
> - **mAP@0.5**: 61.2% → 模型对大部分目标有较好检测能力
> - **mAP@0.5:0.95**: 41.9% → 在高IoU下仍有提升空间
> - **表现最佳类**：`spherical_roadblock`（mAP@0.5=91.5%）、`reflective_cone`（84.0%）
> - **较弱类**：`dog`（37.1%）、`truck`（32.6%）、`person`（49.6%）

---

### ✅ 四、建议优化方向

| 类别 | 问题 | 建议 |
|------|------|------|
| `person` | Precision 高但 Recall 低 | 增加小尺寸行人样本；使用更高分辨率输入 |
| `truck` / `bus` | 检测率偏低 | 收集更多遮挡/远距离车辆图像；增强数据 |
| `dog` | mAP 较低 | 与其他动物区分困难，需增加负样本或使用更复杂模型 |
| `pole` | Recall 仅 47.5% | 容易被误判为其他垂直结构，可加入上下文特征 |

---

### ✅ 五、后续可用代码（YOLOv8训练）

```python
from ultralytics import YOLO

# 加载模型
model = YOLO('yolov8n.pt')

# 训练
results = model.train(
    data='obstacle.yaml',
    epochs=150,
    imgsz=640,
    batch=16,
    name='obstacle_detection',
    device=0,
    patience=30,
    save=True
)

# 验证
metrics = model.val(data='obstacle.yaml', split='test')
print(f"mAP50: {metrics.box.map50:.3f}, mAP50-95: {metrics.box.map:.3f}")
```

> ✅ 数据集配置文件 `obstacle.yaml` 示例：
```yaml
path: ./Obstacle-dataset
train: images/train
val: images/val
test: images/test

nc: 14
names: ['stop_sign', 'reflective_cone', 'warning_column', 'spherical_roadblock', 'pole', 'bicycle', 'bus', 'truck', 'car', 'motorbike', 'tricycle', 'ashcan', 'fire_hydrant', 'person', 'dog']
```

---

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c51ce75f6b4440b9bffd01e16457d574.png)

