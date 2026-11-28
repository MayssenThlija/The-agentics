# 感知接口（Perception API）

OAK 相机 + 检测程序运行在**感知电脑**上，以 HTTP 服务的形式提供检测结果。
做模仿学习 / LLM 的同学在**自己的电脑**上通过网络调用，不需要相机、不需要装 depthai。

```
感知电脑 (OAK)                          你的电脑 (机械臂 + LeRobot)
perception_server.py  ── Wi-Fi/HTTP ──►  perception_client.py
```

## 1. 感知电脑：启动服务

```powershell
cd C:\2627\perception; python perception_server.py
```

- 端口 8000，会弹出一个预览窗口（`b` = 重拍背景，`q` = 退出）
- **不要同时运行 `detect_view.py`**：相机同一时间只能给一个程序用
- 第一次运行时 Windows 防火墙会弹窗，要点 **允许访问**，否则别的电脑连不上

当前感知电脑的地址：`http://10.172.216.173:8000`（换网络后 IP 会变，用 `ipconfig` 查）

## 2. 你的电脑：调用

只需要拷贝 **`perception_client.py` 这一个文件**（只用 Python 标准库，LeRobot 环境里直接能用）。

先测试连通：

```powershell
python perception_client.py http://10.172.216.173:8000
```

在代码里使用：

```python
from perception_client import Perception
p = Perception("http://10.172.216.173:8000")

p.health()                                 # 相机是否正常、有没有背景、找到放置区没有
p.objects()                                # 桌上所有物体
p.objects(zone="table")                    # 还没放进放置区的物体（= 待抓取）
p.objects(label="orange_box")              # 只要橙色盒子
p.in_drop(label="black_box")               # 黑盒子在放置区里吗 → True / False
p.wait_until_in_drop(label="orange_box", timeout=10)   # 最多等 10 秒，直到它进入放置区
p.capture_background()                     # 重拍背景（桌面必须清空，机械臂停在停放位置）
p.save_image("now.jpg")                    # 保存当前带标注的相机画面
```

## 3. 返回的物体格式

```json
{
  "label": "orange_box",      // orange_box | black_box | gland | object
  "color": "orange",          // orange | black | white | grey | green | ...
  "zone": "table",            // drop = 在黄色胶带框里, table = 其它地方
  "center_px": [223, 355],    // 物体中心在相机画面中的像素坐标 (640x480)
  "bbox": [191, 327, 71, 59], // x, y, 宽, 高（像素）
  "area_px": 3780,
  "height_mm": 67,            // 物体高度（黑色物体可能不准 / 为 null）
  "seen": "5/5 frames"        // 最近 5 帧里出现了几次（过滤闪烁）
}
```

- `gland` = cable gland（电缆密封头）；`object` = 其他颜色的小零件
- 结果是**最近 5 帧的投票结果**，物体刚放下 / 刚拿走时，等约 0.5 秒再查

## 4. 典型用法：抓取前后各看一眼

```python
from perception_client import Perception
p = Perception("http://10.172.216.173:8000")

todo = p.objects(zone="table", label="orange_box")
if todo:
    run_policy()   # 你自己的抓取：例如运行训练好的 ACT 策略（lerobot-record --policy.path=...）
    # 执行完，机械臂回到停放位置后再检查
    ok = p.wait_until_in_drop(label="orange_box", timeout=5)
    print("成功" if ok else "失败，重试")
```

⚠️ **检测时机械臂要停在停放位置**（拍背景时的位置）。机械臂伸进画面时，黑色舵机可能被认成 `black_box`。

## 5. HTTP 接口（任何语言都能调用，浏览器也能直接打开）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 相机 / 背景 / 放置区状态 |
| GET | `/objects?label=&color=&zone=&frames=5` | 物体列表，参数可选 |
| GET | `/check_drop?label=&color=` | `{"in_drop": true/false, ...}` |
| GET | `/image.jpg` | 当前带标注的画面 |
| POST | `/background` | 重拍背景 |

## 6. 连不上怎么办

1. 浏览器打开 `http://10.172.216.173:8000/health`，打不开就是网络问题
2. 感知电脑的防火墙是否点了"允许"（"公用网络"也要勾上）
3. 两台电脑必须在**同一个 Wi-Fi**。公共 Wi-Fi（如 KA-WLAN）经常禁止设备互相访问 →
   **用手机开热点，两台电脑都连这个热点**，再用 `ipconfig` 查新的 IP
