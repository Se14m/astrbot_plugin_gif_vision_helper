# AstrBot 插件：GIF Vision Helper

> **版本**：v1.0 ｜ **作者**：YanL & _Se14m ｜ **类型**：vibe coding 产物 🎨

> [!NOTE]
> 本项目为 **vibe coding 产物**，由 _Se14m 与 AI 结对协作完成，
> 代码结构以“能跑、能修、能交付”为优先，欢迎 issue / PR 一起打磨。

---

## 插件介绍

`GIF Vision Helper` 是一个 AstrBot 插件，解决一个很常见的问题：

**QQ 里发过来的 GIF 动图，多模态模型根本看不懂。**

原因在于：AstrBot 把 GIF 下载到本地后，直接以单张图片喂给视觉模型，
要么报 `image: unknown format`，要么只描述第一帧，完全丢失动作信息。

本插件的做法是：在图片请求发给模型 **之前**，把 GIF 动图拆成多帧静态 JPEG，
再以多图形式一起交给视觉模型，让它真正按“动图”来理解动作、表情变化和场景。

## 功能特性

- 🔍 **魔数识别 GIF**：按文件头 `GIF8` 魔数判断，不依赖文件扩展名（QQ 缓存常把 GIF 存成 .jpg/.png）
- 🎞️ **多帧抽样**：根据总帧数与文件大小自适应抽样 3～6 帧代表性画面，统一压缩到合适分辨率
- 🔀 **兼容替换**：第一帧覆盖原始临时文件路径，其余帧追加进 `image_urls`，不破坏原有调用链
- 💬 **提示注入**：自动在本次请求前插入系统提示，引导模型按“动图多帧”理解
- 🧹 **自动清理**：插件生成的临时帧文件后台异步清理，不污染 AstrBot 的 temp 目录
- 🖼️ **静态图无感**：普通图片完全不受影响，不会被改写

## 工作原理

```
QQ GIF 消息
   ↓  AstrBot 下载到 temp（可能被存成 .jpg 后缀）
   ↓  插件 on_llm_request 钩子触发
   ↓  读取魔数 → 确认是 GIF
   ↓  Pillow 解码 → 抽样 3~6 帧 → 压缩为 JPEG
   ↓  第 1 帧覆盖原路径，其余帧追加 image_urls
   ↓  注入“GIF 抽帧”系统提示
   ↓  多模态模型一次看到多帧 → 正确描述动图
```

## 安装与使用

1. 将本插件目录放到 AstrBot 的 `data/plugins` 目录：

```
AstrBot/
  data/
    plugins/
      astrbot_plugin_gif_vision_helper/
        main.py
        metadata.yaml
        README.md
```

2. 确保 `requirements.txt` 中的依赖已安装（`Pillow`）。
3. 在 AStrBot WebUI 中**重载插件**（或重启 AstrBot）。
4. 往群里发一张 GIF，看到如下日志即生效：

```
[astrbot_plugin_gif_vision_helper] on_llm_request 捕获到图片请求，尝试处理 GIF: /AstrBot/data/temp/xxx.gif
[astrbot_plugin_gif_vision_helper] GIF 已拆分为 N 帧 JPEG，image_urls 数量从 1 → N
```

## 配置

支持在 **AStrBot WebUI → 插件管理 → 本插件详情页** 中直接配置（保存后生效，修改后建议热重载插件）：

| 配置项 | 说明 | 默认值 |
| --- | --- | --- |
| `max_side` | 帧图最长边（像素），超过则等比压缩 | 768 |
| `jpeg_quality` | 抽帧 JPEG 压缩质量（1-100） | 90 |
| `min_frames` | 最小抽样帧数 | 3 |
| `max_frames` | 最大抽样帧数（建议 ≤10，避免图片 token 消耗过大） | 6 |
| `inject_prompt` | 是否注入“GIF 动图抽帧”系统提示 | 开启 |
| `cleanup_ttl_hours` | 临时帧文件自动清理时长（小时） | 24 |

抽帧数按 GIF 总帧数在 `min_frames` ~ `max_frames` 之间自适应；文件超过 5MB / 10MB 时自动少抽 1 / 2 帧。

## 效果示例

| 场景 | 未装插件 | 安装本插件后 |
| --- | --- | --- |
| 发送 GIF | 报 `image: unknown format` 或只描述第一帧 | 按时间顺序描述动作、表情变化 |
| 发送静态图 | 正常 | 正常（不受影响） |

## 注意事项

- 只处理 AstrBot 已下载到本地 temp 目录的图片消息
- 大体积 / 高帧数 GIF 处理稍慢（解码 + 抽帧是必要开销）
- 需要多模态模型支持**多图输入**，并通过 OpenAI 兼容接口接入 AstrBot
- 依赖 `Pillow` 进行 GIF 解码与图像缩放

## 致谢

- 部分临时文件管理与提示注入思路参考自
  [piexian/astrbot_plugin_gif_to_video](https://github.com/piexian/astrbot_plugin_gif_to_video)，特此感谢
- 调试过程中解决了 AStrBot 图片转述与插件钩子的执行顺序冲突、命名空间冲突等问题，
  详见插件代码注释

## 作者

- **YanL**：插件原作者（思路与初版实现）
- **_Se14m**：接手维护、修复与重构（vibe coding 产物 🎨，由 AI 辅助编写与修正）
