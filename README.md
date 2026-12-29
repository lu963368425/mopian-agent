# 墨片 Agent

为中小电商商家制作商品套图。上传一张商品底图，用一句话描述需求，墨片会识别商品、查找参考、策划文案和构图，合成四张 1600 × 1600 的 JPG。可以在对话中修改，也可以下载整套图片和设计方案。

| 场景海报 | 白底主图 | 卖点展示 | 细节特写 |
| --- | --- | --- | --- |
| ![海报](examples/verified-local/scene.jpg) | ![白底](examples/verified-local/white.jpg) | ![卖点](examples/verified-local/feature.jpg) | ![细节](examples/verified-local/detail.jpg) |

上图来自[历史耳机样例](docs/model-verification.md)。公开验收使用单独的合成样本，结果见[复现记录](docs/reproduction.md)。

## 一条命令启动

准备支持 `--wait` 的 Docker Compose 和可用网络。在本目录运行以下命令，无需本地安装 Python、Node、MySQL、Redis，也无需填 API Key。

```bash
docker compose up --build -d --wait --wait-timeout 1800
```

看到工作台健康后，打开 [http://127.0.0.1:18126](http://127.0.0.1:18126)。首次构建会下载依赖和模型。默认 `auto` 优先安装标准版，模型站点暂时不可达时用轻量版启动。运行 `docker compose logs -f bootstrap` 查看下载、建表、入库及最后一行的实际索引模式 `profile`。

1. 选择「本地助手」「本地合成」和「仅本地双库」。
2. 上传 [水瓶测试图](examples/queries/bottle.png)，输入「给这款水瓶做一套商品图」。还可试试[音箱](examples/queries/speaker.png)与[手提包](examples/queries/tote.png)。
3. 展开本地参考，查看商品主体库和设计库的候选。点击下载套图，核对四张成图和设计方案。

也可以自动提交测试任务。每次执行会在本项目的演示卷中新增一条对话和一套作品。

```bash
docker compose exec -T studio python -m scripts.smoke_demo
docker compose down
```

最后一条命令用于停止，保留数据。下次用相同的启动命令恢复。安装了 Make 时可执行 `make demo-test`，一次启动并验收全部三个品类。

## 按网络和电脑配置选择

| 模式 | 首次下载的额外权重 | 能力 |
| --- | ---: | --- |
| `lite` | 0 | 本地图像特征、双库检索、合成和导出 |
| `standard` | 约 315 MiB | 增加 CLIP 语义检索和 BGE 中文向量 |
| `full` | 约 1007 MiB | 另含 SigLIP 2、DINOv2、PaddleOCR、SAM 2.1 Tiny 和 ESPCN |

需要固定实验条件时可显式选择模式。指定 `standard` 或 `full` 后缺权重会报错。以下命令任选一条。

```bash
MOPIAN_MODELS=standard docker compose up --build -d --wait --wait-timeout 1800
MOPIAN_MODELS=full MOPIAN_PORT=18127 docker compose -p mopian-full up --build -d --wait --wait-timeout 1800
MOPIAN_MODELS=lite MOPIAN_PORT=18128 docker compose -p mopian-lite up --build -d --wait
```

后续命令沿用对应的 `-p` 项目名。Windows 或需要固定配置时，可复制 `.env.example` 为 `.env` 并修改底部的部署参数。详见[部署说明](docs/deployment.md)，包括离线权重、故障排查和自选外部模型。

## 系统如何运行

![系统架构](docs/system.svg)

- **工作台与调度**。React 前端由 FastAPI 托管。Redis Streams 分派任务，默认两个独立 Worker。SQLite 记录对话、任务状态和断点。
- **分析与创作**。Supervisor 协调商品分析、竞品检索、文案、视觉与评审五个角色。默认使用本地决策与合成，无须连接 Globex。外部模型决策需要额外配置。
- **商品与检索**。MySQL 8.4 保留商品和图像。主体库、设计库在同一个 SQLite 文件中分空间保存。增强配置另建 NumPy 索引。检索只提供参考，实物主体来自上传图。
- **示例数据**。随附[生成程序](scripts/demo_catalog.py)，自动导入 3 类 15 款商品，每款各 1 张主图和详情图。查询图另留，不进入样例库。几何示例用于验证数据流，无法用来衡量真实商品识别准确率。

[架构与代码入口](docs/architecture.md) · [开发指南](GUIDE.md) · [原生安装](GUIDE.md#快速启动) · [自有授权素材导入](docs/visual-library.md) · [历史评测](eval/README.md)

## 复现范围与授权

公开版可以从空库完成一次本地套图交付。历史 100 款和 42 款评测的私有原图、业务库、用户作品、个人配置和密钥不分发。历史汇总可供检查，无法据此重放原始实验。Linux 容器不提供 macOS 的 Apple Vision。使用复杂背景时建议上传透明图或纯色底图。

自有代码和程序生成的示例以 [MIT](LICENSE) 许可提供。字体、场景素材、第三方模型和商品资料有各自的授权范围，参见[资源说明](assets/README.md)和[模型清单](docs/deployment.md#模型来源)。本配置供本机使用，端口只绑定回环地址。
