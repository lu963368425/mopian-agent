# P5 商品事实与评价检索

商品页定期更新、独立模型审稿与可撤销的文案反馈见 [P6 操作说明](consumer-learning.md)。

上传商品图后可以直接说「帮我做一套商品展示图」。如有已入库的确切标识，可单独写「本品SKU=anker:a1383」。相似图、商品名和广告参考链接都不等于同款匹配。作品里的「查看选图依据 → 商品事实与消费评价」列出同款绑定、参考主题和可核对的链接。「卖点分析与品牌文案」展示通过评审的标题、副句、分项得分及最终选择。

## 数据范围

[首批来源](../knowledge/product_sources.jsonl)含 21 类、30 条经过整理的资料记录，其中有 16 份规格、6 段商品详情和 28 条公开买家评价的中文摘要。一个页面可以提供多种记录。样本来自公开零售商和品牌页面，未核验评论者身份、购买状态或激励关系。动态商品页可能调整排序、合并颜色变体或下架。摘要不含买家姓名，未把网站自动生成的评价总述当作单个买家的反馈。情感标签由人工整理，不能用于推算好评率。

例如，关于收纳充电线的反馈来自 [Best Buy 的充电宝评价](https://www.bestbuy.com/site/reviews/anker-power-bank-20k-87w-built-in-usb-c-cable-black/6644753?page=2)，型号资料来自 [Anker 的 A1383 规格](https://service.anker.com/product-description/a085g00000GjEw8AAF)。[Creative Pebble V3 产品页](https://en.creative.com/p/speakers/creative-pebble-v3?sku=51MF1700AA000)说明了同线供电和音频传输。[Ulta 的唇妆评价](https://www.ulta.com/p/always-on-longwear-matte-liquid-lipstick-xlsImpprod14411007?sku=2306278)提供了上唇观感与管内颜色差异的选购问题。对其他款式只迁移问题，不迁移参数、性能或买家结论。

## 决策流程

1. [只读检索索引](../app/application/retrieval/product_knowledge.py)按品类分组，同 SKU、文档类型和规范化内容去重。通过明确指定的完整 SKU 或核对过的抠图 RGBA 像素指纹绑定商品。多重匹配、跨品类和不同变体不会继承参数。只有规格和详情中的白名单短语可增加本品卖点。否定和冲突会撤销对应特征。规格里的单位值只用于同款人工复核，不替代平台要求的参数核验。
2. [主题词典](../knowledge/buyer_topics.toml)把评价映射到关注点。检索按同款关系、商品线索、用户关键词和情感等排序，最多取四条评价及每种资料各三条。只提取受控的关注点与购买动机。评价缺少本品支撑时只显示为待核对的问题。例如只有瓶身颜色时，不会根据另一款护肤品的用户反馈虚构取用泵。
3. [初稿](../app/application/design/marketing.py)在有对应本品事实时将受控线索带入已有视觉创作请求，不传评论全文、标识、URL 或竞品规格。无需新模型连接。[卖点工具](../app/application/tools/selling_copy.py)在合适时加一份消费场景稿，[评审](../app/application/evaluation/selling_review.py)先检查关键特征和未证实承诺，再按是否回应顾虑等维度选稿。明确文案、明确卖点和隐藏要求仍然优先。评审是规则打分，无法保证识别所有变体和近义表达。
4. 服务首次读取时构建内存索引，计划中保存来源 ID、链接和受控摘要，沿用主流程的断点和预算。没有匹配的评价时沿用原流程。来源文件不可用或校验失败时停用该次资料辅助。无需新业务表。本版没有后台抓取任务。

## 导入流程

可用本地获授权的页面归档提取 JSON-LD Product 的 additionalProperty、description 和直接关联的 reviewBody。页面中的变体须精确匹配 SKU 末段。非结构化页面需人工整理。提取工具不会联网、上传归档、写入数据库或自动发布。

```sh
.venv/bin/python -B -m scripts.product_knowledge check
.venv/bin/python -B -m scripts.product_knowledge draft page.html --page https://shop.example/items/123 --category 充电宝 --sku shop:123
.venv/bin/python -B -m scripts.product_knowledge fingerprint cutout.png
.venv/bin/python -B -m scripts.product_knowledge check reviewed.jsonl
```

草稿默认 `approved=false`。逐条检查来源、变体、否定词、广告语和个人信息，保留中文摘要。商品页不是买家评价，禁止混用。将已核实的资料设为 `approved=true`，评价可标 `positive`、`negative`、`mixed` 或 `neutral`。可在规格或详情行填入 `subject_sha256`，只绑定已核对过且有使用权的相同抠图。原始照片文件哈希、压缩图或近似图均不匹配。预置资料没有绑定测试图片。

将审核后的增量记录合并进独立的 `knowledge/product_catalog.jsonl`，保留已有记录，整份校验后在服务空闲时重启 API 与 Worker。原始归档、含身份信息的记录及未审核的草稿不应进入仓库。自有资料和已固化的测试集分开维护。

## 复现与结果

```sh
PYTHON_DOTENV_DISABLED=1 .venv/bin/python -B -m eval.marketing p5-replay --workers 3
PYTHON_DOTENV_DISABLED=1 .venv/bin/python -B -m eval.creative_report p5-replay --base p4-brand
```

复现需保留本机冻结快照、模型、字体、P4 原图及评测底图。使用新目录名。报告与同级原图目录通过相对路径关联。[逐款结果](../eval/baselines/p5-evidence.json)对应本地 `eval/runs/p5-evidence/report.html`。匿名盲选会隐藏选稿标签、评分和来源，可在本地导出投票。没有把内部评分当作投票。

- 同一批 42 款、168 张图，未使用测试 SKU、图片绑定或外部模型。39 款检索到评价，19 款有足够的本品证据参与评价辅助评审，8 款最终采用新增的消费场景稿。共改写 13 张卖点图，19 张沿用原文，10 张继续不叠加卖点。另有 2 张细节图因整套复评而换版，场景图、白底图的文件摘要均未改变。
- 19 款中，命中对应顾虑关键词的卖点文案由 15 款增至 18 款。此词表也参与选稿，只能衡量内部覆盖。B010、B031 两款充电宝仍用了同一对主副句。105 个不同标题比原版少 1 个。仍需同品类更多独立反馈与人工偏好验证。
- 内部卖点图审美均分从 3.7208 变为 3.7344，三张宣传图均分从 3.7221 变为 3.7278。6 款提升、7 款下降、29 款持平。剔除提升最大的 B001，余下 41 款均分由 3.7253 变为 3.7249。实物来源校验 168 张通过，不能代替文字事实核对。当前证据不足以说明整体设计或真实转化率提升。
- 另外单测和手工检查了精确型号的资料提取。A1383 的自带线来自规格，Pebble V3 的单线连接和 FreeSip 的锁扣来自详情。这三次检查不纳入 42 款统计。
