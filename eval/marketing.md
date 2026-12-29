# 营销文案配对回归

## 从需求到成图

创作时可以直接发底图。用户若补充“周末出游，想腾出手拍照”，主 Agent 把原话交给文案策划。检索只取商品线索，避免把受众当成新品名。已明确指定的标题、卖点和隐藏文字指令仍优先，白底图无新增文字。

[策划模块](../app/application/design/marketing.py) 用 [情境库](../knowledge/marketing.toml) 生成整组场景、卖点和细节文案，并与基础方案、可用的视觉和对话模型方案共同排序。情境库按品类记录目标顾客、购买顾虑、预期感受、触发词和三对主副标题。用户没指定时，这些描述都是假设。屏蔽风险表达只能降低误写概率，不能证明宣传语属实。涉及参数、OCR、品类与图片不符的情况仍需核对。

主模型沿用原有创建工具，在一次调用的 `ad_scene`、`ad_feature`、`ad_detail` 三个字段中按相同序号填写至多三组 `标题｜辅助句`，用中文分号分隔。策划按需求匹配、情境与语气、使用时刻、行动或收益、短句排版和用词重复程度给整套排序。用户明确的卖点和可用的本品线索会约束候选。工具结果显示参选组数和情绪方向。作品的 `plan.marketing` 保存简要依据，旧记录允许缺失此字段。只在独立评估中另外捕获备选全文。

## 复跑

沿用[独立盲测集](suites/blind-42.json)的原始商品、冻结的 `eval/runs/p21-gallery` 和上一版成图归档 `eval/runs/copy-final`。后者需要每款原始 JPEG、`copy.json`、`profile.json`、`result.json`。这些内部素材不随 Git 分发。本机需已准备本地检索、分割、审美模型和 Apple Vision。测试使用临时存储，关闭在线搜索和外部模型，运行固定工具顺序，不覆盖线上 API 或排队时间。

在项目根目录运行，版本变动后请换运行名。用旧运行名只会续算缺失项目，期间需保持源码、配置与图库一致。

```sh
.venv/bin/python -m eval.marketing marketing-release
.venv/bin/python -m eval.marketing marketing-target --contexts --workers 2
.venv/bin/python -m eval.marketing_report marketing-release --contexts marketing-target
```

第一行对 42 款使用同一个通用请求。第二行只追加 4 款受众场景，不进入 42 款统计。第三行校验对照两侧的商品标识、出图摘要和调用记录，再核对人群测试的检索图片顺序。只跑主回归时可省略第二行和第三行的 `--contexts marketing-target`。

直接打开 42 款交互报告（本地文件 `eval/runs/marketing-release/report.html`） 即可查看。报告供内部评估。

**导出完整离线包**　用 Finder 双击 [export-marketing.command](export-marketing.command)，或在项目根目录运行 `make export-marketing`。文件保存在 `runtime/exports/marketing-release.zip`。整体解压后打开 `comparison/report.html`，保留相邻的 `copy-final` 目录。仅打包现有报告和图片，无需启动模型。

## 读数

[本次汇总和四款受众对照](baselines/marketing-42.json) 只保留输入指纹、输出摘要和对照用的短句，便于之后核验版本。

单句标题去标点后统计。每款按场景、卖点和细节组成有序三元组，计算不同组合数。白底图比较文件 SHA-256。主体来源检查由渲染流程提供，不验证商品所有参数。审美分只反映本地图片评分器，组内文案分只用于同一商品的候选排序。样本在开发中已查看，这次属于配对回归，不能据此推算真实购买率。
