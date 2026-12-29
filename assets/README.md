# 商业排版资源与演示素材

## 第十一阶段空器皿

两件道具由内置 imagegen 工具独立生成，透明背景，1536 × 1024 像素。没有传入商品或参考图。原始 PNG 和前沿标定一一对应。更换道具时同步校准 `app/infrastructure/composition/rim.py` 和 `app/infrastructure/composition/fusion.py` 的文件摘要。以下为生成时的完整提示词。

### props/apricot.png

Transparent product photography prop cutout for a snack advertisement. Landscape 3:2 image. One single EMPTY delicious apricot-orange glazed ceramic dipping bowl, low wide gently curved body, slim rounded lip and very subtle low foot, pale peach interior, richer honey tangerine exterior, small natural speckled flecks in the satin glaze. Perfectly level, perfectly centered straight-on long-lens tabletop photograph, low viewing angle looking only 9 degrees downward into the empty bowl so the mouth forms a narrow horizontal ellipse. Entire bowl width about 3.2 times its height. Soft warm key light from upper left and natural inner shading, crisp realistic rim sparkle, high-end still life. Isolated object only on transparent alpha, fully within frame almost full width with a little clear margin all around. No food or filling, no utensils, no marks or text or pattern, no surface or shadows outside the object.

### props/origami.png

Transparent photographic prop cutout for an editorial snack advertisement. Landscape 3:2. A single EMPTY natural ivory unbleached lightly textured paper serving boat tray, open on top, like a hand folded French fry carton boat. Symmetric trapezoid lower part with triangular envelope folds on the front, a nearly horizontal front lip dipping just slightly at center and two neat pointed upturned corners at the left and right tips, elegant visible creases. The middle is wide open. NO center sail, no tall origami peak, NO filling. Camera perfectly level from directly in FRONT looking only 8 degrees down. The boat is 3 times wider than tall, almost fills the width but entire object visible. Realistic subtle kraft paper fiber texture, sunny soft studio light from upper left, delicate cast shadows in folds. Nothing else, fully transparent alpha outside the prop, no ground, no shadows outside object, no contents, no food, no graphics, no text.

## 中文字体

字体以 Google Fonts 的原始 TTF 随项目分发，许可证位于 `fonts/` 的对应 OFL 文件，保留原作者版权。可变字体仅修改了本地文件名。

| 用途 | 上游 | 文件 SHA-256 |
| --- | --- | --- |
| 特黑标题与中黑说明 | [Noto Sans SC](https://github.com/google/fonts/tree/main/ofl/notosanssc) | `a3041811a78c361b1de50f953c805e0244951c21c5bd412f7232ef0d899af0da` |
| 紧凑标题与题签 | [站酷庆科黄油体](https://github.com/google/fonts/tree/main/ofl/zcoolqingkehuangyou) | `54f0c0df4308cd74cd0f2fd3494ae054dbc4a1fd6fa7d71f4807eb4cdd8b4136` |
| 手写标题 | [Ma Shan Zheng](https://github.com/google/fonts/tree/main/ofl/mashanzheng) | `6d2546bb189c732a8ca29af9e22457b152387d158aa459e4ac2ce1e51788b7fb` |

## 审美预测

[LAION-AI/aesthetic-predictor](https://github.com/LAION-AI/aesthetic-predictor) 的 `sa_0_4_vit_b_32_linear.pth`，上游文件 SHA-256 为 `c7b14cead230694acc7b9447974d3cad78003c72da032e402a303b6c2429e85f`。原项目的 MIT 许可见 [aesthetic/LICENSE](aesthetic/LICENSE)。按顺序读取压缩包的 `archive/data/0` 与 `archive/data/1`，保留原有 512 个权重和 1 个偏置，拼为 513 个小端 float32。加载时核验长度与摘要，不执行上游 pickle。图像编码器复用[已安装的 CLIP](../docs/visual-library.md)。

## 电商广告审美模型

[ad-ratings-v1.csv](aesthetic/ad-ratings-v1.csv) 仅含图片摘要、等级和分组。按本地设计库 ID 排序后用 NumPy 种子 117 打乱，排除演示图、缺少向量、重复商品和与已选样本余弦相似度高于 0.954 的图片。前 216 款训练，另 54 款留出。Codex 看图后按商品清晰度、文案层级、光影与干扰程度打分。1 分指内容严重受干扰，3 分为主体可辨但设计普通，5 分为构图、光色和卖点表达俱佳。标注来自单一评审，未收集购买或点击数据。

[训练脚本](../scripts/train_ad_ranker.py) 读取本地 CLIP 缓存，对归一化向量做带截距的岭回归，正则强度 0.45。运行 `.venv/bin/python -m scripts.train_ad_ranker` 复核固定版本，使用 `--cache` 指定对应的向量快照。缺少训练图片的向量时仍可直接加载随项目分发的权重。加 `--output 新文件` 可导出 512 维线性权重和偏置。发布时需同步核对 [AD_DIGEST](../app/infrastructure/rendering/aesthetic.py)。

留出集的 1,099 对不同等级样本中，模型排序与项目评分一致的比例为 87.90%，LAION 为 60.78%，同分按半对计算。多个样本对可能包含同一张图片。该结果仅评价跨商品的内部标注一致性，尚未验证同款不同版式的消费者偏好。

## 场景道具

木质托板与枝叶来自 Poly Haven 的 [Wooden Cutting Board](https://polyhaven.com/a/wooden_cutting_board) 和 [Shrub 04](https://polyhaven.com/a/shrub_04)，使用 [CC0](https://polyhaven.com/license) 许可的 1K 网格和纹理。随项目提供预渲染透明层，运行时无需下载。它们只用作环境装饰。

复现时将两份 glTF 和二进制分别命名为 `board.gltf`、`board.bin`、`shrub.gltf`、`shrub.bin`，将 JPG 纹理命名为 `wooden_cutting_board_diff.jpg`、`shrub_04_diff.jpg`、`shrub_04_alpha.jpg`。在项目根目录运行 `.venv/bin/python -m scripts.bake_scene_props 输入目录 新输出目录`。脚本针对这两个特定网格，进行透视投影、深度测试和纹理采样。核查产物后与 [fusion.py](../app/infrastructure/composition/fusion.py) 中的摘要比对。

## 演示素材

四张图均由内置 imagegen 生成。耳机是虚构示例商品，三张空景用于离线合成。以下是原始提示词。

## headphones.png

Use case: product-mockup. Asset: one original product photo for an e-commerce design studio demo. Square aspect, high-end studio still life photograph of a single pair of distinct premium wireless over-ear headphones with perfectly matte pale sage pistachio-green rounded shells, finely stitched matching softly gathered sage cushions, brushed champagne silver aluminum sliders showing, a subtle round knurled metal dial and small port. Original design. Three-quarter view from front, slightly turned to the right to show one cushion and outer cup, headband up, headphones resting upright, fills about 82% of the square with generous even margin. Seamless pure flat white background #FFFFFF, clean high contrast edges, absolutely no cast shadows, white through the gaps, no reflection. Softbox light from top left. Tactile fabric headband, highly detailed realistic materials, soft natural depth, crisp catalog photography. No logos, writing, markings, text, watermark, people, wires, stand or props.

## daylight.png

Use case: photorealistic-natural. Asset: a square empty photographic background for a luxury product studio compositor. Photograph an EMPTY beautifully lit pale cream travertine limestone table surface with an elegant slightly mottled pale sage-green plaster wall, a quiet mid-morning summer atmosphere. Slightly elevated straight-on angle for a close-up product shot. The flat stone table top extends across the entire width, filling the lower 31 percent, very subtle horizon at 69% height. A few real out-of-focus fine sprigs of olive green leafy foliage enter only at the very upper RIGHT corner and the far right edge. Soft atmospheric dappled plant shadows and a shaft of warm golden diagonal window sunlight fall on the wall and the table from the left; tactile natural film photography, premium editorial, gentle depth of field. Center and lower center of tabletop absolutely empty and clean in sunlight, lots of clear blank space on the upper LEFT for typography later. Intentionally vacant set, no products, no props on table, no stands, no podium, no text, no graphics, no logo, no windows in frame.

## warm.png

Use case: photorealistic-natural. This square is a luxury product photography backplate intended for later compositing, no product, no foreground props. A warm minimalist architectural photo studio. Warm eggshell beige plaster wall, an elegant sculptural arch opening only at the far right edge of the shot, high contrast oblique soft-edged shadows cast on wall by sunlight strictly in the lower left side, plenty of pale clean light negative space in the upper left. Gorgeous warm apricot sunset tones. A very broad flat light sandy ivory raw travertine studio surface extends across the entire lower third of frame. Slightly above eye level so the surface is clearly visible. Fine texture, honey colored rim lighting and subtle atmospheric depth, carefully styled premium still life editorial photograph. ALL of tabletop empty in light, no objects, no pedestal, no vases, no products, no plants, no text, no watermark.

## cool.png

Use case: ads-marketing. Square backplate for a high-end minimalist product studio photo. Intentionally EMPTY pristine ice-blue scene with natural rippling light refraction from a pool on a pale powder blue wall, a few very fine translucent arcs of fluted glass at the far right edge. Silver blue light, airy, calm, light and elegant. Subtle luminous lines around upper right and low left edge. Upper left quadrant is clean even pale blue negative space for copy later. In the bottom third a broad perfectly flat matte satin solid pale blue frosted acrylic tabletop extends from left edge to right edge, photographed from slightly above eye-level, soft horizon at 68%. Keep tabletop and entire center completely empty for later compositing. Soft studio lighting from upper left, subtle blue shadows and pools of light. Realistic studio photography, sophisticated restrained editorial aesthetic. No object in center. No products, no pedestal, no liquid on table, no text, no watermark.
