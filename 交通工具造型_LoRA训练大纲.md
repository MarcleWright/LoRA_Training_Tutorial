# 交通工具造型 LoRA 训练大纲

这份大纲用于回顾交通工具造型团队的一次完整 LoRA 训练。案例覆盖整车、零部件、手绘与金图。阅读顺序从生成与训练原理开始，接着准备数据、配置训练、测试权重，最后走一遍 Lineage、AI Toolkit 和 ComfyUI 的工作流。

贯穿示例采用同一类设计任务。先通过文字发散低宽姿态的概念车或灯组手绘，再选择已有手绘，保留比例、视角与关键轮廓，生成金图或只改变灯组。两个任务的主要差异体现在使用场景和数据组织上。

## 1. 什么是 LoRA

**先讲底模怎么生成图像。** 典型扩散模型把图像逐步加噪的过程用来构造训练任务，学会逆向去噪。很多图像模型在潜空间中执行这些步骤，最终再解码成图像。Flow Matching 可以讲成另一种建模方式：训练模型预测从噪声通往数据的速度场，生成时按求解器的步序沿这个方向推进。两者都可以用「从噪声走向图像」建立直觉，具体训练目标和采样方式取决于底模。[DDPM 论文](https://arxiv.org/abs/2006.11239) · [Flow Matching 论文](https://arxiv.org/abs/2210.02747)

第 2 页的三张示意图按噪声、逐步更新和解码结果排列，用来说明轮廓与细节如何逐渐显现。

**再讲 LoRA 改了哪里。** LoRA 是一种低秩适配方法，可以用于图像生成模型中的选定模块。经典形式为 `W_eff = W + (α / r) × BA`。底模权重 `W` 冻结，训练只更新两个较小的矩阵 `A`、`B`，它们的乘积表示对该层的权重增量。训练产物通常是增量权重，加载时需要匹配底模和权重格式。[LoRA 原始论文](https://arxiv.org/abs/2106.09685)

## 2. LoRA 有什么作用

第 3 页展示六个造型应用场景，依次为手绘风格、金图质感、车身控制、零部件发散、细节补全和修脏降噪。

| 设计需求 | 交通工具造型案例 |
| --- | --- |
| 补足特定风格 | 让底模更稳定地生成团队需要的交通工具手绘表现，例如线条、铺色、明暗和体量表达。 |
| 改善视觉效果 | 让金图更接近团队想要的光影、材质和构图表现，或提高某类轮拱、型面、灯组图形出现的稳定性。 |
| 适配特定编辑 | 用支持图像条件或编辑的底模，训练它在保留原方案姿态与视角的前提下转换表现形式，或改变指定部件。条件图如何送入模型由底模及训练器决定。 |

闭源模型可以用于直接出图，也可以用于制作候选训练素材。开放权重模型的价值在于团队可以用自己的数据做适配、保存和版本化训练权重，再接入自己的推理与测试工作流。选底模时分别核对权重能否取得、训练器能否适配，以及许可是否符合团队用途。

## 3. LoRA 的两类应用任务

这里用 T2I 和 I2I 命名团队的训练任务。两者都可以用 LoRA 微调，任务名描述的是输入条件与预期用途。

| 任务 | 应用场景 | 每条训练样本 |
| --- | --- | --- |
| **Text-to-Image（T2I）LoRA** | 从文字发散整车姿态、灯组图形或手绘方向。 | 目标图和对应 caption。图集体现预期造型或表现，同时覆盖希望能变化的内容。 |
| **Image-to-Image（I2I）LoRA** | 从已有设计图出发，控制哪些特征保留、哪些部位或表现发生变化。 | 在本次讲解的成对训练里，由一张 target、一张或若干张 control 和文本条件组成。具体输入约定随模型变化。 |

演示用同一主题接起来即可。T2I 给出几张不同轮廓的概念草图，I2I 选定其中一张做手绘转金图，或者演示整车画面中的灯组替换。底模能在推理时接受图像，也可能加载普通 T2I LoRA 来辅助表现风格。需要学习特定的输入输出关系时，才进入这里讲的成对数据准备。[AI Toolkit 图像条件配置](https://github.com/ostris/ai-toolkit/blob/main/ui/src/docs.tsx)

### 两种训练的条件关系

| T2I LoRA | I2I LoRA |
| --- | --- |
| ![Caption 和噪声作为输入，目标图用于监督训练](asset/09-caption-t2i.svg) | ![源图、编辑指令和噪声作为输入，目标图用于监督训练](asset/09-caption-i2i.svg) |
| 学习什么样的文本对应什么样的图像。 | 学习如何根据源图执行指定的编辑。 |

## 4. LoRA 训练到底在训练什么

1. 取一条样本，读取目标图与 caption。成对任务还会读取对应的 control。
2. 在常见潜空间训练中，把目标图编码成潜变量，在随机时间步构造带噪状态或插值状态，再把条件交给底模和 LoRA。
3. 模型预测噪声、速度或该底模采用的目标。训练器将预测与构造出的目标比较并计算 Loss。
4. 反向传播求出梯度，优化器按配置更新 LoRA 参数。训练过程中周期性地保存权重并生成对照样图。

**同一张图反复被采样时，可以遇到不同的噪声和时间步。** 如果低宽姿态、笔触或灯组图形在不同车型、画面和视角中重复出现，这些跨样本出现的规律更有机会泛化。如果所有样本都绑着同一车型、同一背景或同一机位，训练也会强化这些关联。回看样本，共同出现了什么，比单纯统计看了几遍更能解释最终结果。[DDPM 训练目标](https://arxiv.org/abs/2006.11239) · [Flow Matching 论文](https://arxiv.org/abs/2210.02747)

## 5. LoRA 训练需要什么

| 输入 | 训练前要确认什么 |
| --- | --- |
| **Images** | 有清楚的视觉目标、可用原图和训练集。成对任务还要确认 control 与 target 的对应和顺序。 |
| **Captions** | 格式、语言和词汇跟随底模与任务。抽查是否写错视角、车型、部件或要保留的特征。 |
| **训练配置** | 记录分辨率、目标模块、Rank、Alpha、学习率、Batch Size、总步数、保存与出样间隔。 |
| **底模权重** | 确认具体模型和版本、权重来源、许可、显存需求，及所选训练方式的兼容性。 |
| **训练器和运行环境** | AI Toolkit 等工具负责调用训练代码。用 UI 或配置文件发起任务，按运行环境准备 Python、依赖和算力。 |

训练前另留一小组测试用例。按车型、设计方案或同组多视图划分，避免把同一设计的近似图一边放训练、一边放测试。提前定好提示词、输入图和观察项，后面每个检查点都用同一组基准比较。

## 6. 平台与模型

AI Toolkit 用于建立训练任务、配置模型和数据、运行训练、定期出样与保存检查点。介绍平台时直接用实际安装的版本打开一个跑通的任务，依次展示底模、数据入口、训练设置和输出的权重文件。

选底模时先确认它支持当前任务的条件输入，再确认对应 AI Toolkit 版本有训练支持，最后用少量素材完成一次训练、加载、出图的验证。对于 I2I，可在训练前用底模直接跑几张配对用例，先看它能保住哪些造型特征，以及哪些编辑值得适配。支持的模型与配置会随版本变化，记录演示用的版本和权重即可。[AI Toolkit 仓库](https://github.com/ostris/ai-toolkit) · [上游模型配置清单](https://github.com/ostris/ai-toolkit/blob/main/extensions_built_in/diffusion_models/ui.tsx)

## 7. 图片处理与图像对制作

### 图片获取与归档

- **gallery-dl 批量下载。** 复制 Behance 作品页或 Pinterest 图板链接，执行 `gallery-dl "页面链接"`。先用一条链接确认下载范围和图片质量。部分站点或页面类型需要登录，支持范围见工具文档。[gallery-dl 支持站点](https://github.com/mikf/gallery-dl/blob/master/docs/supportedsites.md)
- **Chrome 扩展按需保存。** 浏览作品页时选中需要的图片并下载。也可以用 Eagle 的 Chrome 扩展选图，直接存入 Eagle 并指定文件夹或标签。[Eagle 浏览器扩展](https://en.eagle.cool/extensions)
- **Eagle 归档。** 将已下载的文件导入素材库，按车型或项目建文件夹，按视角、表现形式、材质加标签。保留作品原页面链接，便于筛选训练素材时回查来源。

### 筛图与尺寸标准化

第 9 页的案例先保留 1364 × 720 px 原图，再用同尺寸的清理版展示去水印和干扰项，最后以 1024 × 576 px 的 16:9 素材桶导出。这里的 1K 按素材长边计。训练器还会根据自己的分辨率约束与对齐单位计算训练桶。[AI Toolkit 分桶实现](https://github.com/ostris/ai-toolkit/blob/main/toolkit/buckets.py)

- 按设计目标筛图。整车样本覆盖需要的视角、比例和体量，零部件样本保留足够的局部细节和周边关系。剔除明显重复、主体裁切不合理或视觉方向相互冲突的样本。
- 保留原图和来源信息。使用有权训练的素材，优先选无叠字的原版。对自有或获准处理的素材，可清理与训练目标无关的签名、水印和版式元素。
- 先裁去多余边框，整车图保留轮胎和完整轮廓，局部样本保留判断部件位置所需的上下文。等比缩放，例如 2400 × 1350 导出为 1024 × 576。低清原图优先换源。
- 明确团队里的「1K」指什么。若指素材导出长边约 1024 像素，就写在素材规范里。训练器的 `resolution: 1024` 及宽高比分桶是另一项设置。保留原始宽高比和整车轮廓，避免强行拉成方图。底模及训练器支持的处理方式以实际配置为准。[AI Toolkit 数据集说明](https://github.com/ostris/ai-toolkit/blob/main/ui/src/docs.tsx)

### I2I 图像对

清晰线稿与粗笔触草图分别与金图配对，形成两条独立的 1C / 1T 样本。两条样本覆盖不同线条和明暗程度，同时保留相同的车型、视角及造型意图。使用未见过的草图验收这种输入变化下的表现。

- **1C / 1T。** `control1` 是整车手绘，`target` 是对应金图。
- **2C / 1T。** `control1` 是整车手绘，`control2` 是灯组参考，`target` 是一张同时满足姿态与灯组要求的金图。整个任务统一两张 Control 的角色和顺序。
- **只有目标图时，可以合成 control。** 例如从已有金图反求一张同视角手绘。把它记录为合成输入，逐对检查轮廓、车轮与车身的相对位置、视角和关键特征线。只保留造型能够对应的图对。测试集应包含真实手绘，便于判断模型能否适应设计师的实际笔触。
- **把命名规则落实到文件。** 按 Lineage 的人工映射导出举例，目标目录放 `0001.png` 和 `0001.txt`，第一个控制目录放 `0001.png`。如果用了第二个控制目录，也按样本主名匹配。团队使用一个 target、常用一至两张 control。支持的数量、尺寸、对应和目录参数由底模与训练器共同决定。[AI Toolkit 单图和多图 control 说明](https://github.com/ostris/ai-toolkit/blob/main/ui/src/docs.tsx)

## 8. Caption 的作用与制作流程

### Caption 的作用

Caption 是给每个训练样本配的一段文字，用来告诉模型图里画了什么，或这张图要怎么改。

Caption 经过文本编码器变成文本嵌入张量，为生成模型提供条件。以典型训练目标为例，潜空间扩散模型可在文本条件下预测噪声，Flow Matching 回归速度场。训练损失衡量模型预测与对应目标的误差，LoRA 根据该误差的梯度更新。[潜空间扩散的条件机制](https://arxiv.org/html/2112.10752#S3.SS3) · [Flow Matching](https://arxiv.org/abs/2210.02747)

CLIP 的图文匹配采用另一种计算。图像和文本各自编码并投影到共享空间，再比较归一化后的向量点积，也就是夹角的余弦。这个分数可用于估计 Caption 与图像的语义匹配，例如筛查疑似错配样本。它与扩散 LoRA 的噪声或速度场预测误差是两套计算。[CLIP 原始实现](https://github.com/openai/CLIP/blob/main/clip/model.py)

- **T2I 的经验是把希望单独控制的变量写清楚。** 例如目标是学习一套手绘表现，caption 可写 `[trigger], a blue concept coupe, front three-quarter view, on a neutral gray background`。其中 `[trigger]` 由支持该约定的训练器替换为项目触发词。颜色和背景本身也要在数据里有变化。Caption 提供了区分条件的信号，实际模型仍可能把总是共同出现的特征一起学进去。[AI Toolkit Trigger Word 说明](https://github.com/ostris/ai-toolkit/blob/main/ui/src/docs.tsx)
- **成对编辑任务按对比关系写。** 如果底模使用编辑指令，可以写「保持整车比例和前四分之三视角，将铅笔手绘转换为带中性背景的金图」。如果打标服务只看 target，它能描述目标画面，却无法可靠判断相对 control 的变化。需要关系式 caption 时，让服务看两侧图或传入任务模板，再人工复核。
- **输出格式随目标模型走。** 可用现场版本的秋叶一键打标做示例，对比逗号分隔标签与面向造型任务的自然语言 caption。用同一张图比较哪份输出更适合所选底模，并把这种选择记录为该训练任务的规则。

### T2I 的特征绑定与可控属性

“想让模型学习什么，就不要标注什么”只能作为提醒，不能作为通用规则。Caption 提供文本条件，数据与训练共同决定模型建立哪些关联。未描述的特征不会自动、完整地分配给某个触发词。

以角色为例，希望人物身份稳定、服装和场景可变时，可以使用 `A photo of sks_character, wearing a white shirt, standing in a park, soft sunlight.`。身份可用项目触发词指代，衣服、姿态和环境则按样本准确描述。发型是否作为稳定身份的一部分，要由任务目标决定。

不同训练目标可按下表制定标注规则。表中的省略是可选的经验做法。

| 训练目标 | 希望稳定学习的内容 | 希望用文本控制的变量 |
| --- | --- | --- |
| 角色 LoRA | 角色身份特征，可用项目触发词指代 | 服装、环境、姿态 |
| 车型 LoRA | 车型固有比例与造型，可不逐项拆写 | 车色、视角、环境、光照 |
| 车漆 LoRA | 目标涂装的视觉特点，可用项目名称指代 | 车型、视角、环境、光照 |
| 艺术风格 LoRA | 目标艺术风格，可用项目名称指代 | 画面主体、内容、构图 |
| 手绘风格 LoRA | 线条与表现习惯，可不逐项描述笔触 | 设计对象、造型内容、视角、构图 |

车型 Caption 示例：`A photo of sks_car, silver paint, front three-quarter view, in a studio.`。示例中的 `sks_car` 是任务自行约定的名称，不是必须新增的特殊 token，也不保证唯一绑定。

**数据变化是解耦的前提之一。** 如果所有样本都是银车、白衬衫或同一背景，即使准确写出这些属性，模型仍可能把它们与目标概念一起学习。准备素材时，让非目标属性变化，同时保持目标特征一致。测试时用训练中未见过的颜色、场景和视角组合检查，不能只看原样复现。

### 指令式 I2I 为什么仍需要写出任务

这里讨论的是接收输入图像和编辑指令的模型。普通 img2img 推理、ControlNet 或其他 Control 训练不一定采用同一种文本约定，应以底模与训练器为准。

T2I 的文本主要描述目标画面。指令式 I2I 同时接收 Control 和文本，训练图像对示范如何得到 Target。写出“草图转效果图”是在说明任务，具体如何处理材质、线条和光照，仍需要模型从配对样本中学习。两者都用文本提供条件，输入条件和任务职责不同，因此没有“写了就不能学习”的冲突。

![Control · 清晰线稿](asset/09-control-a.jpg) → ![Target · 效果图](asset/09-pair-target.jpg)

| 草图转效果图的指令示例 | 提供的条件与需要检验的结果 |
| --- | --- |
| `Render this sketch.` | 简短任务条件，具体表现由数据示范；需测试任务是否明确、结果是否稳定。 |
| `Render this sketch as a photorealistic car.` | 增加写实结果要求，但具体表现仍来自底模与训练数据。 |
| `Render this sketch as a photorealistic car with silver paint. Preserve the proportions and viewpoint.` | 写明可控车色及保留项；图像对必须确实符合指令，并包含车色变化，才能检验控制能力。 |

可以为专用任务尝试固定指令，也可以约定风格名称，如 `Render this sketch in XXX style.`。固定文本提供的变化信号有限，不能据此推断模型能理解任意改写、自由切换属性或完整保留底模的编辑能力。用未见输入、指令改写及要求保留的内容做对照测试。

### Caption 策略的共同原则

先区分希望稳定复现的规律与希望用户显式控制的变量，再决定文本写多细。文本写了什么不决定 LoRA 只能学习什么，省略了什么也不保证自动解耦。样本覆盖、条件文本与目标图的一致性，以及实际测试结果共同决定策略是否有效。

对话中的“输入图像编码”和“Loss 只针对目标计算”涉及具体训练实现，不作为所有 I2I 模型的共同结论。本节保留标注策略和条件职责，不用单一实现解释全部模型。

内容整理自用户提供的《LoRA Caption 标注策略：T2I 与 I2I 对话记录》。操作约定参考 [AI Toolkit 数据集与 Trigger Word 说明](https://github.com/ostris/ai-toolkit/blob/main/ui/src/docs.tsx)及 [Kontext 配对训练示例](https://github.com/ostris/ai-toolkit/blob/main/config/examples/train_lora_flux_kontext_24gb.yaml)；固定指令、特征省略及泛化倾向均作为待实测的训练选择。

### 怎么制作 Caption

1. **定规则。** 打标 Instruction 交给视觉语言模型，规定观察项、输出格式和不确定时的处理方式。
2. **先做样例，再批量起草。** 选不同车型、视角和表现形式手写几份样例。通过线上 VL API 或用 Docker 部署的本地 VL 批量起草。需要描述编辑变化时，给模型对应的 Control 和 Target。
3. **复核。** 对照图像检查视角、车色、背景和部件。成对任务核对要保持的车身比例、姿态和要改动的内容。
4. **导出。** 将文本保存为与目标图同名的 `.txt` 文件，例如 `0001.png` 配 `0001.txt`。

## 9. 常用训练参数解读

| 参数 | 实际含义 | 怎么用 |
| --- | --- | --- |
| **Rank** | 每个目标权重的低秩增量维度。目标层由训练配置选择。 | 固定底模、数据和目标模块后再比较 Rank，观察表达能力、显存和文件大小。更大的 Rank 有更高的表达容量，细节效果仍由数据与训练共同决定。 |
| **Alpha** | 经典 LoRA 用 `Alpha / Rank` 缩放增量。例如 Rank 32、Alpha 16 对应 0.5。 | 本页演示用 Rank / Alpha 64 / 64，经典缩放系数为 1。缩放公式会随实现变体而异。推理时 ComfyUI 的 LoRA strength 是另外一项设置。 |
| **Batch Size** | 一次前向和反向处理的样本数。 | 显存吃紧时，可以从 1 跑通。更大的 Batch 通常占用更多显存，并会改变梯度的统计特性。细节是否丢失需用样图验证。 |
| **Epoch / Repeats** | Epoch 表示遍历一轮训练数据。Repeats 让样本在轮内以更高频次出现。 | 当不同目录的样本数量差距很大时，Repeats 会改变它们的相对采样频次。重复样本没有增加新的视角或内容。 |
| **Steps** | 按训练器定义计数的训练步数。AI Toolkit 任务直接配置 `train.steps`。 | 单卡、无梯度累积且批次整除时，轮数式任务可按 `样本数 × Repeats × Epochs ÷ Batch Size` 估算。使用梯度累积或多卡时，核对实现中的数据批次、优化器更新与日志计数。 |
| **学习率 / 保存与出样间隔** | 学习率决定更新的步幅。保存和出样间隔决定可以比较哪些阶段。 | 首次跑任务就安排几个中间检查点，保留同一组测试条件。后续每轮尽量只改一类关键变量。 |

**图片数量如何影响 Steps。** 在同一数据集内统一 Repeats、单卡、无梯度累积且批次整除时，`Steps = 样本数 × Repeats × Epochs ÷ Batch Size`。I2I 以一组图像对为一个样本。以 Repeats 1、20 轮、Batch Size 1 为例，50 张对应 1,000 步，100 张对应 2,000 步。AI Toolkit 直接设定总步数时，若总步数固定、其他条件相同且采样均匀，样本翻倍意味着每个样本平均被看到的次数约减半。

**AI Toolkit 的 FLUX 24 GB 官方示例。** FLUX.1-dev（T2I）设 2,000 步，FLUX.1 Kontext（I2I）设 3,000 步。两份配置均为 Rank / Alpha 16 / 16、Batch Size 1、梯度累积 1、学习率 `1e-4`，每 250 步保存并出样。几个中间检查点可以用同一组图、提示词和 Seed 对照。更换底模或数据集时，先按该模型的预设调整，再根据样图选步数。[FLUX.1-dev 示例](https://github.com/ostris/ai-toolkit/blob/main/config/examples/train_lora_flux_24gb.yaml) · [FLUX.1 Kontext 示例](https://github.com/ostris/ai-toolkit/blob/main/config/examples/train_lora_flux_kontext_24gb.yaml)

AI Toolkit 上游当前既有 `train.steps`，也有数据集级 `num_repeats`。前者决定任务运行的步数，后者调节数据被看到的频次。在课件里可直接展示演示版本的配置。历史项目里用过的 0.5 或 1.0 可以举例，注明来自哪个配置。[LoRA 论文](https://arxiv.org/abs/2106.09685) · [AI Toolkit 默认配置](https://github.com/ostris/ai-toolkit/blob/main/ui/src/app/jobs/new/jobConfig.ts) · [AI Toolkit Repeats 说明](https://github.com/ostris/ai-toolkit/blob/main/ui/src/docs.tsx)

## 10. 训练曲线解读与测试

**第 14 页截图读法。** 界面选中 Smoothed，平滑曲线前段约从 0.68 快速下降，后段在波动中缓慢下行，末端约 0.31。这是同一次训练的预测误差趋势。仅凭这张训练曲线无法确定最佳检查点或判断泛化，应与固定条件的样图对照。[AI Toolkit Loss Graph 实现](https://github.com/ostris/ai-toolkit/blob/main/ui/src/components/JobLossGraph.tsx)

- **先看训练有没有异常。** Loss 衡量当前训练目标上的预测误差。不同样本、噪声、时间步和小 Batch 都可能产生锯齿。把原始值与平滑趋势结合起来看，重点检查持续上升、异常尖峰频发、NaN，以及异常出现时的配置和样本。不同训练目标、调度或数据分布下的 Loss 值应结合各自设置解读。
- **用检查点来判断过拟合。** 把底模、早期、中期和后期检查点排成一组，固定提示词、Seed、底模、采样器、推理步数、分辨率、LoRA strength，I2I 也固定输入图和其他控制。同一个设置先看目标特征是否出现，再用未见过的案例看泛化。
- **按设计任务验收。** T2I 看不同车型和视角下能否生成有区分度的方案，留意是否反复复现同一训练图、布景或构图。I2I 检查目标改动是否完成，以及应该保留的姿态、轮廓、机位和部件是否跑偏。训练 Loss 下降时也照样做视觉对照。[ComfyUI LoRA 测试示例](https://docs.comfy.org/tutorials/basic/lora)

记录测试图、配置和检查点。选定权重时说明它在哪些条件下表现稳定。下一轮根据差异改数据覆盖、图像对、caption 或训练设置。

## 11. Agent 与 LoRA 训练系统

![Agent 经 MCP 接入 Asset Manager，将图像处理、打标、训练和测试串成闭环](asset/12-lineage-pipeline.svg)

**系统目标。** 以 Lineage 作为 Asset Manager，汇总素材、数据集与训练任务。Agent 通过 MCP 调用流程工具，参与素材准备、数据导出、训练执行和权重测试。测试结果回到下一轮决策，可调整素材、Caption、训练参数或检查点选择。

**训练与测试反馈。** AI Toolkit 训练并产出检查点，ComfyUI 用固定工作流对比测试图。Agent 结合测试结果和训练状态决定下一步，使用同一条任务记录关联配置、权重与测试图。

### 素材侧现有能力

Lineage 是本机的 AssetManager。以下是团队工作流，应用能力按本机仓库 `codex/agent-plugin-integration` 的 `04a99ed` 源码核对。浏览器插件端、配置的处理后端和一次实际训练运行属于现场环境。

| 环节 | 工具与产物 |
| --- | --- |
| **收集和管理** | 用 Lineage 内置 gallery-dl 插件批量导入候选图，或通过浏览器采集入口把素材送入库。Eagle 可用于前期参考整理或迁入。训练用原图、派生图和 Caption 在 Lineage 中组织。仓库可确认 gallery-dl、Eagle 导入及外部接收入口。 |
| **图片处理** | 从 Lineage 发起 ImgStudio 任务，调用配置的 ImgStudio 后端。核对返回的派生图与源素材的关联。批量标准化和反求图像对都在这里形成可复查的产物。 |
| **打标与回写** | 从 Lineage 选择素材、Caption 类型和模板，交给 LoRA Captioner 后端。通过后端配置接线上 VL 或 Docker 中的本地 VL。复核后把结果以关联 Caption 写回素材，训练导出时生成同名文本文件。 |
| **训练数据导出** | 在 Lineage 创建 Task 和样本组，将原图或派生图映射到 `target`、`control1`、`control2`。导出器按角色写入 `t`、`c1`、`c2` 目录，并在目标目录写同主名的 `.txt`。缺少所需图像或 Caption 的样本会被跳过，开训前核对导出数量。 |
| **训练与测试** | 在 AI Toolkit 中选底模并配置导出的目录，保存任务配置、样图和权重。将检查点加载到 ComfyUI，用固定工作流测试。根据结果决定从更早检查点选权重，还是改素材、标注或配置再训练。 |

Lineage 实现依据。[内置插件注册](../../Lineage/electron/plugins/registry.ts) · [图像处理插件](../../Lineage/electron/plugins/builtin/imgstudio.ts) · [Captioner 任务](../../Lineage/electron/plugins/builtin/setupTask.ts) · [外部导入与回写](../../Lineage/electron/externalIntegrationApi.ts) · [手工映射](../../Lineage/src/components/tasks/ManualMappingWindow.tsx) · [任务导出](../../Lineage/electron/services/index.ts)

复盘时从同一条训练样本回溯，看看它最初来自哪张图、做过哪些处理、使用哪条 Caption、进入哪个导出分组，以及它最终对应哪份配置和哪组测试图。能重现这条链路，就能判断下一轮该改哪一环。

## 12. 断网环境下的 LoRA 训练

![设计师在隔离环境中操作素材库、ComfyUI 批处理、Docker 本地打标和 LoRA 训练](asset/16-offline-training.svg)

**离线部署方案。** 设计师在 Asset Manager 中管理素材和数据集。Image Studio 调用本地 ComfyUI 工作流批量处理图片，派生图回存素材库。Caption Studio 把图片交给 Docker 容器内运行的视觉语言模型（VL），将生成的 Caption 写回素材。AI Toolkit 从本地路径读取数据集和底模，保存检查点，ComfyUI 在隔离环境内进行测试。

**与联网环境的差异。** 联网时可由 Agent 调度、调用在线视觉模型并按需下载依赖。断网版由设计师操作，图片处理、打标、训练和测试都在隔离环境内完成。提前按内部流程备齐工具、依赖、模型权重和容器镜像，选用能完全离线运行的 ComfyUI 工作流。涉密素材、派生图、Caption、训练权重和测试图留在隔离环境内。[Hugging Face 离线加载说明](https://huggingface.co/docs/transformers/main/installation#offline-mode)

**Docker。** 将推理服务和软件依赖打包成容器镜像。把镜像和对应的模型权重提前准备到断网机器，启动容器后由 Caption Studio 通过本地接口调用。[Docker 容器说明](https://docs.docker.com/learn/content/what-is-a-container/)

**VL（视觉语言模型）。** 输入图片和文字指令，输出符合标注要求的 Caption。可试 Qwen3.5-9B，关闭思考模式直接输出标注，也可选 Qwen3-VL-8B-Instruct。批量打标前先用代表性车型和视角检查描述是否准确、输出格式是否稳定。[Qwen3.5-9B 模型卡](https://huggingface.co/Qwen/Qwen3.5-9B) · [Qwen3-VL-8B-Instruct 模型卡](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
