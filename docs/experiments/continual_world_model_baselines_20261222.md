# Atari、CoinRun 与 COOM 的持续世界模型基线调研

2026-12-22 · 文献及代码核查，附已有 Atari S0 指标复算。对应[论文实验总表 §2.4](AWM_AUTOROUTE_PAPER_PLAN.md)。新增 COOM 和候选对照单列，既有预算及结果口径保持不变。

**实施更新**　以下为移植之前的调研判断。用户随后确定八方法主表，项目已经完成 [24 项短测和复核](paper_suite_smoke_20261222.md)。移植状态以[当前实验总表 §2.4](AWM_AUTOROUTE_PAPER_PLAN.md)为准。LLWM、DRAGO 未进入该主表。

## 调研阶段的结论

在能核查的公开工作中，尚未找到另一套同时覆盖这三个指定课程、公开训练入口，并在统一协议下通过多 seed 结果超过 [ARROW-50](https://arxiv.org/html/2603.11395v3) 的新方法。这里把“更强”限定为在相同交互预算和任务信息下，联合检查最终表现、遗忘和训练中最低表现。其他环境上的优势只用于挑选候选方法。

如果只新增一项外部结构对照，建议移植 **DreamerV3 + PackNet**。如果要判断 AWM-AutoRoute 的收益有多少来自保留策略，再加 **共享世界模型、冻结策略快照和最近质心路由**。若优先考虑已有代码能否跑通，则选 **Dream Rehearsal**。三者分别检验世界模型参数隔离、策略隔离和单策略保持。

检索时间覆盖 2024-12-22 至 2026-12-22，按正式发表日期或公开预印本日期纳入，另标早期预印本。查阅 arXiv、PMLR、OpenReview、[NeurIPS 2026 持续世界模型研讨会](https://continual-world-models-workshop.github.io/)及 GitHub，交叉检索 ARROW、CoinRun、CORA、Dreamer、continual model-based RL 等词。筛选需要在线控制、跨任务保留旧能力的工作。单任务 Atari-100k 成绩、多任务联合训练和纯视频预测不能回答这个问题。方法判断依据为作者源码和项目归档。COOM 在隔离环境中安装了固定提交，用模拟引擎核对八个场景的接口，未运行真实回合或训练。

**原有两套课程**　[Atari](../protocols/arrow_ar50_atari.md) 采用原顺序六游戏、18 个动作、重复 4 次。[CoinRun](../protocols/arrow_coinrun_cpu_uint8_replay.md) 采用六个累积变体、15 个动作。两套输入均为 64×64 RGB，每任务 90 epochs。比较截在第 540 个 epoch，历史启动器的第 541 个回访 epoch 单独记录。通用 Atari 封装或单关 CoinRun 只覆盖部分要求。

**第三套课程**　[COOM 论文](https://proceedings.neurips.cc/paper_files/paper/2023/file/d61d9f4fe4357296cb658795fd7999f0-Paper-Datasets_and_Benchmarks.pdf)区分跨目标和跨域序列。首选 [CO8](https://github.com/TTomilin/COOM/blob/7929801176c6e2e036c7c1c7dd6ce9b84a9d1f3e/COOM/utils/config.py#L79-L123) 八目标，补充 CoinRun 的同类任务变化。项目适配采用 [COOM-CO8-RGB64-v1](../protocols/coom_co8_rgb64_v1.md)，单帧 RGB、[12 个离散组合动作](https://github.com/TTomilin/COOM/blob/7929801176c6e2e036c7c1c7dd6ce9b84a9d1f3e/COOM/env/builder.py#L158-L180)、重复 4 次。各任务第四个按键的实际功能不同。保留原始回报，另存 COOM 按场景定义的分数。

## 三套课程适配矩阵

**七项都有可研究的移植路径，现成实现中没有一项能原样完成全部三套主表实验。** 下表按推理时无任务编号评估。标为“需”或“改”的内容都尚未验证。Atari 的试跑只支持执行可行性。

| 方法 | Atari · 6 × 18 动作 | CoinRun · 6 × 15 动作 | COOM CO8 · 8 × 12 动作 | 跨三套课程的主要问题 |
|---|---|---|---|---|
| [Dream Rehearsal](https://arxiv.org/abs/2607.19749) | 已有有界、全历史两项 S0 试跑 | 需接变体调度、15 维行为克隆 | 需覆盖 8 个边界、12 维想象动作和终止观测 | 优先。主比较用有界版，单列随历史任务增加的 actor 更新 |
| [DreamerV3 + PackNet](https://arxiv.org/abs/2609.22055) | 需接 ALE、离散策略和 6 组掩码 | 需接 Procgen，检查相近变体错选掩码 | 需规划 8 次参数分配和剪枝恢复预算 | 优先。私有头和掩码需要选择器，已知任务编号的版本单列 |
| DreamerV3 + ER | 需全局定容，按六游戏采样 | 需分开六种变体和重置边界 | 需八任务共享相同总容量，处理末段 | 可共用 PackNet 的环境接口。历史数据分配和私有头选择需明确 |
| DreamerV3 + EWC | 需接离散 actor，按边界估计 Fisher | 需在变体切换时冻结快照 | 需扩展到八任务并记录计算及存储 | 同样需要选择私有头，单列 Fisher 估计样本与更新 |
| [渐进式 PWM](https://object814.github.io/Compositional-Continual-Learning/) | 需 18 类策略提议和离散规划 | 需 15 类规划和变体路由 | 需 12 类联合动作规划及八目标路由 | 大改。连续 TD-MPC2 控制和任务门控都要重做，单列离散改编版 |
| [LLWM](https://ecmlpkdd-storage.s3.eu-central-1.amazonaws.com/preprints/2025/research/preprint_ecml_pkdd_2025_research_245.pdf) | 已有灰度 Pong 分支，需改 RGB 和六游戏 | 需接 Procgen、改 15 维生成动作 | 需改八任务循环、12 维初始动作 | 需替换评估时任务标签。代码复用许可待核实 |
| [DRAGO](https://proceedings.mlr.press/v267/fu25f.html) | 跨游戏动力学变化，需改 18 类规划 | 视觉变化超出仅换奖励的设定，需 15 类规划 | 第四键效果和场景变化，需 12 类规划 | RGB 路径和离散规划均需改造。许可待核实，建议仅作扩展实验 |

**本项目的三个参照行**　DV3/FIFO、ARROW-50 和 AWM-AutoRoute 已有 Atari 与 CoinRun 运行记录。COOM 三者都待接入训练和评估。[AWM 启动器](../../scripts/run_evolving_atomic_rssm_d_autoroute.py#L60)固定原六游戏，[底层启动器](../../scripts/run_evolving_atomic_rssm.py#L124)拒绝其他顺序，[上游 Atari 采集器](../../third_party/arrow/Code/ARROW_and_DV3/Atari/generate_trajectory.py)也绑定了 ALE。新增[单环境适配器](../../src/clworldmodel/reference/coom.py)后，仍需要独立的课程配置、精确计数的调度、评估和回放边界支持。不得复用旧协议名放宽六任务检查。

**排期建议**　先在三个 benchmark 做有界 Dream Rehearsal 和 PackNet，分别覆盖单策略保持与参数隔离。ER 和 EWC 可随后复用同一个 DreamerV3 接口。若七项均通过验收，十个方法或对照 × 三个 benchmark × 五个 seed 共 150 个主比较单元，较原 30 个主比较单元新增 120 个。此为规模估算，未纳入已冻结的训练分母。

### 1. 外部结构对照

Zhou 等人的[项目附录 B](https://object814.github.io/Compositional-Continual-Learning/)给出了六组机器人任务结果。DreamerV3 + PackNet 的平均遗忘面积指标为 1.04，ER 为 15.69。前向迁移则是 ER 33.55，PackNet 23.86。该文以 BWT 表示其定义的遗忘面积，越低越好，与本库的边界遗忘 F 定义不同。PackNet 和 ER 是已有算法，2026 年工作提供的是可核查的世界模型实现。

- [PackNet 训练器](https://github.com/object814/Compositional-Continual-Learning-Benchmark/blob/ff6d3ddaffe5d5c459ddde6983b331218ec4fd25/baselines/dreamerv3/packnet_training/dreamer_sequential_packnet.py#L1-L22)保留共享编码器、RSSM 和解码器，为每个任务新建奖励头、继续概率头和 actor–critic。剪枝后的恢复训练要计入更新预算。[评估掩码](https://github.com/object814/Compositional-Continual-Learning-Benchmark/blob/ff6d3ddaffe5d5c459ddde6983b331218ec4fd25/baselines/dreamerv3/packnet_training/packnet.py#L292-L309)需要任务编号。原样移植应与 AWM-AutoRoute 的 oracle-route 诊断比较，自动路由版本需另标。
- [ER](https://github.com/object814/Compositional-Continual-Learning-Benchmark/blob/ff6d3ddaffe5d5c459ddde6983b331218ec4fd25/baselines/dreamerv3/er_training/dreamer_sequential_er.py#L1-L23)按历史任务分别分配数据，[EWC](https://github.com/object814/Compositional-Continual-Learning-Benchmark/blob/ff6d3ddaffe5d5c459ddde6983b331218ec4fd25/baselines/dreamerv3/ewc_training/dreamer_sequential_ewc.py#L1-L18)保存 Fisher 信息与参数快照。两者都使用任务专属头。ER 的总容量要明确固定，EWC 的统计开销也要报告。[原仓库](https://github.com/object814/Compositional-Continual-Learning-Benchmark/blob/ff6d3ddaffe5d5c459ddde6983b331218ec4fd25/README.md)和 [DreamerV3 子目录](https://github.com/object814/Compositional-Continual-Learning-Benchmark/blob/ff6d3ddaffe5d5c459ddde6983b331218ec4fd25/baselines/dreamerv3/LICENSE)有 MIT 许可，已核查的训练配置面向 Meta-World。
- **PWM 是最接近累积动力学复用的候选。** [门控依赖任务独热编码](https://github.com/object814/Compositional-Continual-Learning-Benchmark/blob/ff6d3ddaffe5d5c459ddde6983b331218ec4fd25/baselines/pwm/tdmpc2/progmoe_training/backbone.py#L89-L103)，[规划器采样连续动作](https://github.com/object814/Compositional-Continual-Learning-Benchmark/blob/ff6d3ddaffe5d5c459ddde6983b331218ec4fd25/baselines/pwm/tdmpc2/progmoe_training/continual_tdmpc2.py#L394-L459)。作者最好的保持结果采用在所有任务示范上预训练的冻结编码器。从零训练时，PWM 的平均遗忘面积为 79.21，TD-MPC2 为 75.91。跨任务预训练会引入未来信息，不能进入从零开始的主表。将这一机制接到 Dreamer 要作为新适配对照，不能声称已复现 PWM。

### 2. 直接检验策略遗忘的对照

[Dream Rehearsal 原文](https://arxiv.org/html/2607.19749v1)在 MiniGrid 四任务链上报告三次均通过保持阈值，普通全历史回放三次均未通过。它从想象轨迹中选高分动作来训练 actor。作者[代码](https://github.com/gurpnijjer/dream-rehearsal/blob/7680778f798be3a27a17c320cc875b573c45f0e1/src/orchestrator_chain_nm512.py#L248-L257)限定 MiniGrid 和动作重复 1，[许可](https://github.com/gurpnijjer/dream-rehearsal/blob/7680778f798be3a27a17c320cc875b573c45f0e1/LICENSE)为 Apache-2.0。本库的 [ArrowMatched](../protocols/dream_rehearsal_arrow_matched_v1_atari.md) 已改成固定任务长度与 ARROW 的采集节奏。CoinRun 需要验证 15 动作的想象与行为克隆、六种变体的重置语义、每任务回报和统一的评估种子。不能将[早期采样语义有误的移植](dream_rehearsal_fidelity_audit_20260905.md)混入。

原文另有一个更针对 AWM-AutoRoute 的参照。每个任务保存策略快照，在共享编码器的特征空间中用最近质心选策略。[原始路由器](https://github.com/gurpnijjer/dream-rehearsal/blob/7680778f798be3a27a17c320cc875b573c45f0e1/src/orchestrator_chain_nm512.py#L174-L213)在第十步确定选择，[修正后的读出](https://github.com/gurpnijjer/dream-rehearsal/blob/7680778f798be3a27a17c320cc875b573c45f0e1/src/corrected_routed_reread.py#L84-L111)使用评估回合构建质心，并根据先前的回报记录选用快照或当前策略。项目适配时建议只从训练回放构建质心，固定策略快照，不用评估回报选策略。主比较限定为与 [v4](../protocols/awm_autoroute_v4_atari.md) 相同的两帧观察窗口。该变体需明确标为改编的结构对照。另报相同权重的真实任务路由、自动路由、混淆矩阵、回报差和首两帧延迟。

### 3. 其他近两年工作

- **LLWM** 直接处理持续视觉控制。作者的 [Atari 分支](https://github.com/WendongZh/continual_visual_control/blob/e5bd56d0e649ed25587bb73764ddedb84ed918a0/dreamer.py#L248-L269)支持全动作集和 one-hot 动作，但[预设](https://github.com/WendongZh/continual_visual_control/blob/e5bd56d0e649ed25587bb73764ddedb84ed918a0/configs.yaml#L199-L235)为灰度 Pong，[主循环](https://github.com/WendongZh/continual_visual_control/blob/e5bd56d0e649ed25587bb73764ddedb84ed918a0/dreamer.py#L316-L330)固定四个任务，[想象轨迹生成](https://github.com/WendongZh/continual_visual_control/blob/e5bd56d0e649ed25587bb73764ddedb84ed918a0/generator.py#L26-L53)用六维初始动作，[评估调用](https://github.com/WendongZh/continual_visual_control/blob/e5bd56d0e649ed25587bb73764ddedb84ed918a0/dreamer.py#L398-L414)传入任务标签。需参数化为六或八个任务，统一 RGB、正确的动作维度和独立评估。[早期预印本](https://arxiv.org/abs/2303.06572)始于 2023，会议版为 ECML PKDD 2025。核查的作者仓库没有找到明确许可证，复用前需确认授权。
- **[Tokenized Transformer World Models for Continual Reinforcement Learning](https://openreview.net/pdf?id=jus1arazi7)** 是ICLR 2026 匿名投稿。它在另一套 CORA 六游戏上把低秩适配放入 Transformer 世界模型，讨论带标签及无标签设置。未核实正式录用或作者训练仓库，也未找到 CoinRun 结果。适合作相关工作。
- **[HERD](https://openreview.net/forum?id=hoG3Hx7DHo)** 使用奖励分歧、自适应规划和分层历史回放。[公开摘要与作者答复](https://acceptodds.com/papers/neurips2026-150468)报告 Continual World、Continual Bench 和 DM Control 实验，以及 CW5 上优于改编版 WMAR 的结果。WMAR 与本项目 ARROW-50 版本不同，任务也不同。未找到可核实的官方训练代码。
- **[DRAGO，ICML 2025](https://proceedings.mlr.press/v267/fu25f.html)** 研究相同状态空间及动力学、奖励改变的任务。作者[训练入口](https://github.com/YixiangSun/drago/blob/816dfbb40e7727476c28494c1619e1bb01aa98c8/README.md)支持 MiniGrid 和 DM Control。[MiniGrid 接口](https://github.com/YixiangSun/drago/blob/816dfbb40e7727476c28494c1619e1bb01aa98c8/src/custom_minigrid_env/minigrid_env.py#L72-L95)的图像路径标为未完成，[动作采样](https://github.com/YixiangSun/drago/blob/816dfbb40e7727476c28494c1619e1bb01aa98c8/src/algorithm/drago.py#L137-L144)使用三动作概率。即使 CoinRun 更相似，视觉变化也不同于仅换奖励。核查版本未找到明确许可证。
- **[Online Agent，ICML 2025](https://proceedings.mlr.press/v267/liu25p.html)** 使用在线浅层动力学和已给定的奖励函数做规划。公开的 [ContinualBench](https://github.com/sail-sg/ContinualBench/tree/a4fdb3b94a07a40d76e28d3aeab0f8ca97519dad) 是环境库，不能据此推断已有像素智能体实现。**[UBER，TMLR 2025](https://openreview.net/pdf?id=WxHTSPS2pi)** 基于 PETS 不确定性筛选回放，未找到面向这三套像素任务的作者实现。

### 三基准移植的可行边界

有作者训练实现的五个优先候选是 PWM、DreamerV3 + PackNet、Dream Rehearsal、LLWM 和 DRAGO。ER 和 EWC 还可共用 PackNet 的环境适配工作。LLWM 和 DRAGO 公开可读，核查时未发现明确的复用许可。HERD 和 Online Agent 暂按论文重实现估算。

- **PWM** 可保留逐任务增加并冻结历史动力学专家的机制。原实现的[策略头](https://github.com/object814/Compositional-Continual-Learning-Benchmark/blob/ff6d3ddaffe5d5c459ddde6983b331218ec4fd25/baselines/pwm/tdmpc2/progmoe_training/backbone.py#L382-L398)输出高斯参数，[持续训练用的规划器](https://github.com/object814/Compositional-Continual-Learning-Benchmark/blob/ff6d3ddaffe5d5c459ddde6983b331218ec4fd25/baselines/pwm/tdmpc2/progmoe_training/continual_tdmpc2.py#L394-L459)也在连续空间采样。建议保持原模型预测控制流程，把策略分布与动作序列搜索一起改为离散形式，模型接收的动作必须与环境执行的动作一致。验证时应给不扩展专家的 TD-MPC2 配同样的离散控制器，单独测出专家机制的贡献。
- **DRAGO** 已有[离散交叉熵法规划分支](https://github.com/YixiangSun/drago/blob/816dfbb40e7727476c28494c1619e1bb01aa98c8/src/algorithm/drago.py#L199-L235)。可沿用其候选序列筛选思路，但需去掉三动作假设，补齐 RGB 编码、生成式回放和终止处理。原论文的共享动力学假设在 Atari 跨游戏和 CO8 跨目标任务中都缺少保障，结果只反映该适配在新条件下的表现。
- **共同验收** 先用固定输入验证 18、15、12 维动作、奖励及终止处理，再检查切换任务后旧参数和回放的归属。对需要任务编号的模型，先保留其任务已知读出作为诊断。无标签评估需另行定义路由和选择成本。

## 本地证据及复算

从 [ARROW-50 S0](records/arrow-ar50-original-s0/record.json)、[有界历史 S0](records/dream-rehearsal-arrowmatched-bounded-s0-20260910/record.json)及[全历史 S0](records/dream-rehearsal-arrowmatched-full-s0-20260910/record.json)提取六个训练边界，用 [ARROW 表 A.15 固定锚点](../protocols/references/arrow_v3_atari_normalization_v1.json) 和项目指标函数计算。三者 seed 均为 `123456789`，采用随机策略及随评估推进的环境种子，取第 540 个 epoch 的周期评估。只有两项 Dream Rehearsal 构成项目登记的配对实验。ARROW 一行供描述性参照。

| Atari 单 seed 记录 | ACC ↑ | F ↓ | 轨迹槽 × 长度 | 观测负载 | 回放张量逻辑字节 |
|---|---:|---:|---:|---:|---:|
| ARROW-50，diagnostic | 0.8973 | 0.8498 | 1,024 × 512 | 24 GiB | 25,813,843,968 |
| Dream Rehearsal 有界版，pilot | 0.4690 | −0.0973 | 1,024 × 512 | 6 GiB | 6,486,499,328 |
| Dream Rehearsal 全历史版，pilot | 0.6090 | −0.1649 | 17,312 × 512 | 101.4375 GiB | 109,662,379,264 |

较低 F 也可能来自初始学得少。两个试跑在 Enduro 最终仅得 1.5 和 0.0，ARROW 得 124.125。完整 541 个 epoch 的两个试跑各额外执行 554,900 次仅更新 actor 的训练，不能据此得出同计算量下的胜负。三者都不代表多 seed 表现。

ARROW 的 S0 采用 CUDA float32 回放，张量字节按[存储布局](../../third_party/arrow/Code/ARROW_and_DV3/Atari/replay.py)推算。两项试跑使用 CPU 文件映射的 uint8 像素，无额外压缩，另有每槽 8 字节任务元数据。三者每步另存 18 个动作分量及奖励、继续和重置标记，共 21 个 float32。张量容量不含 Python 索引、分配器及文件系统开销，未测得全程物理驻留峰值。不要用稀疏文件初始化时占用的块数代替该峰值。

在仓库根目录执行以下只读复算。输入和指标代码对应 `c48ff8840df8fa4d94a4b41f7426ca6494a4f37e`。边界摘要足以计算 ACC 和 F，无法恢复边界之间的最低点。

```bash
python3 -IB - <<'PY'
import json
import runpy
from pathlib import Path

metrics = runpy.run_path("src/clworldmodel/evaluation/metrics.py")
root = Path("docs/experiments/records")
anchors = json.loads(Path("docs/protocols/references/arrow_v3_atari_normalization_v1.json").read_text())["tasks"]
names = [t["task_name"] for t in anchors]
for name in (
    "arrow-ar50-original-s0",
    "dream-rehearsal-arrowmatched-bounded-s0-20260910",
    "dream-rehearsal-arrowmatched-full-s0-20260910",
):
    record = json.loads((root / name / "record.json").read_text())
    evaluation = record["evaluation"]
    rows = evaluation["checkpoints"]
    assert record["seed"]["value"] == 123456789 and record["task_order"] == names
    assert (evaluation["policy"], evaluation["cohort_protocol"]) == ("stochastic", "advancing")
    assert [r["completed_epochs"] for r in rows] == list(range(90, 541, 90))
    assert all([t["task_name"] for t in r["tasks"]] == names for r in rows)
    raw = [[t["raw_return_mean"] for t in r["tasks"]] for r in rows]
    scores = metrics["normalize_return_matrix"](
        raw, [t["random_return"] for t in anchors],
        [t["single_task_arrow_return"] for t in anchors],
    )
    result = metrics["single_pass_metrics"](scores, list(range(6)))
    budget = record["budgets"]
    n = budget["replay_transition_capacity"]
    if name == "arrow-ar50-original-s0":
        obs = n * 64 * 64 * 3 * 4
        total = obs + n * 21 * 4
    else:
        obs = budget["logical_replay_observation_bytes"]
        total = budget["logical_replay_tensor_bytes"]
        assert total == obs + n * 21 * 4 + budget["replay_trajectory_slots"] * 8
    print(n // 512, obs / 2**30, total)
    print(name, "ACC", round(result["acc"], 4), "F", round(result["forgetting"], 4), raw[-1])
PY
```

## 如何解释新对照

主表中的各方法在采集和评估的动作选择中均看不到任务标签。AWM-AutoRoute v4 的训练和回放知道任务边界及归属，因此需要逐方法同时披露训练阶段的任务信息。结构诊断可以给所有方法真实任务路由，并清楚区分训练时是否可知任务边界。保留同一方法同一 checkpoint 的两种读出，有助于把路由失败和模型遗忘分开。对共享骨干、私有头和任务模块分别计数，汇总实际保留参数、回放容量及字节、额外更新、选择交互、同卡训练时间和推理开销。共用预先指定的训练种子、评估器和独立最终评估种子。新增运行须先修订实验计划，避免把试跑结果直接提升为正式比较。
