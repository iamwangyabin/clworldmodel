# AWM-AutoRoute 论文实验总规划

**状态：当前唯一有效的论文实验总表。**  
**方法：AWM-AutoRoute（唯一正式方法）。**  
**范围更新于 2026-12-22。原有运行状态沿用各条记录的统计时间。**

本文档同时定义实验范围、运行单元、状态和总进度。其他协议、历史运行
记录和旧计划只提供来源与审计证据，不再各自充当待办清单。

## 1. 计数和准入规则

一个完整训练单元定义为：

> 一个 benchmark × 一个方法/对照/消融 × 一个预声明 seed，完成该课程的全部
> 任务、规定更新预算和最终评估，并保存可审计 manifest 与原始逐任务指标。
> Atari 和 CoinRun 各六个任务，COOM CO8 八个任务。

状态：

- `COMPLETE`：完整训练已经跑完；结果仍需完成本地备份、registry 导入和
  协议/可比性审计，才可写入论文最终表；
- `RUN`：正在运行，或结果仍在远端等待导入与审计；
- `TODO`：尚未启动；
- `HIST`：历史/退休/失败/停止证据，不计入分母完成量。

只有完全相同的协议、benchmark、seed、预算和评估才可填一个格。同一格的
失败与重试全部保留，但最多计一次完成。Smoke、部分任务、旧路由、根据结果
挑选的 seed，以及 AWM/D oracle 训练都不能冒充 AWM-AutoRoute 正式结果。

## 2. 论文范围（2.1–2.3 已冻结，2.4 单独跟踪）

### 2.1 主结果：30 个完整训练单元

目标：回答 AWM-AutoRoute 是否在 Atari 与 CoinRun 上同时改善学习、最终
保持和遗忘，并报告参数与存储代价。

| Benchmark | 方法 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | 小计 |
|---|---|---|---|---|---|---|---:|
| Atari | DreamerV3/FIFO | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE | 5 |
| Atari | ARROW-50 | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE | 5 |
| Atari | **AWM-AutoRoute** | RUN | COMPLETE | RUN | RUN | RUN | 5 |
| CoinRun | DreamerV3/FIFO | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE | 5 |
| CoinRun | ARROW-50 | COMPLETE | COMPLETE | COMPLETE | COMPLETE | COMPLETE | 5 |
| CoinRun | **AWM-AutoRoute** | RUN | RUN | RUN | RUN | RUN | 5 |

DreamerV3/FIFO、ARROW-50 和结构对照只是基线/对照。论文提出的方法只有
AWM-AutoRoute。2026-09-13 冻结主表的五个 Atari seed 为当时八个正在运行的
v4 pilot 中 seed 数值最小的五个：`175428134`（S24）、`238229439`（S25）、
`671523726`（S27）、`1171886581`（S22）、`1210121915`（S28）。这是一条与
性能无关的固定选择规则；五格不得按结果替换。其余三个正在运行的 S16
(`1527319854`)、S29 (`2188084315`) 和 S30 (`3571757014`) 作为额外稳健性证据，
所有成功、失败和停止结果仍须在附录披露，但不进入 57 的分母。主表使用非
配对多 seed 汇总，不进行伪配对检验。

Atari S25 已于 2026-09-14 成功完成。S28 attempt2 在完成 epoch 357、进入
epoch 358 后无 `run_status.json`、无 traceback 地停止；旧 attempt1/2 必须保留，
正式格已在 h1 空闲 GPU 上以相同 seed 从头启动 attempt4，旧 attempt1/2 与启动前失败的 attempt3 均保留。CoinRun S0 已从已推送、
clean 且与上游同步的 `c10ee1397b30d360b6f466510dd7b6734a2e02e9`
启动。CoinRun S1 也已从同一 `c10ee13` 提交启动。2026-09-15，三张云端空闲卡在锁定
`procgen==0.10.7`、`gym3==0.3.3` 环境及每卡 CUDA/Procgen smoke 通过后，
从同一干净同步提交启动 S2–S4；当前 CoinRun S0–S4 全部在运行。

### 2.2 容量组织对照：15 个完整训练单元

目标：排除“只是参数更多、只是 private actor、只是完整隔离”的替代解释。
范围固定为 Atari 三 seeds；这些对照是 task-aware 结构诊断，不与
task-ID-free 的 AWM-AutoRoute 冒充完全同协议排名。

| 对照 | S0 (`123456789`) | S1 (`1337`) | S2 (`31337`) | 小计 |
|---|---|---|---|---:|
| Shared WM + private AC | COMPLETE | COMPLETE | COMPLETE | 3 |
| Wider shared + private AC | COMPLETE | COMPLETE | COMPLETE | 3 |
| FullBank + private AC | COMPLETE | COMPLETE | COMPLETE | 3 |
| Frozen core + residuals | COMPLETE | RUN | COMPLETE | 3 |
| Independent residuals | COMPLETE | COMPLETE | COMPLETE | 3 |

这里采用已批准的 `CapacityOrganization-v1-Atari` 协议。旧的 Task-0、三任务
FullBank 以及其他退休结构不填这些格。
Frozen S2 与 Independent S2 已于 2026-09-13 在空闲的 h3 两张 GPU 上从
已推送、clean 且与上游同步的 `9d0f47b399f1e391b962cea1bf58572a9706555b`
启动；seed 均为预声明的 `31337`。 FullBank S1 完成并完成本地全量 SHA-256
校验后，其 h4 GPU 于 2026-09-13 复用同一已推送提交启动 Shared S2。 Shared S0 与 Wider Shared S0 随后成功完成并通过本地全量
SHA-256 校验；h2 两张空闲 GPU 已从提交 `9d0f47b` 分别启动 Wider Shared
S2 与 Atari ARROW-50 S1。后者明确记录为 CPU-resident float32 replay
执行配置，容量、保留与采样语义不变。Independent Residuals S1 于
2026-09-14 成功完成，并已完成本地全量归档和逐文件 SHA-256 校验；释放的
h4 GPU 随即从同一已推送、clean 且与上游同步的提交启动 Atari ARROW-50 S2。该运行已于 2026-09-15 成功完成，完整结果已全量同步并通过归档及逐文件 SHA-256 校验。
FullBank S2 于 2026-09-14 成功完成；释放的 h1 GPU 随即从提交 `9d0f47b`
启动 Atari ARROW-50 S3；FullBank S2 完整结果已通过逐文件 SHA-256 校验。
S3 首次尝试在 epoch 0 因 Triton 无法从主机 `ldconfig` 缓存发现
`libcuda.so` 而失败，失败目录完整保留；在 CUDA 编译 smoke 通过后，以相同
seed 从头启动 attempt2，并显式记录只影响编译器库发现的
`TRITON_LIBCUDA_PATH`。
Atari ARROW-50 S3 attempt2 已于 2026-09-15 成功完成并全量同步到本地；
归档 SHA-256 与远端一致，全部 48 个常规文件均通过远端逐文件 SHA-256 清单
校验。首次失败尝试继续保留。
Atari ARROW-50 S4 已于 2026-09-15 成功完成并全量同步到本地；归档 SHA-256
与远端一致，全部 47 个常规文件均通过远端逐文件 SHA-256 清单校验。
Shared WM S1 于 2026-09-15 成功完成并通过本地逐文件 SHA-256 校验；释放的
h1 GPU 随即从同一干净同步提交启动 Atari ARROW-50 S4，首个训练 epoch 已
完成。Wider Shared S1 随后成功完成并通过本地逐文件 SHA-256 校验；释放的
h1 GPU 已从干净、与已验证上游提交同步的 `8f39d00dfce8611956c37b25b0b2219f81347e2c`
启动 Atari AWM-AutoRoute S28 attempt4。当前保留方法聚焦测试为 38 passed，
目标 GPU 最小 CUDA smoke 通过。Atari ARROW-50 S1、Shared WM S2 与
Independent Residuals S2 随后成功完成；三者均已全量同步并通过逐文件
SHA-256 校验。Wider Shared S2 已于 2026-09-15 成功完成，完整结果已全量同步并通过归档及逐文件 SHA-256 校验。
Frozen S2 已于 2026-09-15 成功完成，完整结果也已全量同步；归档 SHA-256
与远端一致，且全部 80 个常规文件均通过远端逐文件 SHA-256 清单校验。

### 2.3 机制消融：12 个完整训练单元

目标：分别验证复用、功能保护、冲突处理和自适应压缩。范围固定为 Atari
三 seeds。每一项必须先冻结单变量协议和计算预算，再允许启动。

| AWM-AutoRoute 变体 | S0 | S1 | S2 | 小计 |
|---|---|---|---|---:|
| NoReuse：关闭历史机制复用 | TODO | TODO | TODO | 3 |
| NoFunctionalProtection：关闭旧功能保持目标 | TODO | TODO | TODO | 3 |
| NoConflictProjection：关闭冲突梯度投影 | TODO | TODO | TODO | 3 |
| NoRCC：关闭 return-gated structural compaction | TODO | TODO | TODO | 3 |

消融不得同时改变交互步数、Replay 容量、在线更新数、评估机会或任务标签。
若关闭 RCC 会减少边界更新，协议必须预先规定计算匹配方式或明确标成非计算
匹配，不能跑完后再选择解释。

### 2.4 八方法、三套课程的扩展主表

2026-12-22 确定下列方法和课程。各格列出同一版本完成的执行检查。
[PaperSuite-v3](../protocols/paper_suite_v2.md) 使用六个 Atari 游戏、六个
CoinRun 累积变体和 [COOM CO8](../protocols/coom_co8_rgb64_v1.md) 八个目标。
[执行记录](paper_suite_smoke_20261222.md) 保留版本、失败原因、复测与原始数据复核命令。

| 论文行 | 运行标识 | Atari | CoinRun | COOM CO8 |
|---|---|---|---|---|
| DreamerV3/FIFO | `dv3` | smoke | smoke | smoke |
| DreamerV3 + ER | `er` | smoke | smoke | smoke |
| DreamerV3 + EWC | `ewc` | smoke | smoke | smoke |
| DreamerV3 + PackNet | `packnet` | smoke | smoke | smoke |
| ARROW-50 | `arrow` | smoke | smoke | smoke |
| Dream Rehearsal（有界回放） | `dream_rehearsal` | smoke | smoke | smoke |
| PWM（离散规划改编） | `pwm` | smoke | smoke | smoke |
| **AWM-AutoRoute** | `awm` | smoke | smoke | smoke |

报告推理时全部隐藏真实任务编号。ER、EWC、PackNet 和 PWM 使用训练帧
质心选择任务分支，AWM-AutoRoute 沿用 v4 两帧概率重构。须区分训练标签、
自动路由、选模回合、额外更新、规划开销与历史存储量。
所有 smoke 使用缩短的任务时长和缩小的网络，未参与正式统计。

#### 当前部署计划（2026-12-23，取代下方的五种子派发计划）

用户指定复用已有实验，新工作只覆盖 S0、S1、S2（123456789、1337、31337）。
保留历史原始种子和完整记录，不按分数截取种子或补造配对。Atari、CoinRun
的 DV3/FIFO、ARROW-50 和 AWM-AutoRoute 均不再训练。CoinRun AWM 的失败尝试留档，不重试。
原论文 57 项统计单独保留。

| 课程 | 目标 | 复用 | 本轮 pilot 数 |
|---|---|---|---:|
| Atari | ER、EWC、PackNet、有界 Dream Rehearsal、PWM 各三种子 | [有界 Dream Rehearsal S0](records/dream-rehearsal-arrowmatched-bounded-s0-20260910/record.json) | 14 |
| CoinRun | 同上，各三种子 | 无 | 15 |
| COOM | 全部八个方法，各三种子 | 本轮已完成的 S0 ARROW-50 计入 24 项 | 24 |

18 组共 54 个目标位置，其中 1 个来自历史记录。调度器管理 53 项，含已完成的单元。
历史 Dream Rehearsal S0 取相同六项任务、种子及 540 个 epoch 的边界记录。
其动作选择为随机且评估环境种子随评估推进。新版使用固定的独立评估种子和确定性动作。
重评前分列 S0 和 S1–S2。未经核验不得把历史结果标为新版统一配对结果。
全部新项沿用各自 PaperSuite-v3 的 pilot 预算、任务顺序和评估安排。报告按设备注明 CUDA 或 MUSA。

| 设备 | 分工 | 单元数 |
|---|---|---:|
| 4090-1 | CoinRun Dream Rehearsal S0，Atari PWM S0–S2 | 4 |
| 4090-2 | Atari PackNet S0，CoinRun PWM S0–S2 | 4 |
| 3090 | COOM 八个方法各三个种子 | 24 |
| 3080 | Atari EWC S0–S2 | 3 |
| S4000 八卡 | Atari ER S0–S2、Dream Rehearsal 与 PackNet S1–S2，CoinRun ER、EWC、PackNet S0–S2 和 Dream Rehearsal S1–S2 | 18 |

CUDA 清单由 `scripts/paper_fleet.py plan` 生成。S4000 在控制目录使用
`python -B -m scripts.paper_musa_fleet --root "$RUN"` 读取 `reassignment.json`
中的暂停回执，保留五个原有卡位，接收十三个待跑任务。每卡至多两个进程。
最后两个 CoinRun PackNet 在对应前序任务成功后用 `--wait-for-prior` 启动。
调度切换时，按用户授权撤下 12 个不再需要的在跑项，保留原始日志并与失败及已完成记录分开。
撤下的 Atari 为 DV3 S0–S4、ARROW-50 S0–S3、Dream Rehearsal S0 与 S3、ER S3。
原三项等待中的 S4 不再派发。旧清单仅作历史追溯。

#### BF16 混合精度修订（2026-12-23）

按授权将 20 个未完成的 FP32 pilot 归档并用相同种子从头运行，另外 32 个待跑项
使用同一 [BF16 协议](../protocols/paper_suite_bf16.md)。
调度清单内已完成的 COOM ARROW-50 S0 保留 FP32，禁止重复派发。
历史结果保留原精度、原协议和种子。中止日志与新训练分开，新旧进度不相加。
训练版本固定为 `f16c7184d4617d4ad2b7fe36a01ac3ddd063f5c7`。
每个新单元先通过本机 smoke，再执行 pilot。每次均检查世界模型、策略及价值网络
的 BF16 输出，记录 FP32 权重和设备。统计时按版本、后端和精度区分。

#### 原四机部署记录（2026-12-22，已被替代）

**8 个方法 × 3 个 benchmark × 5 个种子，共 24 组、120 个完整课程单元。**
这次使用 [PaperSuite-v3](../protocols/paper_suite_v2.md) 已登记的 `pilot` 预算。
所有方法按相同的 S0–S4 配对，沿用项目 [DV3/FIFO 的种子顺序](../../scripts/run_dv3_fifo_atari.py#L32)
`123456789`、`1337`、`31337`、`42`、`987654321`。原 57 个单元的分母和历史
种子保持不变。短测单列。正式统计前需核准适配差异、预算、种子和可比性。

- [x] 在四台指定机器上建立独立、干净的训练目录，校验已推送版本，首批各通过一次目标 GPU 短测。
- [x] 生成并部署 120 个唯一单元，核对远端清单和本地矩阵相同。首批四项均已写出模型和策略更新。
- [x] 备份首批日志，核对 COOM 首个边界的 20 万次训练决策和 16 个自然结束的 Pitfall 评估回合。
- [ ] 完成 S0 共 24 项。逐项核验任务切换、历次评估、额外更新、实际回放字节和原始回报。
- [ ] 完成 S1、S2 共 48 项和 S3、S4 共 48 项。按机器独立顺序推进，每台先跑完本机 S0 队列。
- [ ] 复核失败和中断记录，补齐本地备份并校验 SHA-256。保留失败目录，禁止根据分数换种子。
- [ ] 完成协议审计，按课程汇总五种子的最终表现与遗忘，单列 COOM 成功率、规划和选模开销。

| 主机 | 显存 | 每个种子的先后顺序 | 五种子合计 |
|---|---:|---|---:|
| 4090-1 | 24 GB | CoinRun AWM-AutoRoute → CoinRun Dream Rehearsal → Atari EWC → CoinRun ER → Atari PWM | 25 |
| 4090-2 | 24 GB | Atari PackNet → Atari AWM-AutoRoute → CoinRun PackNet → CoinRun EWC → CoinRun PWM | 25 |
| 3090 | 24 GB | COOM 依次运行 ARROW-50、AWM-AutoRoute、PackNet、Dream Rehearsal、ER、EWC、DV3 → CoinRun DV3、ARROW-50 → COOM PWM | 50 |
| 3080 | 10 GB | Atari DV3 → Atari ARROW-50 → Atari ER → Atari Dream Rehearsal | 20 |

每行首项于 2026-12-22 16:01（北京时间）启动。16:28 复查时 4 个 pilot 在跑，116 个待跑，
尚无完整课程结束。Atari、CoinRun 各有 6 个任务，每单元 8,847,360 次决策。COOM 有 8 个任务，
每单元 1,600,000 次决策。每个边界为每个已见任务安排 16 个独立评估回合。不同课程时长不同，
上表的单元数量不能直接换算成 GPU 小时。

[调度清单和操作说明](../../scripts/README.md#paper-fleet)以
`0a98a80f950b95d09a24ef90b364b526cd089dc5` 为训练版本，
`6bf69ea8c8b28c82834bab7428bd5c299db717fc` 为首批队列版本。
每卡串行，每项先 `smoke` 后 `pilot`。断开 SSH 后继续运行。训练中断时
`inference.pt` 只能用于推理，无法恢复训练。每台服务器的 `status.json` 给出当前进度。

##### CoinRun × AWM-AutoRoute · S0 第一次运行中断

2026-12-22 北京时间 16:01:35–21:39:52，4090-1，种子 `123456789`，
训练提交 `0a98a80f950b95d09a24ef90b364b526cd089dc5`。目标 GPU 短测通过。
`pilot` 完成 173/540 个训练块，最后写入的计数为 2,834,432 次决策、
173,000 次在线世界模型更新和 138,400 次策略更新。只有第一个任务的
16 个评估回合完整。此记录不计为成功，不能用来填报最终性能。

执行器记录退出码 134，系统崩溃日志确认 `SIGABRT`。未找到可用的转储或
Python 回溯。所查内核日志中未见同时发生的 OOM 或 NVIDIA Xid，根因未明。
保留原始日志、计数和失败目录。首次运行的 `pilot/updates.jsonl` 的 SHA-256
为 `4016c812df2798ece2b7192ab5c447bf7a9ab24b865ec1115b01fedd8810f50a`。

恢复策略为保留同一训练版本、同一台机器、同一种子及原预算，排队从头重试一次。
为后续进程启用 `PYTHONFAULTHANDLER=1` 以记录致命信号的调用栈。失败尝试
单独计入计算消耗。重试沿用原单元，不新增种子，也不拼接两次尝试的指标。

## 3. 不增加完整训练单元的评估与图表

以下工作复用已完成 checkpoint；分别跟踪完成状态，但不进入 57 个训练分母：

| 产物 | 数据/评估 | 状态 |
|---|---|---|
| 主结果表 | Acquisition、Final、Forgetting、raw per-task returns、retained params/bytes | TODO |
| 持续学习曲线 | 四阶段/六任务曲线与 task × stage retention matrix | TODO |
| 容量 Pareto 图 | Final performance 对 retained parameters/bytes | TODO |
| Oracle routing 上界 | 同一 AWM-AutoRoute checkpoint 的 oracle-route 与 auto-route 评估；不是第二个方法 | TODO |
| 路由诊断 | route accuracy、confusion、return gap、reset latency | TODO |
| Historical reuse | gate/route 权重加功能干预后的性能变化 | TODO |
| Retained width | 每任务最终 Q/F/P 宽度及实际参数/字节 | TODO |
| Predictive retention | 代表任务上 `H=1,2,4,8,16` open-loop prediction error | TODO |
| 统计与报告 | 预声明聚合、置信区间/IQR、表图生成命令、原始指标追溯 | TODO |

Oracle routing 只是相同模型的诊断读出，名称写成
`AWM-AutoRoute (oracle-route evaluation)`，不得引入 `AWM-O` 或把 AWM
重新包装成第二个正式方法。

## 4. 原冻结范围的总进度

冻结的完整训练总量：

\[
30\;\text{主结果}+15\;\text{结构对照}+12\;\text{机制消融}
=\boxed{57\;\text{个完整训练单元}}
\]

截至本文档建立时：

| 状态 | 数量 | 比例 |
|---|---:|---:|
| COMPLETE | 35 | 61.4% |
| RUN | 10 | 17.5% |
| TODO | 12 | 21.1% |
| **总计** | **57** | **100%** |

训练完成度为 `COMPLETE / 57 = 61.4%`，已有/在途覆盖率为
`(COMPLETE + RUN) / 57 = 78.9%`。`COMPLETE` 是确实跑完，不代表已经通过
最终论文可比性审计。严格复核后，当前二十二个云端完整结果均已全量同步到本地；
归档 SHA-256 与远端一致，且每个常规文件均通过远端逐文件 SHA-256 清单校验。

## 5. 执行顺序

1. 完成 35 个 `COMPLETE` 的本地备份、registry 导入和协议可比性审计；不匹配
   的格转 `TODO` 并写明原因，但不得声称从未运行。
2. 等待并导入 10 个 `RUN`；失败记录保留，未完成格仍是 `TODO`。
3. 主结果与容量组织对照的未完成格均已在途；等待 Atari S28 重试与
   CoinRun S0–S4 等运行完成，不再临时增加主表单元。
4. 容量组织对照 15 格已全部完成或在途，不再新增临时格。
5. 冻结四份单变量消融协议，通过测试与目标 GPU smoke 后运行 12 格。
6. 统一生成诊断、表格和图，不手工抄最终数字。

任何新增 benchmark、额外 seed、外部基线或细粒度超参数消融都先作为本计划的
显式修订，不得用空卡临时创造实验。

## 6. 云端结果备份规则

云端实例不是结果的唯一保存位置。每个运行遵守以下顺序：

1. 运行中定期拉取配置、manifest、日志和已有原始指标；
2. `run_status.json` 确认成功后，立即拉取完整结果目录，包括所有最终模型和
   task-boundary/analysis snapshots；
3. 本地逐文件核对大小和 SHA-256，写入备份 manifest；
4. 将小型结果摘要导入 `docs/experiments/records/` 并重建 registry；
5. 只有本地备份验证通过后，才允许释放或删除云端实例/目录。

完整结果先落入被 Git 忽略的原始备份区
`runs/cloud_result_backups/<YYYYMMDD>/completed/<host>/<run>.tar`；协议审计通过后
再解包/导入规范目录 `runs/capacity_controls/<run>/`。Git 只保存可审计的小型
结果记录。严格复核显示，当前二十二个云端完整结果均已完成全量本地归档与校验，
包括日志、指标、manifest、大型 `.pt` 与 boundary snapshots。运行中任务的
四机元数据快照已保存。

## 7. 明确不在当前分母中的内容

- AWM/D 作为独立论文方法；
- D-AutoRoute v1/v2、AWM-AutoRoute v3 和一帧路由结果；
- 已退休的 KAN、KARROW、MoE、旧 FullBank/LoRA/REC 等方法；
- smoke、单任务 gate、未完成对应课程的 partial run；
- 第 2.4 节尚未冻结运行格的 COOM 与外部基线扩展；
- CoinRun 结构对照和 CoinRun 机制消融；
- R2-Dreamer、Dream Rehearsal 或更多外部基线，除非在看到结果前正式修订本计划。

这些材料继续保留为 provenance，不参与当前 57 个训练单元的完成百分比。

## 2026-12-22 S4000 pilot handoff (superseded by §2.4)

Keep S0 Atari DV3 on the original 3080. An exclusive PAUSE on its pending
queue and the captured source status transfer the other 19 Atari cells to
the eight-card host. Do not release that hold without reconciling the target
directories. Keep the original matrix of 120 unit IDs, budgets and seeds.
The earlier requirement to keep all seeds on one host is superseded for
these cells. Stratify execution data by device and disclose the MUSA backend.

The S4000 training checkout tracks `codex/paper-musa-s4000` at
`f903c599d0ad27cb50ef6ecdd758f25714c571a7`. A separate control checkout
generates placements with `python -B -m scripts.paper_musa_fleet --root "$RUN"`
from `source-paused.json`. Use the absolute campaign root and put the control
checkout and its src directory on PYTHONPATH. Pass `--unit` to run a single
assigned unit in its locked slot. The first eight jobs cover the four methods
twice. Add the second slot only after checking device utilization, host
resources and pilot progress. The last three jobs use freed first slots.
Each unit runs its own smoke before the pilot. Each launch fetches the training
branch. Keep failed attempts separate and preserve all original source jobs.

For each last-wave cell, `--wait-for-prior` waits on the first process's
slot lock and checks its successful exit and full pilot ledger. It fetches
fresh upstream evidence when the slot becomes available. A network failure
before the job directory exists permits a fetch retry. Any training failure
stops the slot and remains recorded. Do not queue expiring relay bundles.
