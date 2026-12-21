# ATen 索引语义与图执行的正确性和延迟

先验证正确性和确定性，再衡量真实负载延迟、吞吐与显存。

| 步骤编号与内容 | 预期目标与判据 | 完成情况 | Commit ID | 实际效果（实测数据与代价） |
| :--- | :--- | :---: | :---: | :--- |
| I1 SIMD 整数位置生成 | 128K 逐项一致，消除前缀扫描，低于原 5.08 ms | [x] | c124260、a89c059 | int32 和 int64 各 4.23、8.17 µs，无临时张量 |
| I2 并行稳定选择 | 2K、16K、128K 的 K=512 低于 402、2767、21698 µs，含并列值和尾块对拍 | [x] | 7ba6fca、9d95145 | 27.46、54.68、169.81 µs，128K 单行 2 MiB SRAM |
| I2b 整数宽度转换 | 128K 避免步长 EDMA，低于原窄转换 109 µs，逐位对拍 | [x] | c787178、9e5ddc6 | 5.87 µs，18 个硅片用例通过 |
| I2d 并行分页索引 | 消除单行串行 gather，逐槽对拍 | [x] | 244225b、e252953 | 跨步读取、间接寻址逐项通过，共 21 项设备测试 |
| R2 输出布局及设备选择 | 切片两侧哨兵保持，图和普通执行一致，无设备不占卡 | [x] | 17e8e35 | 设备 27 项通过，不指定设备时 27 项跳过 |
| R4 BF16 并行选择 | 128K 选 512 低于 21.63 ms，值与原始下标逐项一致 | [x] | 5f1ec38 | 163 µs，37 项设备回归通过 |

## 原生 FP8 Linear

| 步骤编号与内容 | 预期目标与判据 | 完成情况 | Commit ID | 实际效果（实测数据与代价） |
| :--- | :--- | :---: | :---: | :--- |
| F2 清除逐次展开权重的 UE8M0 Linear | 删除 BF16 权重展开及对应接口，构建回归通过，原生 FP8 投影逐项对拍 | [x] | e5ebed3 | 绑定只跟踪实际工作区。单卡 42 项及 Meta 1 项通过，含四组坐标投影、非整行和原地残差回放。需要同步重编。 |

## 原生单平面 W8A8 与执行边界审计

| 步骤编号与内容 | 预期目标与判据 | 完成情况 | Commit ID | 实际效果（实测数据与代价） |
| :--- | :--- | :---: | :---: | :--- |
| W1 暴露原生 FP8 激活与尺度 | 真实设备投影、残差、回放逐项核对，非法尺度形状拒绝 | [x] | 4199c8e、c1584b9 | 单平面投影、外部尺度更新和原地回放通过。图使用实际 SRAM 用量，分块算子正确传递量化上限 |
| W2 删除 Argmax 重复调度 | ATen 与自定义入口共享 L2 工作区契约，核对设备输出与图回放 | [x] | f89db51 | 闭环解码和索引回放通过。151936 列单行从 12.18 降至 9.18 µs，显式工作区保留 |
| W3 设备变长行写入 | 每批 0 次主机回读，至多 4 次 TPC 发射，验证空段、跨行、图回放和 128K 行宽实测 | [x] | da8f31a | 跨缓存行、空段、70 段变化回放均通过。128K 宽 48 行从 1202.11 降至 17.98 µs |
| W4 分块尺度回归 | 对拍 K 尾块、多列块、跨行块、任意 N 组宽、原地残差和图回放 | [x] | 83717b2 | 4 组分块投影精确回放通过，含 K=272、N 组宽 73 和多轴分块。共 53 项选定回归通过 |

## Phase A/B/C：主机大页观测、单图重叠与通用融合

| 步骤编号与内容 | 预期目标与判据 | 完成情况 | Commit ID | 实际效果（实测数据与代价） |
| :--- | :--- | :---: | :---: | :--- |
| A3 Host PMMU 大页观测与 2 MiB 对齐注册 | 暴露 `host_mapping_is_hugepage`（映射自 `grt_host_mapping_is_hugepage`）与 2 MiB 对齐验证，闭环设备侧大页观测 | [x] | 25aaee2、6465d23 | Mod 4 真机实测 45.73 GiB 非 2 MiB 整倍主机表（`186,000,019` 行）：基址 2 MiB 对齐、Linux THP 46830/46830 MiB (100%)、Gaudi2 PMMU `0xfff0800000000000`（`host_mapping_is_hugepage=True`），首/中/末行 TPC 直读逐位一致；同步更新 `test_rebind_index_output_unaligned` 对齐契约用例，CTest 1/1、Mod 4 pytest 54/54 全过 |
| A4 通用 ATen 覆盖与跨步/广播/GEMM 布局收敛 | 补齐 `softplus`、位运算、`round`/`sign`、OCP `float8_e4m3fn`、`im2col`、`index_copy_`、`searchsorted`、布尔掩码、跨步 GEMM 与 O(1) 广播 | [~] | 71d0aea..5a43074 | 功能全通，但审计检出 4 项严重退化/契约缺口（`outer_iters>256` 劫持 EDMA 慢 96.6×、`searchsorted` 展开 68–237 次发射且 NaN 错、`index_copy_` 复用 `index_put_` 破坏契约且中间维循环 514 次发射、标量 FP8 7.87 ms）；已拆入 R5/R6 清债重构 |
| R5 P0 收敛 `_copy_from` 跨步调度与批量向量转置 | 删除 `outer_iters>256` 经验阈值；可规约为批量 2D 转置（1B/2B/4B/8B/16B）直走 `GaudiRT::ops::transpose_batched`，非转置走 5×EDMA 2D；补 ABBA 带宽门禁 | [x] | a4bcf83 | 已删除 `outer_iters>256` 劫持；Mod 4 实测 `BF16 1024×256×8/1024×257×8/1024×1014×8/8112×1014×8` 分别 `49.2/48.6/119.3/709.8 µs`（170–371 GB/s，较退化版快 200–427×，较旧 EDMA 快 4.4–16.7×），`FP32 8109×1014×8` `3.20 ms`（164.5 GB/s），均 `tpc=1` |
| R6 P1 桥接层瘦身与严格 ATen 契约门禁 | `searchsorted` 改单发射 `GaudiRT` 原语并修 `NaN`；`index_copy_` 彻底剥离 `index_put_`（长整型索引/负索引/越界/shape/dtype 严抛错，`dim>0` 走单发射 `scatter_axis`）；布尔掩码行广播走零同步 `where`；新增发射次数与负向语义单测门禁 | [x] | a4bcf83 | 已完成桥接层瘦身与 `tests/test_primitive_gates.py` 门禁：`searchsorted` `N=16/8K/128K` 从 68/185/237 降至 `tpc=1` 且 NaN 全通；`index_copy_` 6 项负向契约严抛错且 `outer=1/16/512` 均 `tpc=1`；`fp8` cast `54.34 µs`（快 144.8×）；布尔掩码零同步捕获通过；CTest 1/1、Mod 4 pytest 78/78 全过 |
| R7 直接下沉块收集与 64 位行广播并固化回归门禁 | `gaudi_gather_out`（含全 64 位 2D gather 与 3D 块广播 gather）直走 `gather_axis_block`；`Pattern B esz==8` 行广播直走单发射 `bcast_row_u64`；在 `tests/test_primitive_gates.py` 固化 64 位精度、单发射与带宽门禁 | [x] | a81b108 | 消除 `gather` 双转置/212 MB 临时张量/64 位高字截断及 4 核 848 MB 广播路径；Mod 4 实测 `bcast_row_u64` 131.8×、`i64_cmp` 126×、`gather` 12.1×；CTest 1/1、Mod 4 pytest 80/80 全过 |
| B1.0-B1.3 硬件 Profiler、注意力/归约绑定与 `sorted=False` 基数选择 | 接入 `torch.gaudi.profiler` 自动 ATen/通信 Scope 采集；绑定滑窗/稀疏 LSE 注意力、`weighted_relu_reduce`、SIMD 布尔/小 K 归约与单发射 `topk(sorted=False)` | [x] | 545f635、e5a795a | Mod 4 硅片回归全通，端到端 `hw_timestamps_overflow=0` |
| B1.5 共享图内存池、通用 dtype `reduce_scatter` 与设备数学/索引收敛 | 实现 `torch.gaudi.graph_pool_handle()` 跨图临时 HBM 复用池；推广 `ProcessGroupGaudi::_reduce_scatter_base` 至全 dtype/ReduceOp（基于 `all_to_all` 消除原地别名风险）；修复高维 `index_put_` 广播与跨步 `embedding`，补齐设备原生 `log1p`/`expm1`/`cumprod` | [x] | fc295e6 | 多档图捕获从 `49 s / 6.72 GB` 降至 `6.05 s / 0.84 GB`（显存 -8×、耗时 -8×）；Mod 4 `test_primitive_gates.py` 15/15 全通，双卡 `reduce_scatter` 全 dtype 通过 |
| B2-P0 Profiler 屋顶线与独立 Compute/Comm 区间绑定 | 在 `torch.gaudi.profiler` 透传核心 ATen/自定义算子的精确 `flops` 与理论 `hbm_bytes`（动态访存严标 `DynamicUnknown`），并在导出的硬件物理账单中输出真实 Compute/Comm 物理重叠交集、未隐藏通信时间及 MME/HBM/NIC 屋顶线利用率 | [x] | 2d9f7b7、afb0f6b、f2b0748 | 完整透传 `DynamicUnknown` 账本（`accounting_complete`/`coverage_pct`/`known_lower_bound_gbps` 及未知态 `null` 带宽）、`pdma_tx2` 物理 Compute‖NIC 交集与图内 `mme_kernel_util_pct`；固化 128K/1M 池不变性、间接查表与 MoE 未知访存门禁，Mod 1 `test_primitive_gates.py` 22/22 与 2 卡重叠门禁全过 |
| B2.0 桥接层清债与流式原语 1:1 绑定 | 暴露 `torch.ops.gaudi.slice_copy_dynamic_out`、`scan_last_dim` 与 `reduce_axis`；**删除** `gaudi_aten_ops.cpp` 中 `gaudi_cumprod_out` 的 `O(log L)` 循环与 `gaudi_comm.cpp` 中 `_reduce_scatter_base` 的 `P-1` 次逐切片归约循环；Mod 4 `test_primitive_gates.py` 固化零主机同步、真实尺寸延迟与有效带宽门禁（允许必要多阶段硬件 SOB） | [x] | c45e08a、1bf702e、ee95bbc | 3 个流式原语 1:1 绑定与桥接层循环删除完成；修复 `tests/test_primitive_gates.py` 3 项脚手架错误及 128K BF16 累加参考，Mod 1 硅片门禁全绿 |
| B2.1 参数化图热修补、`ProcessGroupGaudi` 真 SOB `async_op` 与 `torch.gaudi.Comm` 变长原语 | `torch.gaudi.Graph` 暴露参数槽位热修补（统一字节单位与双阶段容量校验，覆盖 `BF16/FP32/INT32/INT64` 与 `0`/非`0` 交替回放门禁）；`ProcessGroupGaudi` 严格守标准 `c10d` 契约，即时执行与图捕获统一承担本地分片复制、跨流硬件 Fork-Join 与缓冲生命周期，`Work` 提交即独立推进并保证 `isCompleted()` 完备 | [x] | e99a12e、ee95bbc、18d7ee0 | `Graph.mark_comm_slices(dtype=...)` 入口一次转字节并统一静态/动态 `resolve_comm_v_bytes()` 容量校验，根治 8 字节宽度少传一半；废除 `GaudiWork::post_join_fn_` 延迟提交修复 `INT32 SUM` `isCompleted()`；即时执行与图捕获统一在 `ProcessGroupGaudi` 完成 Self-Copy 与硬件 SOB Fork-Join；主机 6/6、ELF 边界 1/1、Mod 4–5 2 卡 `test_comm_dynamic_gates.py` 全过 |
| B2.3 可组合分页流式打分、动态块选择与 MME 对照绑定 | 1:1 绑定 `gather_strided_2d_out`、`paged_weighted_score_topk_out`（可选 `out_topk_vals` 与设备侧短路参数）与 `row_topk_dynamic_out` | [x] | 8bce644、7fbfdf8 | 完成 1:1 自定义算子绑定与 Meta 推导；主机 6/6 与 Mod 1 `test_primitive_gates.py` 22/22（含短路、动态长度 Top-K 与有界 MME 路径对拍）全过 |
| C2a 轻量 FX → VLIW 融合前端（`torch.compile(backend="gaudi")`） | 将纯 elementwise / row-reduce 子图自动下沉至 `PointwiseBuilder` / `RowReduceBuilder`，编译期快速失败、形状多态且可入图捕获 | [x] | 15b30eb | 新增 C++ RAII `_C.CodegenKernel` 桥接与正式 Dynamo `"gaudi"` 后端（写安全 `_safe_dce`、`F.softmax`/`rms_norm`/`layer_norm`/`SplitPair` 宏下沉、行标量锚点传播凸子图划分）；纯主机 9/9、真机 CTest 1/1 + 39/39 pytest + `test_host_unit` 7/7 全过；ABBA `[1024, 5120]` BF16 Residual+RMSNorm `159.6 → 59.4 µs`（`2.69×`）；8 卡图捕获解码单步 TPC 发射 `-14.1%`（`4,369 → 3,752`） |
| C2b `complex64` 实虚视图 | 补齐 `complex64` 实虚视图支持 | [ ] | — | 规划中 |

## Phase D：通信薄桥收敛、谓词与低比特/采样绑定

| 步骤编号与内容 | 预期目标与判据 | 完成情况 | Commit ID | 实际效果（实测数据与代价） |
| :--- | :--- | :---: | :---: | :--- |
| D0.1 砍除通信双栈、64 KiB 阈值与 `int64` 拆分残留 | 收敛 `gaudi_comm.cpp` 消除 `TorchGaudiCommHandle`/`ProcessGroupGaudi` 重复编排；定长集体通信切纯字节契约并删 `to_comm_dtype_and_mult`；删桥接层 `65536u` 阈值；打通 `CommSliceSlot` + `*_v_async` 异步重叠正交组合并补 2 卡门禁 | [x] | 37253dd | `gaudi_comm.cpp` 收敛为单一内部实现并删除 `to_comm_dtype_and_mult` 与桥接层 `65536u` 阈值；2 卡 `test_comm_dynamic_gates.py` 验证 INT64/BF16 动态 `CommSliceSlot` + `*_v_async` 物理重叠与 INT64 字节广播全通 |
| D0.2 零同步调试门禁与 Phase 0 基线合入 | 暴露 `torch.gaudi.forbid_sync()` 调试守卫，全量主/真机门禁全绿后合入 `main` | [x] | 3e81221 | 双构建落地 `torch.gaudi.forbid_sync()` 线程局部守卫；连根修复 `c10d::ProcessGroup` 下内部重复释放 GIL 导致的 `PyEval_SaveThread` 崩溃（GIL 释放严格收口至 pybind11 `call_guard` 边界）并固化标准 `torch.distributed` 2 卡门禁；ELF 边界 1/1、主机 7/7、单卡 23/23、2 卡动态通信与 8 卡整模全过，已快进合入 `main` |
| D1.1-D1.2 绑定精简分页索引、硬件谓词与纯写 FP32 归约 | 1:1 绑定拆除伪通用参数后的正交分页索引原语及 L1 确定性 FP32 归约/RDMA 窗口预取，补齐主机 Meta 与真机门禁 | [x] | 191df31、656acff | D1.1（`191df31`）移除 `bmax_skip_threshold` 并固化 128K MME/diff-Q 门禁；D1.2（`656acff`）暴露 `Comm.{all_reduce,reduce_scatter}(..., deterministic_fp32=...)`、`ProcessGroupGaudi` 原生 `FP32 SUM` 纯写确定性归约（替代 `AllGather` 临时缓冲）以及 `torch.gaudi.sram_scope()` + `prefetch_to_sram()`（零私有属性非拥有 SRAM Tensor 视图）；CTest 1/1、主机+Mod 4 30/30、Mod 4,5 `test_comm_dynamic_gates.py`（含 FP32 `count=1/131/32K`、BF16 确定性 Eager/Graph 0 位差及 AR‖SRAM 预取 GEMM）与 `sglang-gaudirt` 21/21 全过 |
| D2.1-D2.3 绑定低比特 KV、标量统计采样、Top-K/Top-P 重归一与校验树原语 | 1:1 透传 `FP8_143`/`MXFP4` KV 格式、12B 标量统计 `sample_vocab_out`、`top_k/top_p_renorm_prob_out` 与 `build/verify_tree_*_out`，补齐主机 Meta 与 `forbid_sync()` 真机门禁 | [x] | 684755f、4d3f97a | `684755f`（D2.1）1:1 绑定低比特 KV 接口（`kv_store_rows_`/`kv_store_inplace_`/稀疏/滑窗/分页注意力与分页打分），Mod 4 `24/24` 过；`4d3f97a`（D2.3）扩展 `sample_vocab_out` 可选 12B 标量输出并 1:1 绑定 5 个设备采样/校验树原语（`PrivateUse1 + Meta`），同步按 `GaudiRT@e355a50` 跨谓词 Hasse 声音成本细化 128K 短路门禁（`B=1<50 µs, B=16<80 µs`）；CTest `1/1`、主机 `7/7`、Mod 4 `test_primitive_gates.py` `25/25`（含 `forbid_sync()`）全过 |
| D3.0 零同步索引/散射累加、标准 c10d 点对点与低比特 KV 读取绑定 | 补齐纯设备 `repeat_interleave`/`sort.stable`/`forbid_sync` `index_copy_`、`kv_gather_rows_out`、`aten::scatter_add{_, .out}` 及标准 `c10d` `send/recv`/`batch_isend_irecv` | [x] | 3a187c1、779ee0b、427d3ba、6c53990 | 全部 1:1 绑定至底层通用原语，支持 `BF16/FP8_143/MXFP4` 往返门禁、EPLB 专家直方图与点对点迁移；主机与单/双卡真机门禁全过 |
| D3.1 4 GiB 跨界稳定性门禁与设备级 Eager MoE 计划缓存 | 固化 Static-CQ 4 GiB 跨界与多图连续回放真机门禁；在设备作用域建立强类型 Eager MoE `GraphExec` 计划缓存（不侵入 `KernelCache`） | [x] | b28f1aa、12aff9b | `test_graph_stability_gates.py` 3/3 真机门禁通过；设备级强类型 Eager MoE 计划缓存消除重复构图与依赖分析，配合 GaudiRT 单遍 Static-CQ 显著压降 8 卡 Eager Prefill 主机气泡；主机 7/7、真机 CTest 1/1 + 31/31 pytest 全过 |

## Phase E：编译器语义根治、P2P/索引/图契约与纯 C-ABI 闭合

| 步骤编号与内容 | 预期目标与判据 | 完成情况 | Commit ID | 实际效果（实测数据与代价） |
| :--- | :--- | :---: | :---: | :--- |
| E1 编译器统一别名、写效应与输出逃逸分析 | 重构 `compile.py`：统一区分 alias-preserving no-op 与 fresh-storage 分配（`x+0`/`x*1`/`clone`/`_to_copy`），将 `out=` 参数与可变 schema 纳入写效应真源，禁止对写/逃逸节点折叠、融合或 DCE；固化全部反例门禁 | [x] | 12ae8b1 | `_EffectAnalysis` 统一建模 Union-Find 别名等价类、`out=`/`inplace=True`/`schema.is_mutable` 写效应、输出逃逸与 RAW/WAR 精确融合窗口 `[place_lo, place_hi]`；Mod 4 `test_compile_gaudi.py` 11/11（含 `y=x+0` 原地写、`out=` 写入、WAR 与 ≥2.0× ABBA 加速门禁）全过 |
| E2 P2P `tag` 完整透传与随机推测采样绑定更新 | `ProcessGroupGaudi::send/recv` 及 `batch_isend_irecv` 正式透传并校验 `tag`（含单卡自环与双卡逆序 `tag` 门禁）；`verify_tree_sample_out` 透传 `threshold_acc` 并补确定性算法参考对拍门禁 | [x] | 9198590 | `ProcessGroupGaudi` 完整透传 `tag` 并接入 `grt_p2p_work_t` 独立推进（含单卡自环逆序 `tag`、双卡合并/非合并逆序 `tag` + `is_completed()` 与同 `tag` FIFO）；`verify_tree_sample_out` 新增 `threshold_acc` 并补 8 组上游参考确定性对拍；主机 `test_host_unit.py` 7/7、Mod 4 `test_primitive_gates.py` 28/28、Mod 4,5 `test_comm_dynamic_gates.py` 全过 |
| E3 图设备校验、公开索引越界报错与纯 C-ABI 零 C++ 符号闭合 | ① `graph_set_tensor` 强校验图/张量同设备并加双卡负例测试；② 公开 ATen 索引接入设备侧 sticky OOB 标志并在非 `forbid_sync` 边界/同步点抛 `IndexError`；③ 迁移 `csrc/` 全部 `gaudirt::` 调用至版本化 `gaudirt/c_api.h`，CMake/CTest 固化 `nm -u` 零 `_ZN7gaudirt` 门禁 | [x] | aea45a6 | 全量迁移 `csrc/` 7 个源文件 + 新建 `grt_codegen_c.hpp` 至纯 C11 ABI（`_C.so` 仅链接 `libgaudirt_c.so`，`nm -u` 0 个 `_ZN7gaudirt` 符号，0 编译警告，CTest 3/3 过）；8 个公开 ATen 索引算子全接 sticky OOB `IndexError` 与精确 64 位符号语义，双卡跨设备 `graph.set_tensor` 原子拒收；纯主机 7/7、Mod 4 109/109、Mod 4,5 2/2、`sglang-gaudirt` 44/44 全过 |
| E4-E5 透传三态谓词 Profiler 账单与混长/MoE 回归门禁 | 透传 `flops_accounting_complete` 与真实执行 MME 算量字段；固化 128K `1×128K + 15×128` 混长显著加速与多几何 MoE 回归门禁 | [x] | c0a1ca8、6a9cd2c | `c0a1ca8`（E4）透传三态 `flops_accounting_complete`/活跃触发 MME FLOPs 并在未知态输出 `MME: UNKNOWN`（拒报假 `0%`），固化 128K `L=0/8K/128K` 与空/活跃 `HybridMme` 门禁；`6a9cd2c`（E5）固化 `B=16` 128K 单图活跃行紧缩（`1×128K+15×128` `2,057–2,086 µs` 对比 `all-128K 4,976 µs`，MME FLOPs 收缩 `16×`，16→8→4→2→1 桶切换与 `vals+block_max` 0 差）及屋顶线 MoE 跨格式选型门禁；纯主机 7/7、零重编 C-ABI Mod 4 111/111、Mod 4,5 2/2、`sglang-gaudirt` 44/44 全过 |
| E6 C-ABI v20002 握手、`detach()` 元数据隔离与 CPU 精确索引契约门禁 | ① 切换 `grt_op_verify_tree_sample_v2` 并在加载期强制校验 `GRT_C_API_VERSION>=20002`；② 修复编译期 `detach()`/`alias()` 逃逸或元数据就地修改别名问题；③ 对齐 PyTorch CPU 索引类型契约（空非整索引旁路、`scatter_add_` `int32`、`index_fill_` 严格 `int64`）并补非校准几何混长门禁 | [x] | 9bb5efc、d57128e、ead298d | `9bb5efc` 切至 `grt_op_verify_tree_sample_v2` 并新增模块加载期 C-ABI 主/最小版本校验及 `_C.c_api_version()`；`d57128e` 新增 `can_fold_distinct_wrapper()` 保护逃逸与就地变元数据的 `detach()`/`alias()` 包装器（CPU+真机双测）；`ead298d` 严格对齐 PyTorch CPU 索引类型契约并固化非校准几何 `B=12 H=24 D=96 K=256 C=16384`（覆盖 `act={12,6,1,0}`）单图门禁；最终版 CTest 3/3（`_C.so` 零 `_ZN7gaudirt` 符号）、主机 7/7、Mod 4 6 套真机门禁 114/114、2 卡 `test_comm_dynamic_gates.py` 2/2 全过 |


## Phase F：全栈架构减法与单流 Decode 宿主/通信开销收敛（Wave 1–2）

| 步骤编号与内容 | 预期目标与判据 | 完成情况 | Commit ID | 实际效果（实测数据与代价） |
| :--- | :--- | :---: | :---: | :--- |
| F1 (Wave 1) 固定小块 Pinned Slab 与 `aten::_foreach_copy_` | ① 为 `GaudiPinnedMemoryAllocator` 增加有界 2 幂小块 pinned slab（`256B..64KiB`，`<= 2 MiB/dev`，关停时统一清理），消除每步 `async_d2h` 触发内核 `grt_host_alloc_pinned/free` PMMU ioctl；② 实现原生 `aten::_foreach_copy_` 消除 `cuda_graph_buffer_registry` 退化 | [x] | — | CTest 5/5、`Pinned slab`（10 次分配复用 2 址）与 `_foreach_copy_` 单元全过；配合 Wave 1 8×HL-225 `C=1` DSpark Decode 从 `37.77 → 35.62 ms/step`（`-5.7%`），`aten::_copy_from` 调用 `24.0 → 9.4 次/步`（`-61%`），宿主气泡 `4.06 → 3.09 ms/step`（`10.8% → 8.4%`）；注：`gaudi_comm.cpp` `_CommHandle`/`all_reduce_async` 经核查仍为公有 API 回归门禁覆盖，保留未删 |
| F2 (Wave 2) `gaudi_comm.cpp` / `gaudi_custom_ops.cpp` 审计结论 | 核查 `_CommHandle`/`all_reduce_async` 与 75 个 `torch.ops.gaudi.*` 实际调用方 | [x] | — | 经全仓扫描：75/75 `torch.ops.gaudi.*` 均有调用方（0 个死算子），`torch.gaudi.Comm`（`_CommHandle`）与 `ProcessGroupGaudi.all_reduce_async` 均在公有文档/多卡回归测试覆盖内，不盲目删公有接口；Wave 2 减法全部收敛至 `GaudiRT` 内部通信与重放层 |
