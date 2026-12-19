# vLLM 三层缓存管理开发路线

## 当前主线 · DeepSeek-V2-Lite MoE 权重 Offload

目标是在 GPU 执行原有 MoE 计算，让高复用的路由专家驻留 GPU、温专家缓存在 DRAM、冷专家由本地 SSD 提供。需要时沿 SSD → DRAM → GPU 异步回载，并用可控预取降低真实路由缺页造成的停顿。首版锁定 DeepSeek-V2-Lite、16 GB 显存和 16 GB 主存的单机、TP/PP/DP 各 1、eager 推理。**BF16 整模型首版即接入 SSD。** 验收覆盖 BF16、FP8、NVFP4、INT4，每种固定 checkpoint revision、量化方案和可接入显式 Top-K 的 kernel 后端。Gate、共享专家和其余模型层首版常驻 GPU，KV Cache 与权重协同计量。 [DeepSeek-V2-Lite 模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/raw/main/config.json) · [现有 MoE 接入点](vllm/model_executor/models/deepseek_v2.py#L294)

### 容量依据与迁移边界

模型共 27 层，首层为 Dense，其余 26 层各有 64 个路由专家和 2 个共享专家。每个 token 在每个 MoE 层选择 6 个路由专家。单个路由专家的 gate、up、down 共 `3 × 2048 × 1408` 个权重元素。估算只计路由专家的矩阵载荷，实际以 kernel 打包后的字节数为准，并另计 scale、zero point、对齐、共享专家、其他模型层、激活与工作区、KV 和 staging。 [官方模型结构](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite#5-model-architecture)

| 存储格式 | 每路由专家裸载荷 | 1,664 个路由专家合计 | 首版必须随专家移动的内容 |
| --- | ---: | ---: | --- |
| BF16 | 16.5 MiB | 26.81 GiB | 融合后的 gate/up `w13` 与 down `w2`，保留 BF16、shape、stride 及对齐。 |
| FP8 | 8.25 MiB | 13.41 GiB | 固定一个 E4M3 权重方案，搬运 kernel 格式权重和对应 scale。按所选方案保留输入 scale 或动态量化配置。 |
| NVFP4 | 4.125 MiB | 6.70 GiB | 固定一个 ModelOpt NVFP4 checkpoint 与可分离路由的后端，保留 E2M1 packed 权重、FP8 块 scale、全局 scale 及该后端使用的输入 scale。 |
| INT4 | 4.125 MiB | 6.70 GiB | 首版固定一个 GPTQ/Marlin W4A16 组合，记录分组和对称性，搬运重排后的 packed 权重、scale，以及该布局实际读取的 zero point、分组索引和排序元数据。 |

BF16 整模型约 `15.7 × 10^9 × 2 B ≈ 29.2 GiB`，其中路由专家裸权重约 26.81 GiB。即使按显存和主存各 16 GiB 的名义上限相加，留给系统、推理进程、KV Cache、激活、CUDA 工作区和两级传输缓冲的也只有约 2.8 GiB。BF16 整模型采用 SSD 支持的有界专家缓存。GPU 槽位由驻留的非路由权重及峰值推理开销后的显存余量确定。DRAM 同时扣除宿主或 WSL 实际保留、进程峰值和 pinned staging，再计算温专家预算。SSD 保留完整可寻址的专家后备，按实际打包大小、部署目录余量和原始 checkpoint 与构建产物的同时占用预检。 [官方模型结构](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite#5-model-architecture) · [资源安全预算](#p1--自动计算并验证安全容量上限)

层级共享常量随权重版本保留在 GPU。逐专家的 scale 和索引与权重以同一 slot 代次发布。以仓库量化方法的 `process_weights_after_loading` 和最终 kernel 读取项为准，验证 kernel 持有的 scale 引用确实来自当前 slot，并核对 swizzle、padding 与对齐。NVFP4 与 INT4 分别走各自后端。 [FP8 MoE](vllm/model_executor/layers/quantization/fp8.py#L480) · [ModelOpt NVFP4 MoE](vllm/model_executor/layers/quantization/modelopt.py#L926) · [GPTQ MoE](vllm/model_executor/layers/quantization/auto_gptq.py#L516) · [量化格式说明](https://docs.vllm.ai/projects/llm-compressor/en/stable/guides/compression_schemes/)

迁移复用 KV 引擎的字节槽位、引用与代次、异步 I/O、预取预算、背压、CUDA event 和容量保护。专家权重是同一模型版本下的只读数据，完整专家包是最小可用单位。SSD 或可重建的打包权重文件保留权威副本，干净的 GPU/DRAM 副本淘汰时直接释放槽，SSD 有副本时无需 GPU→DRAM→SSD 重写。跨请求共享按模型版本、量化/打包版本、层、专家及 rank 隔离。SSD 读取失败时用可信权重源恢复同一个专家，来源均不可用时明确失败。KV 的连续前缀、重算回退与逐块发布语义留在 KV 路径。 [现有 DRAM 槽](csrc/native_kv_dram.h) · [原生 SSD 引擎](csrc/native_kv_cache.h)

现有 `UVAOffloader` 和 `PrefetchOffloader` 分别提供按参数访问 CPU 权重与按层分组异步预取，作为基线并复用其 pinned staging、copy stream 和 event 契约。专家级的新接入点放在 `MoERunner` 得到真实 `topk_ids` 之后、`RoutedExperts.forward_modular` 之前，优先在该路径封装，减少对核心调度文件的改动。现有 monolithic kernel 在内部做路由，首版仅接入已验证能接收外部路由并访问压紧 slot 的后端。 [UVA](vllm/model_executor/offloader/uva.py#L23) · [按层预取](vllm/model_executor/offloader/prefetch.py#L142) · [路由与调用边界](vllm/model_executor/layers/fused_moe/runner/moe_runner.py#L649) · [官方 offload 参数](https://docs.vllm.ai/en/stable/cli/bench/throughput/#offloadconfig)

### M0 · 先锁定四种后端和可达到的收益

- [ ] **固定模型与权重配方。** 从同一 DeepSeek-V2-Lite revision 为四种格式固定来源或量化导出配方，记录权重配置、运行时实际 dtype、kernel、硬件、scale 布局、对齐和打包版本。每种用实际专家张量跑一层 GPU 常驻参考，验证接收显式 `topk_ids/topk_weights`、压紧物理行和 scale 元数据的可行性。首版 NVFP4 和 INT4 各验收一个确切组合，后续 checkpoint 家族按同一矩阵逐项扩展。以同格式、同 checkpoint 的常驻路径核对数值。 [量化后处理](vllm/model_executor/model_loader/utils.py#L141) · [vLLM ModelOpt 支持](https://docs.vllm.ai/en/stable/features/quantization/modelopt/)
- [ ] **采集真实路由与可隐藏的带宽。** 分开采集 prefill 与 decode、低并发与高并发下每层所需专家的并集、重用距离、等待时间和字节。对常驻、现有 UVA/按层预取做基线，离线按相同 GPU/DRAM 容量重放 LRU 与频率+近期性策略，增加事后最优缓存作为收益上界。BF16 单 token 若 26 层的 6 个选中专家全缺页，仅裸权重就要传约 2.51 GiB，实际可行性取决于热专家命中、批内复用及传输重叠。先测 staging H2D、SSD 读和可用重叠窗口，再决定各档缓存大小及可支持的并发。 [官方模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/raw/main/config.json)

### M1 · 在 16 GB 显存和 16 GB 主存上流式启动 BF16 三层路径

现有 vLLM 支持 safetensors `lazy` 按张量读取和 `runai_streamer`。默认加载器先在目标设备构造模型，再填充权重。当前 BF16 MoE 在构造时按全层专家数分配 `w13`、`w2`。UVA 和按层预取可以在层构造期间把选中的参数转到 CPU，后处理也可能把 CPU 参数临时搬到 GPU。启用流式读取时仍需单独限制参数分配和后处理的峰值。 [加载选项](https://docs.vllm.ai/en/stable/cli/serve/#loadconfig) · [构造与加载顺序](vllm/model_executor/model_loader/base_loader.py#L139) · [专家权重分配](vllm/model_executor/layers/fused_moe/unquantized_fused_moe_method.py#L91) · [现有权重卸载](vllm/model_executor/models/utils.py#L1002) · [后处理设备上下文](vllm/model_executor/model_loader/utils.py#L218)

- [ ] **构造前确定各类权重的落点。** 从 safetensors 分片索引和文件头建立 `(layer, expert, component)` 到文件、字节范围、shape 和 dtype 的映射，允许同一专家的张量分布在不同文件。沿用模型加载器的张量命名与权重映射规则。GPU 常驻的 Gate、共享专家和其余权重直接填充到最终张量。路由专家在启用三层 Offload 时只登记描述符，GPU 仅按预算分配专家槽位。在专家参数创建处跳过默认的全专家 `w13`、`w2` 分配，避免 GPU 和 DRAM 提前物化全量路由专家。 [默认加载器](vllm/model_executor/model_loader/default_loader.py) · [DeepSeek 权重映射](vllm/model_executor/models/deepseek_v2.py)
- [ ] **按层组织、按专家流式填充 SSD 后备。** SSD 上的原始张量区间满足运行时读取要求时，索引直接引用源文件。需要融合或重排时，按一个专家或预算允许的少量专家读取 `gate/up/down`，优先在 CPU 上组装 BF16 `w13`、`w2`，直接写入 SSD。需要 GPU 后处理的格式只使用预留的有界 GPU 工作区。读取、打包、写入可流水并行，共用字节和在途数上限，写端跟不上时暂停读端。单个 BF16 MoE 层的路由专家裸载荷约 1.03 GiB，后处理工作集按专家计费。校验权重包和索引完整性后再发布，按 checkpoint revision、量化和打包版本复用已校验的产物。失败时清理未发布产物。启动完成前确认专家索引与 SSD 后备可用，启动预取受 GPU/DRAM 预算限制。
- [ ] **在本机 WSL2 接通 SSD→pinned DRAM→GPU。** 复用 C++ 引擎的后台读取队列和已有 CUDA host registration 能力。先在 WSL ext4 上验证实际专家包的文件偏移、长度和缓冲地址对齐。GPU 和 DRAM 温缓存均未命中时，后台 worker 用 `pread` 直接填入预注册的 pinned staging，优先探测 `O_DIRECT`，不满足条件时用 buffered `pread` 填入同一类缓冲。完整读取并校验后，在独立 CUDA stream 提交 H2D，计算流等待对应 event。H2D 完成后回收 staging，GEMM 完成后才允许复用 GPU 槽位。温缓存命中直接安排 H2D，已读入 staging 的冷专家按复用价值晋升，避免每次缺页都留下 DRAM 副本。 [现有 C++ 读取](csrc/native_kv_cache.cpp#L385) · [本机 pinned memory 验证](TASK_REPORT.md#L18) · [WSL CUDA 配置](vllm/platforms/cuda.py#L346)
- [ ] **用单专家双缓冲建立回载基线。** 先实测单专家读取和异步 H2D，再用两块 staging 重叠下一专家 SSD 读与当前专家 H2D，BF16 裸载荷共约 33 MiB，另计对齐和元数据。实际在途规模按成功注册的 pinned 容量、宿主与 WSL 余量和 GPU 可用槽位裁定，注册失败时收缩 staging 并重试。按需请求优先拿队列与槽位，预取按剩余预算运行。分别测 SSD 等待、H2D、可重叠时间以及批内合并读取的效果，再增加并发和缓冲大小。检查实际挂载点 `O_DIRECT` 模式、WSL 虚拟盘与其宿主卷余量。 [本机 ext4 记录](TASK_REPORT.md#L463) · [NVIDIA WSL pinned memory 限制](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#known-limitations-for-linux-cuda-applications) · [资源安全预算](#p1--自动计算并验证安全容量上限)
- [ ] **接通路由与固定 GPU slot。** 先对一个 MoE 层验证，再扩到全模型。GPU 侧用真实 Top-K 去重、查 residency 并将逻辑专家 ID 映射到物理 slot，保留路由权重、归一化、token 位置与聚合语义。全命中走设备侧分发，缺页只异步交接紧凑的缺页描述符给后台。复制流完成后计算流等待 event，GEMM 完成前保护权重和 metadata。批内专家并集超过 slot 预算时，以受限专家波次执行，汇总原始 Top-K 的全部贡献后生成该步输出。
- [ ] **验证启动峰值与首请求。** 先验证单层和跨分片专家，再在目标机器验证首次构建、已有产物重启、启动预热和首次推理。按构造、读取、打包和发布阶段记录 GPU allocated/reserved 峰值、主存 RSS、cgroup 页缓存、pinned staging、工作区及 SSD 临时空间。增加层数时，路由专家的临时载荷峰值应受在途预算约束。用预留系统空间后的实际可用容量验证整模型启动和真实 SSD 专家缺页，核对 BF16 输出。测试打包中断和 SSD 空间不足，确认及时释放临时资源。 [资源安全预算](#p1--自动计算并验证安全容量上限)

### M2 · 在三层路径上验证故障恢复、异步预取与压力控制

- [ ] **验证专家包事务与回收。** 按同一 `slot_id + generation` 发布权重和元数据，待读写引用与 CUDA fence 全部释放后复用。注入短读、请求取消、过载、迟到完成和模型版本切换，验证错误不会传播到专家 kernel，staging 可以回收，SSD 后备仍然可重读。
- [ ] **先做可验证的预取，再做自适应热度。** 用同一层前几个 decode step 的真实路由及近期命中估计下一步专家，热门专家可在当前层之前启动传输。实际 Top-K 到达后复用或接管已有作业，预测失误走按需加载。首版 GPU 和 DRAM 分别在可回收专家中执行 LRU，使用中或传输中的专家持有保护引用。优先给按需留读队列、staging 和 H2D 带宽，过载时先停止投机。按命中使用率、浪费字节、临界路径未隐藏时延与内存/SSD 压力调节 GPU/DRAM 运行配额，并与 KV 传输协调。分别验证热点稳定、高并发专家并集扩张和冷热突变。 [现有 CUDA 事件预取](vllm/model_executor/offloader/prefetch.py#L532)

#### M2 可选优化 · GDS 直读 GPU 专家槽位

GPU 和 DRAM 均未命中时，符合条件的专家数据可通过 GPUDirect Storage（GDS）从本地 NVMe DMA 到 GPU，避开该次回载的 DRAM 载荷缓冲和 H2D。GPU 命中直接执行，DRAM 命中继续走异步 H2D。DRAM 温缓存仍按复用情况准入。现有 C++ SSD 引擎采用 `pread` 读入主机缓冲，vLLM 已有独立的 KV GDS worker，可复用其直读探测和 I/O 完成契约。 [NVIDIA GDS 数据路径](https://docs.nvidia.com/gpudirect-storage/overview-guide/functional-overview.html) · [C++ SSD 读取](csrc/native_kv_cache.cpp#L382) · [vLLM KV GDS worker](vllm/v1/kv_offload/fs/gds/worker.py#L32)

- [ ] **在支持的平台上验证真实直读。** 本机 WSL2 + GeForce RTX 5060 Ti 继续以 SSD→DRAM→GPU 验收 BF16。GDS 在满足 NVIDIA 支持矩阵的 Linux 环境和实际专家文件挂载点上验证 GPU、驱动、文件系统及 PCIe 路径。启动时关闭 cuFile 兼容回退做有界直读探测，检查数据和直读统计。探测失败时整条路径走现有分级后端并记录原因。 [本机验证环境](TASK_REPORT.md#L18) · [NVIDIA GDS 支持矩阵](https://docs.nvidia.com/gpudirect-storage/release-notes/support-matrix.html) · [直读探测参考](vllm/v1/kv_offload/fs/gds/worker.py#L75)
- [ ] **将直读接入 C++ 专家回载后端。** 沿用专家索引、预算与 `slot_id + generation`，仅将布局已经满足 kernel 要求且满足 GDS 对齐的文件区间读入预留的 GPU 槽位。打包时为文件偏移、长度和设备地址预留对齐，原始 checkpoint 区间逐个验证。复用文件句柄和有界 GPU 缓冲注册，计入显存和注册资源预算。先用后台线程执行 `cuFileRead`，再测 `cuFileReadAsync` 或批量 I/O 的收益。所有段完整读取、校验及代次检查通过后才发布槽位和唤醒计算。短读、取消或回退要等已提交 I/O 完成后才能覆盖或复用槽位。 [cuFile API 与对齐要求](https://docs.nvidia.com/gpudirect-storage/api-reference-guide/cufile-api-functional-specification.html)
- [ ] **按实际缺页收益决定启用。** 固定专家热集、缓存预算和请求轨迹，对照分级回载和 GDS，记录真实直读字节、回退原因、SSD 读量、DRAM staging 峰值、未隐藏缺页耗时及 TTFT/TPOT p95。先验证 BF16 的数值一致性，再对 FP8、NVFP4、INT4 分别验证打包布局、元数据和对齐增量。只有直读确认生效，且收益超过测量波动并满足业务延迟和资源预算，才按部署启用。

### M3 · 四格式端到端验收与启用条件

- [ ] **把同一方案拓展至 FP8、NVFP4、INT4。** 保留共同的有界加载、slot 与传输协议，在格式适配器定义 pack/unpack、逐专家元数据和 kernel 视图。记录各格式后处理的实际工作集和层级共享元数据，按 GPU/DRAM 预算验收打包峰值。每种格式用真实权重验证 GPU 命中、DRAM 命中、SSD 缺页、淘汰后重新装入、重复加载和并发使用。能全驻 GPU 的紧凑格式用受控的专家容量上限触发三层路径，同时验收全驻时的延迟。搬运前后核对权重及元数据字节与 slot 代次，和同格式常驻参考对照 Top-K ID/权重、层输出、贪心输出及 logprobs。
- [ ] **交付容量与性能两组对照。** 固定硬件、并发、上下文和权重版本，对比可运行的常驻、UVA/按层预取、专家级 DRAM 和 DRAM+SSD。对超过本机预算的常驻或纯 DRAM 配置记录容量边界，在资源充足的设备做同格式参考。报告模型加载峰值、稳定 GPU/DRAM/SSD 占用、专家命中和 SSD→DRAM/H2D 实读、缺页等待、预取准时率及浪费、TTFT/TPOT p50/p95/p99 与吞吐。BF16 的首个整模型门槛是在 16 GB 显存与 16 GB 主存预算内从 SSD 流式启动，触发真实专家回载并获得与 BF16 参考一致的输出；FP8、NVFP4、INT4 沿用同格式验收。首版 eager 达标后，单独验证异步调度、固定地址及可捕获的事件依赖，再启用 CUDA Graph。随后扩展 TP/EP 时补专家分片与各 rank 的就绪和版本约束。

## KV Cache 既有验证与保留路线

KV Cache 的已验证收益和原有路线保留作资源预算与传输重用的参照。其后续回归使用 Qwen3-0.6B 单实例、单卡、单 FullAttention KV group、BF16、`FLASH_ATTN`、`LBHNC`、64 tokens/block。 [第九轮实施报告](TASK_REPORT.md#L2531) · [模块契约](vllm/v1/kv_offload/ARCHITECTURE.md)

### 当前功能边界

| 组件 | 已验证能力与适用范围 |
| --- | --- |
| DRAM 与 SSD | `NativeDramPool` 和 `NativeKVEngine` 管理各自的槽位、引用、LRU 与在途保护。支持按需回载、异步 PCIe H2D/D2H、`on_eviction` 下沉、有界预取和可选子批并行读。生产 `native_ssd` 的已验证范围为单组、`world_size=1`、每 chunk 一个 block、本地 SSD。当前配额、地址映射和槽位文件在初始化时确定，尚无自动策略切换或物理热扩缩容。SSD 索引只驻内存。 [DRAM 布局](vllm/v1/kv_offload/cpu/spec.py#L177) · [SSD 槽位文件](csrc/native_kv_cache.cpp#L195) |
| 回退与观测 | 原生读队列硬上限、按需保留槽和共享预取取消已修复。小池真实服务验证部分短读的连续前缀保留、下沉短写的逐块发布、取消和超时后的排空。新增短读、短写和取消指标。同窗口读写用例的排空后 DRAM 驻留量为 7/12，压力写入覆盖仍有缺口。该故障试验使用单并发槽和受控注入。 [预取修复](TASK_REPORT.md#L2610) · [故障试验](TASK_REPORT.md#L2702) |
| GPU 块池 | 生产路径仍用 Python `BlockPool`。独立 C++ `NativeBlockPool` 原型与 Python/golden 的 40 行固定轨迹全一致。生产接线、GPU 槽位代次和 CUDA 完成栅栏、异步调度与 CUDA Graph 下的三层验收仍待完成。GPU Worker 负责张量和 CUDA 拷贝。 [生产构造点](vllm/v1/core/kv_cache_coordinator.py#L127) · [原型对照](cache/p2/results/parity_report.json) |

本次在 WSL 复跑 8 个定向测试文件，**195 项通过**，包括预取、原生 SSD、DRAM 下沉、并行读、指标和 C++ 块池原型对照。报告列出的四个生产与测试文件的 SHA-256 与当前工作树一致，并从 r7 原始数据重新核对了下表。真实服务故障场景和性能数字沿用第九轮实测。完整 SHM 套件仍有超时及失败，单独清理套件的通过范围见报告。 [第九轮验证与边界](TASK_REPORT.md#L3261)

### 主要收益与优化取舍

以下为第九轮 r7 冻结配置的客户端 TTFT p50。`CPP` 表示 C++ DRAM 主层、原生 SSD 与 C++ 拷贝计划。`Python + 原生 SSD` 保留 Python DRAM 主层并关闭原生拷贝计划。 [原始矩阵与对照限制](TASK_REPORT.md#L2997)

| 场景 | 实测结果 | 下一阶段关注点 |
| --- | --- | --- |
| 4×8K 长前缀 | warm 的 GPU-only → CPP 为 661→490 ms（−25.8%）。清 GPU/DRAM 后为 1036→720 ms（−30.5%），重新命中 16,384 tokens。 | 保住长前缀的驻留、下沉与连续回载覆盖。 |
| 4×8K，同命中量 | 清 GPU/DRAM 后，CPP 为 720 ms，Python + 原生 SSD 为 714 ms，两者均命中 16,384 tokens。CPP 的 SSD 读取约 0.734 s，H2D 合计约 0.070 s。 | 当前可确认的端到端收益来自复用替代重算。优先改善覆盖与读队列，GPU 块池接线和分段 H2D 后置。 |
| 32×2K 短前缀并发 | 清 GPU/DRAM 后，GPU-only 1165 ms、CPP 1191 ms。默认 5120-token 门槛使 CPP 的 SSD 命中量为 0。无容量上限、无回载门槛的 Python FS 臂为 690 ms。 | 短前缀在并发下值得做同容量对照，按实际读代价与重算代价决定是否回载。 |
| 16×8K 长前缀过载 | 清 GPU/DRAM 后，GPU-only 3602 ms、CPP 3620 ms。CPP 只保住 8192 个可回载 tokens，写入丢弃和淘汰影响覆盖。纯 GPU 命中的短前缀另有约 2–3 ms client TTFT 差异。 | 先定位丢写、淘汰和分配拒绝各占多少。只有确认容量导致有价值前缀丢失时才扩容。对 GPU 已命中的请求减少外部层工作。 |

r7 各臂的布局、回载策略、容量和启动顺序存在差异。下一轮用容量、命中结构和策略匹配的交错对照区分原生实现、缓存覆盖与传输策略的贡献。旧的 2 GiB DRAM / 8 GiB SSD 是实验档位。 [结论适用范围](TASK_REPORT.md#L3218)

另一个已验证的收益是写入节省。同一条 DRAM 压力轨迹中，`eager` 切换为 `on_eviction` 后，5 轮 SSD 写入合计从 15.31 GiB 降到 4.79 GiB（−68.8%），两者均成功回载 5/5。这个结果适用于该压力轨迹，混合线上负载的尾延迟仍需单独对照。 [下沉写入对照](TASK_REPORT.md#L903)

### P0 · 先定量找出可回收的收益

- [ ] **把未命中拆到可改进的原因。** 用同一请求轨迹交错跑 GPU-only、DRAM-only 和 DRAM+SSD。比较 Python/C++ 主层时固定 SSD 后端、容量、布局、淘汰和回载规则，单独消融拷贝计划。有容量约束的 FS 对照独立跑。对 4×8K、16×8K、32×2K 和短前缀纯 GPU 命中分别记录连续覆盖、`source block reused` 丢写、LRU 淘汰、分配拒绝、阈值拒绝、队列拒绝及回退重算。用 shadow lookup 与固定重放估计多一档 DRAM 或 SSD 的边际覆盖，覆盖共享前缀和直通冷流量。 [已有实验入口](cache/r7/README.md) · [存储丢弃与重复性](TASK_REPORT.md#L3187)
- [ ] **建立回载与重算的代价曲线。** 同长度交错跑命中回载和显式重算，扫 DRAM/SSD 两种来源、请求率、混合长短读和冷写流量。输出连续前缀长度、排队+SSD 读取+H2D 的实测代价、跳过 prefill 的收益，以及业务 TTFT/TPOT p95/p99、吞吐和写入量。保留带误差的发布门槛，弱证据沿用已验证决策。先检查可通过上游写入窗口和保护优先级保住的长前缀，再判断扩大资源的收益。 [已有阈值与并发结果](TASK_REPORT.md#L1521)

### P1 · 自动计算并验证安全容量上限

- [ ] **实现只读预算采样与候选上限。** 启动时及低频采样时，逐域计算 `可授予总量 = 现有已计费 KV + 可用余量 − 非 KV 保护量 − 尚未兑现的预约`，取适用域和部署配额的最小值。现有 KV、在途预约和共享页各计一次，余量为负时给出收缩目标。以业务无 KV 或现有稳定配置的峰值、增长速率和采样/回收响应时间估计保护量，叠加部署声明的保留底线。输出每个输入、实际选中的瓶颈、对齐前后上限和降档原因。 [Linux cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html) · [Linux 压力指标 PSI](https://docs.kernel.org/accounting/psi.html)

  - **DRAM** 取宿主或虚拟机 `MemAvailable` 的保守窗口值、进程所在 cgroup 及各受限祖先的有限 `memory.high/max − memory.current` 余量、`/dev/shm` 可用空间、部署的 pinned 内存和 NUMA 预算的交集。为模型与非 KV 工作集的后续增长、读写线程 scratch、传输与扩容暂存、元数据留出余量。按实际 shared row stride 和复制份数向下取整。页分配和 CUDA 注册成功后才公布可用容量。 [Linux MemAvailable](https://man7.org/linux/man-pages/man5/proc_meminfo.5.html)
  - **SSD** 用实际槽位路径所在挂载的 `f_bavail × f_frsize`、目录/项目配额和部署保留量计算。WSL2 或薄置备存储同时核对 VHDx 所在宿主卷或底层池的真实余量，分别记账。为日志、检查点、文件系统元数据与同盘应用的写入增长保留空间。用 `slot_stride` 与段对齐算槽数，并核查实际 extents 和空间扣账。扩容须确认物理空间已预留，再发布新的可用槽。 [statvfs(3)](https://man7.org/linux/man-pages/man3/statvfs.3.html) · [fallocate(2)](https://man7.org/linux/man-pages/man2/fallocate.2.html) · [WSL 虚拟磁盘与宿主空间](https://learn.microsoft.com/en-us/windows/wsl/disk-space)

- [ ] **在保护线内找出最大合格容量。** 先以 shadow 模式跑预算，验证缺失数据、父 cgroup 紧缩、容器 `/dev/shm` 小于内存、文件系统配额变化与 WSL 宿主余量不可见。随后在有预算和回滚能力的部署上，从已验证档位按整段增量扩展，每次重新采样并验证授予的物理空间、业务及同盘负载的尾延迟、内存/IO PSI、换页及 cgroup 事件。达到保护线、发现干扰或后续容量无边际收益时记录原因并回退到已通过档位。分别发布**安全上限**和**运行目标**，后者按当前可复用工作集在上限内调整。缺失关键余量或保留量时，沿用已验证的固定配额或关闭相应层的自动增长，保留手动模式。验证没有 OOM、异常换页、空间耗尽或 SLO 越线。

### P2 · 随缓存压力切换策略并在线扩缩容

- [ ] **先上线可回滚的策略切换。** 在 tiering manager 消费每步的轻量快照，由后台汇总 GPU/DRAM 命中、SSD 连续前缀覆盖、可回收槽、引用、丢写、队列等待、I/O 与宿主余量。以 shadow 决策校准以下切换条件，用持续窗口、双阈值与冷却时间防止振荡。压力触及保护线时立即停止新扩容和投机作业。复用当前 tier 实例及布局，在步边界按配置代次切换准入与回收规则，已提交作业沿原规则完成和结算。 [预取与按需准入](vllm/v1/kv_offload/tiering/manager.py#L1360) · [下沉与写入](vllm/v1/kv_offload/tiering/manager.py#L2138)

  - **GPU 命中或低复用**时，对已覆盖请求旁路外部 I/O，对连续低收益的新请求减少缓存写入。
  - **DRAM 有余量且前缀热**时，保留高复用块并优先从 DRAM 回载。写入优先保住有复用证据的长前缀，及时放弃低价值写入，减少源 GPU 槽复用前无法完成的无效预约。
  - **DRAM 压力高、SSD 健康且可复用覆盖受损**时，用 `on_eviction` 下沉可复用冷块。只有对照确认提前落盘有净收益并且写预算充足时，才允许选择性 `eager` 写。SSD 回载需要 `预计排队 + SSD 读 + H2D` 在误差裕量内优于重算。
  - **SSD 或宿主过载**时，优先按需作业、削减预取与并行度并限制新 SSD 写。必要时跳过高代价回载并收缩有效配额。有余量且净收益稳定后分档恢复。
- [ ] **先改变有效容量，再释放或补齐物理容量。** 用现有固定 region/slot file 实现有效配额与准入上限的自动调节，分别展示逻辑、已承诺、实际驻留/磁盘已分配容量。物理扩缩容沿独立段或稳定 slot-id 区间实现，先接 SSD，再接 pinned DRAM。增长在后台预留、建段并验证，成功后原子公布。缩容先把段标记为退出并停止新分配，按需完成旧引用、取消投机任务、淘汰符合条件的冷块，待 CUDA 和 I/O 完成、索引摘除后再注销 pinned 页或回收文件区间。已有引用的槽位地址保持有效，失败时保留原可用范围并回滚未完成的预约。物理回收以宿主实际可用空间为验收依据，固定映射配置可以通过轮转或重启生效。 [DRAM 映射与清理](vllm/v1/kv_offload/cpu/shared_offload_region.py#L168) · [SSD 物理槽位](csrc/native_kv_cache.cpp#L201)
- [ ] **联合验收高收益和资源安全。** 交错比较最佳固定档、仅策略动态、策略与容量联合动态。用 4×8K 验证已知收益保留，16×8K 验证回载覆盖、少重算和更低尾延迟，32×2K 验证按实际代价选择，纯 GPU-hit 验证回退开销。交替施加缓存峰值、低复用流量、同盘读写、可控内存/磁盘限额收紧及恢复。记录容量曲线、切换原因、实际回收、按请求命中及输出。业务 TTFT/TPOT 和同机负载满足约定的 SLO，排空后引用与保留归零，再扩大默认采用范围。以小容量故障矩阵回归取消、部分短读、下沉短写和晚到完成。 [既有故障用例](cache/r7_p13/RESULTS.md)

### 后置工作

- [ ] **基于额外收益再接入 GPU C++ 块池。** 若同策略、同覆盖下确认 GPU 元数据或复用栅栏是瓶颈，复用原型和 40 行对照测试做单组 opt-in 生产接线，补齐 `(block_id, generation)` 与请求/H2D/D2H/CUDA 完成栅栏。真实对照覆盖异步调度、CUDA Graph、共享前缀、取消、抢占和 reset，纯 GPU-hit p95 TPOT 相对 Python 后端回退不超过 5%。分段 H2D 待采到 memcpy/kernel 时间线并确认关键路径收益后推进。 [块池原型与接线边界](cache/p2/P2_NOTES.md) · [H2D 评估](TASK_REPORT.md#L2919)
- [ ] **按部署需求推进平台与布局。** 完整 SHM 套件、双服务资源协调、Ray、Rust 权重更新和 DP/PP 栅栏分别验收。进一步支持多 KV group、跨重启热复用、实例配额和权重预取时，明确命名空间、槽位/恢复语义及与 KV 共享带宽的隔离。 [部署与扩展边界](TASK_REPORT.md#L2919)
