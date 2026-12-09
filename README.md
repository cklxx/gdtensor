# grouped dtensor

分组分布式张量（grouped dtensor）的 view、布局和 IO 核心。Python 包名与 import 路径仍为 `gdtensor`，本文档其余 `gdtensor` 字样均为实际包名、模块路径或命令，不随展示名变化。仓库：[cklxx/gdtensor](https://github.com/cklxx/gdtensor)。唯一设计依据是 [DTensorsView-design.md](docs/DTensorsView-design.md)。实现与测试的对应关系见 [SPEC_TRACEABILITY.md](SPEC_TRACEABILITY.md)。

| namespace | 导出范围 |
|---|---|
| `gdtensor` | `get_tensor_ids`、`get_gd_tensor`、`make_gd_tensor`、`get_d_tensor`、`reset_d_tensor`、`Result`、`Error` |
| `gdtensor.io` | `rank_load`、`prepare_rank_load`、`PreparedRankLoad`、`rank_save`、`chain_load`、`chain_save`、`chain_stat_mem_overhead`、`chain_stat_outbound_traffic`、`chain_stat_inbound_traffic` |
| `gdtensor.builder` | C.3 产品类型、BuilderMixin、`new_*`、view map，以及 C.4 的四个 helper |
| `gdtensor.session` | `StorageSaveSession`、`StorageLoadSession` |
| `gdtensor.access` | `DTensorDataAccessor` |
| `gdtensor.tag` | 八个 tag 类，以及 C.2 的 `Box`、`make_box_subclass` |

`Ok` / `Err` 只从 `gdtensor.tag` 导入。五个 torch 桥函数只从顶层导入。session / accessor 接口只从各自的 namespace 导入。`Result` 使用设计 C.2 指定的 Python 3.12 类型别名。

`gdtensor/internal/` 保存 plan、range、约束和区间运算。`gdtensor_conn/` 保存业务模型、布局策略、文件格式实现、模拟内存和多 rank runner。核心不导出 `ComputeFabric`，不决定 PP/DP/TP 拓扑或文件布局，不执行 LAWA。

IO 使用 session 的 `init_data_accessor()`。自定义 accessor 不需要内部 `index` 或 `bind`。buffer 回调支持分块，读写两侧可以使用不同的分块大小。LAWA 在 `torch.DTensor` 上计算，通过顶层桥函数取出和写回张量。

## 文件系统 SDK 接入

默认调用不变。省略 `io` 时，`make_storage_view` 仍创建本地 POSIX `FileIO`：

```python
storage_view = make_storage_view(tensor_ids, table, layout, root, coord=coord)
```

safetensors 可以通过 `SdkFileIO` 接入外部同步文件系统 SDK。外部创建 client，并将其传给现有 `io` 入口；`rank_load`、`rank_save` 和 `chain_load` 不需要修改：

```python
from gdtensor.io import chain_load, rank_load, rank_save
from gdtensor_conn.formats import make_storage_view
from gdtensor_conn.iobackend import SdkFileIO

client = YourFileSystemClient(endpoint="...", credentials="...")
storage_view = make_storage_view(
    tensor_ids,
    table,
    layout,
    "sdk://bucket/job-42/checkpoint",
    io=SdkFileIO(client),
    coord=coord,
)

rank_load(rank, compute_view, storage_view)
rank_save(rank, compute_view, storage_view)
chain_load(rank, read_chain)  # read_chain 的 source 使用上述 storage_view
```

client 采用 `gdtensor_conn.iobackend.FileSystemClient` 的结构化协议，不需要继承基类：

| 方法 | 必须满足的语义 |
|---|---|
| `metadata(key) -> (size, version)` | `version` 是非空字符串，并唯一标识不可变内容版本。不能只按路径或 size 作为版本。 |
| `read_range(key, offset, size, version) -> bytes` | 同步读取指定版本。短读会报错，不会进入 consumer callback。 |
| `create_staging(key, size)` | 创建或调整 staging 文件。相同 size 的重复调用不得清零已有内容；多个 rank 可以调用同一 shard。 |
| `write_range(key, offset, data) -> int \| None` | 同步写入。返回 `None` 表示全部写完；正整数表示实际写入数。`SdkFileIO` 会处理短写，零进展会报错。 |
| `sync(key)` | 返回前保证此前的写入已完成，并可由后续 publish 发布。 |
| `publish(temporary_key, final_key)` | 原子发布 staging 文件。 |
| `discard(key)` | 删除未发布文件；文件不存在时成功返回。 |
| `close_rank(rank, prefix=None)` | 释放该 rank 的句柄。没有 rank 句柄的 client 可以实现为空操作。 |

`root` 是 client 的 key 前缀。GDTensor 将 layout 中的相对文件名拼接到此前缀。所有方法必须同步；同一 client 被多个 thread rank 并发调用时，client 必须保证自身线程安全。

读取时，`SdkFileIO` 固定每个 rank/shard 的首次读取版本。后续 range read 显式携带该版本，`cache_identity()` 再检查当前版本，避免身份检查与实际读取指向不同内容。ETag 只有在 SDK 明确保证其为不可变内容版本时才能使用。

写入沿用现有提交顺序：

```text
各 rank 写 staging
→ sync 并原子发布全部 shard
→ rank barrier
→ 可选 HF index
→ 最后发布 .gdtensor_committed
```

普通 abort 只删除 staging。commit 结果未知时保留现场。与现有 POSIX 实现一样，同一 root 的并发 save 不受支持；需要避免新旧 shard 混合时，使用新 root，不要原地覆盖已 committed checkpoint。

边界：

- 当前适配仅覆盖 safetensors。向 DCP view 传 `SdkFileIO` 会明确报错；DCP 仍使用原有 Torch 后端。
- client 必须提供 range read/write。只支持整对象 PUT 的 SDK 需要先在外部实现完整 shard staging，不能把每个 CopyPlan range 当成独立对象上传。
- 第一阶段 `DiskNodeCache` 仍写本地盘，不随 source SDK 迁移。
- `gdtensor_conn` 是 connector/test harness，不是 release core API。生产框架的 builder 应在 `begin_load/begin_save` 中注入同一 backend。

完整可运行的内存 client 和读写示例见 `tests/sim/test_sdk_file_io.py`。

## 测试

领域、层级、用例数量、验证方式和缺口见 [测试矩阵](tests/README.md)。测试按 `core`、`io`、`checkpoint`、`torch`、`sim`、`demo` 分目录，共享 fixture 放在 `tests/support`；测试文件互不导入。

核心测试只调用设计 API。`tests/core/test_api_conformance.py` 检查导出、签名、产品字段和领域依赖，并递归检查测试及 sim 没有导入 `gdtensor.internal`。CRC 和期望字节由独立的 NumPy 切片与文件解析得到，不调用核心的 ownership、interval 或 payload index。distcp 仿真实现使用 JSON metadata，与 PyTorch DCP 的 pickle 格式不兼容。

### 串行/并行一致性和分片拼接

`tests/checkpoint/test_serial_parallel_crc.py` 直接验证“分片有没有拼错，并行读写是否与串行一致”。这组测试只使用同一批原始 arange 数据，不做平均计算。它有 12 个正常用例和 2 个交换分片的损坏用例，覆盖两种格式、3/8/16 个并发 rank、16/24/32 个小张量，以及共享文件、按张量分组、每 rank 多文件和按 stage 分组的布局。

1. 一个 rank 直接调用 `rank_save` 写出串行基线。多个 rank 通过线程屏障同时开始 `rank_save`，写出另一布局的分片文件。
2. 独立解析两套文件，按全局元素下标重建完整张量。每个元素必须恰好出现一次；并行结果的 shape、dtype、全部字节和 CRC 必须与串行基线一致。
3. 执行下表的读取组合。每个 rank 的本地字节必须等于串行基线对应的分片。
4. 用 `rank_load` 把并行文件读到串行基线拓扑的 compute view，再用 `rank_save` 写成单文件布局，然后比较整文件字节，包括 header / metadata。读回、合文件期间，源文件字节必须不变。
5. 故意交换同一 tensor 的两个 rank 的等长 payload，再由一个 rank 读回。测试要求它与串行基线不一致，并打印拼错前后的值。

| 写入方式 | 读取方式 | 比较内容 |
|---|---|---|
| 单 rank 串行写 | 单 rank 读 | 完整张量与原始输入 |
| 多 rank 并发写 | 单 rank 读 | 拼接后的完整张量与串行基线 |
| 单 rank 串行写 | 多 rank 顺序读、并发读 | 每 rank 的本地分片 |
| 多 rank 并发写 | 多 rank 顺序读、并发读 | 每 rank 的本地分片及两种调度的直接对比 |

原分片文件的布局可以不同。完整张量先逐元素、逐字节对比；统一布局后再要求整文件字节相同。日志统一标为 `[CRC+ARANGE][SERIAL_PARALLEL]`，`PARALLEL_ASSEMBLY` 检查拼接，`READ_SCHEDULES` 检查读取调度，最终 `PASS` 汇总完整张量、文件和读取结果。rank 由线程模拟；真实 torch 多进程验证仍由 `test_lawa.py` 执行。

### CRC/arange checkpoint 合并测试的行为

`tests/checkpoint/test_checkpoint_merge_crc.py` 有 14 个数据用例：12 个完整读写合并用例，以及 2 个跨文件损坏用例。完整用例是下表的三种配置 × 两种起始格式 × 两种平均方法。

| pytest 配置名 | 初始保存 rank 数 | 重排、读回和数值合并 rank 数 | 最终合文件、读回 rank 数 | tensor 数 |
|---|---:|---:|---:|---:|
| `source_p0` | 3 | 5 | 2 | 16 |
| `source_p1` | 8 | 6 | 4 | 24 |
| `source_p2` | 16 | 12 | 8 | 32 |

rank 由线程模拟。三个阶段使用不同的 PP/DP/TP 组合或 world size。一个 rank 可以没有某个张量的元素，也可以持有空分片。真实 torch 多进程验证由 `test_lawa.py` 执行。

每个基础张量 `A` 使用 `arange + seed`，数据类型包含 I64、F64、F32、F16。形状包含 5×7、3×4×5、逻辑 reshape 后的 3×7、单元素和空张量；每个张量最多 60 个元素。使用三份 checkpoint：`A`、`A+3`、`A+9`。数值可直接展开查看，也能发现元素次序、字节偏移和张量 ID 错位。

一次完整用例按以下顺序执行：

| 阶段 | 调用与数据去向 | 本阶段检查 |
|---|---|---|
| 1. 保存三份 checkpoint | `rank_save`：初始 compute 分片 → 每 rank 多文件；三份输入交替使用 safetensors / distcp | 每份 checkpoint 的字节、CRC 和覆盖次数正确；确实存在同 rank 多文件、同 tensor 跨文件、同文件多 tensor；源 compute 值不变 |
| 2. 每份输入重排并读回 | `rank_load`：原多文件 → 另一格式的目标 compute view，随后 `rank_save` 写成共享文件；`rank_load`：共享文件 → 第二组 rank | 新文件仍表示同一份完整张量；新的分片轴和 rank 数下，每个本地元素都正确；load 前后文件字节不变 |
| 3. 调用方合并张量 | 测试在第二组 rank 的本地 buffer 上用 float64 累加，再转回原 dtype | 等权平均期望为 `A+4`；权重 1/2/3 的平均期望为 `A+5.5`；整数结果按 dtype 转换规则截断。期望值由全局公式直接生成，与实际读回路径分开 |
| 4. 保存数值合并结果 | `rank_save`：合并后的 compute 分片 → 每 rank 多文件 | 全部输出字节、CRC、覆盖次数正确；再次检查多文件分布 |
| 5. 合并物理文件并读回 | `rank_load`：上一步多文件 → 最后一组 rank 的 compute view，随后 `rank_save` 由这些 rank 协作写一个文件；`rank_load`：单文件 → 最后一组 compute 分片 | 恰好输出一个 payload 文件；数值仍等于阶段 3 的期望；原 checkpoint 和作为合文件输入的目录字节不变 |

例如，第一个张量是从 0 开始的 I64 arange。普通平均的前三个期望值是 `[4, 5, 6]`；加权平均先得到 `[5.5, 6.5, 7.5]`，转回 I64 后为 `[5, 6, 7]`。日志中的 `base_arange_first12` 展示原始输入，`CHECKPOINT_INPUT` 展示各份 checkpoint；`merged_expected_first12` 和 `loaded_rank0_first12` 分别展示合并后的期望值与实际读回值。

这里有两种 merge。**张量 merge** 是阶段 3 的调用方数值平均。**文件 merge** 是阶段 5 的存储布局转换，保持张量值不变：先 `rank_load` 到 compute view，再 `rank_save` 写出（测试里的 `repack_via_compute` 就是这两步），因为设计第 9 节不支持 storage→storage 复制。核心只调用设计中的 `rank_save` / `rank_load`；没有新增 merge API。

CRC 只计算 payload 字节。独立 oracle 同时逐字节比较，并为每个全局元素计数，要求恰好存一次。这能检查丢片、重复写、错 tensor、错 offset 和分片次序错误。仅比较整文件 CRC 会把 header 差异也算进去，因此本测试还会分别检查文件格式、shape、dtype 和数据区域。

损坏用例先正常保存，再交换两个文件中长度相同、内容不同的 payload 区域。文件名、header 和区域长度保持不变。测试要求独立 CRC 检查失败，再执行 `rank_load`，要求读回值检查也失败。此用例显示 `PASSED` 表示两个检测器都抓到了损坏。当前 IO 按 range 搬运字节，测试中的独立 oracle 执行数据校验。

相关日志统一以 `[CRC+ARANGE]` 开头。`[CASE][START]` 给出模拟 rank 数、tensor 数和权重；`[SAVE_CHECKPOINT]`、`[REPACK_CHECKPOINT]`、`[SAVE_MERGED]`、`[CONSOLIDATE_FILES]` 给出文件数、格式和 payload CRC。`[VERIFY][PASS]` 表示 CRC、精确字节和元素覆盖检查通过；`[LOAD_REPACKED][PASS]` / `[LOAD_CONSOLIDATED][PASS]` 表示各 rank 读回值和源文件不变检查通过。`[TENSOR_MEAN][PASS]` 给出数值合并公式。`[CASE][INPUT]` 打印基础 arange，`[CHECKPOINT_INPUT]` 打印每份输入；`[CASE][PASS]` 打印前 12 个合并期望值和 rank 0 实际读回值。`[CORRUPTION][PASS] crc=detected arange=detected` 表示两个检测器都按预期发现了损坏。每条 `PASS` 都在对应断言通过后输出。

### TP / DP / EP / PP 测试的含义

`test_parallel_modes.py` 把 rank 排列为 `(PP, DP, EP, TP)`。这里的 EP 是测试调用方构造的独立 mesh 维度，不修改核心 API，也不修改 sim 里将 EP 折叠到 DP/TP 的模型约定。dense 权重在 DP、EP 上复制，在 TP 上按行或列切分；expert `e` 只放在 `e % EP` 组内，再按 TP 切分；PP 按 `layer % PP` 放置完整张量；optimizer 的扁平底层张量同时按 DP、TP 切分。

| 模式 | 源 `(PP, DP, EP, TP)` | 目标 `(PP, DP, EP, TP)` |
|---|---|---|
| TP | `(1,1,1,3)` | `(1,1,1,2)` |
| DP | `(1,3,1,1)` | `(1,2,1,1)` |
| EP | `(1,1,3,1)` | `(1,1,2,1)` |
| PP | `(3,1,1,1)` | `(2,1,1,1)` |
| TP+DP | `(1,2,1,3)` | `(1,3,1,2)` |
| TP+EP | `(1,1,2,3)` | `(1,1,3,2)` |
| DP+EP | `(1,2,3,1)` | `(1,3,2,1)` |
| PP+TP | `(2,1,1,3)` | `(3,1,1,2)` |
| PP+DP | `(2,3,1,1)` | `(3,2,1,1)` |
| PP+EP | `(2,1,3,1)` | `(3,1,2,1)` |
| DP+EP+TP | `(1,2,2,2)` | `(1,2,2,3)` |
| PP+DP+TP | `(2,2,1,2)` | `(2,3,1,2)` |
| PP+DP+EP | `(2,2,2,1)` | `(3,1,3,1)` |
| PP+EP+TP | `(2,1,2,2)` | `(3,1,2,2)` |
| PP+DP+EP+TP | `(2,2,2,2)` | `(2,1,3,2)` |

每个配置包含 11 个 I64 张量，单张量最多 15 个元素，含 5 个 expert、单元素和空张量。值是 `arange + tensor_order * 1000`，用于区分张量。15 个配置覆盖四个轴的全部非空组合。它们 × 2 种格式 × 每 rank 多文件 / 每 stage 文件，共 60 个正常用例。另有一个矩阵守卫检查这 15 种组合没有遗漏或重复。每例执行并发 save、换拓扑 load、换拓扑后的 load→save 重排、跨格式 load→save 重排，再统一为单 rank 单文件，与直接串行保存的文件逐字节比较，包含 header 和 metadata。每次落盘还独立检查 CRC、原始字节和每元素恰好存一份，检查读源文件不变。

另有 2 个负例故意交换不同文件中的两个 expert payload。要求 CRC 和读回值检查都检出错误，日志标为 `[EXPECTED_MISMATCH]`。正常日志用 `[CRC+ARANGE][PARALLEL_MODES]`，打印拓扑、expert 的 PP/EP 归属、owner ranks、全局元素下标和本地实际值。这些是 checkpoint 分片与搬运测试，rank 由线程模拟；不执行训练、MoE token routing 或梯度通信。

## 本地检查

需要 Python 3.12+。torch 只用于桥和真实多进程测试。

```bash
uv sync --locked --extra torch
uv run --locked ruff format gdtensor gdtensor_conn tests
uv run --locked --extra torch ty check --error-on-warning
uv run --locked --extra torch pyrefly check --min-severity=warn
scripts/review.sh
scripts/precommit.sh
scripts/full_check.sh
uv run --locked python tests/mutation_check.py
```

`pyproject.toml` 声明 Python 3.12 和依赖，`uv.lock` 固定版本，`.venv` 由 uv 创建。numpy / safetensors 是运行依赖，pytest / ruff / ty / pyrefly 是开发依赖。两个类型检查器都使用项目 `.venv`，通过 `tests.support` 包解析测试辅助模块；完整类型检查需要安装 torch extra。

`review.sh` 用小数据逐步打印：12 个 arange 元素、完整 header / CRC、2→3 rank 加载与再存；LAWA 使用两个真实 rank、三个小张量，打印 checkpoint、实际值与期望值。
随后运行加权 checkpoint 合并、串行/并行文件对照、公开 IO 区间与约束检查，以及 PP+DP+EP+TP 的 16→12 rank 测试。文件测试使用线程 rank；真实 torch 进程测试在 `tests/torch/test_lawa.py`。

`precommit.sh` 检查 fmt、lint、编译、导入和 API 合约。`full_check.sh` 还检查 ty（警告视为失败）和 Pyrefly，启用真实 torch 测试并运行全部 pytest。两者显示测试名称和执行阶段。缩进检查覆盖 core、sim 和 tests，代码块最多三层；括号内的换行对齐不计层级。

GitHub Actions 在 push main、PR 和手动触发时运行。Python 3.12 / 3.13 检查格式、lint、编译和全部非 torch 用例；Python 3.12 另跑 9 项行为变异，以及 CPU torch 的类型检查、原生桥和全部 2–32 rank LAWA 用例。`CI gate` 汇总所有任务，任一失败则不通过。配置见 [.github/workflows/ci.yml](.github/workflows/ci.yml)。依赖默认来自 PyPI，CI 使用 `uv sync --locked --extra torch-cpu` 安装官方 CPU wheel；日常 `--extra torch` 保留 PyPI 的默认构建；版本与哈希由 `uv.lock` 固定。`.githooks/pre-commit` 调用快速检查，可用 `git config core.hooksPath .githooks` 启用。

`formal/` 中的 TLA+ / Lean 制品描述抽象模型，不证明 Python 实现。

### torchrun + Gloo CPU 同步

`gdtensor_conn.coord.GlooCoordinator` 使用调用方初始化的默认 process group。`vote()` 对 CPU `int32` 张量执行 `all_reduce(MIN)`，任一 rank 失败则全部返回 `False`；`wait()` 调用 `barrier()`。所有 rank 必须以相同顺序调用这两个方法。torch 仍是可选依赖。

单机两个 rank：

```bash
uv run --locked --extra torch-cpu torchrun --standalone \
  --nproc-per-node=2 --module gdtensor_conn.gloo_torchrun
```

两台主机各运行两个 rank。先在各主机安装同一代码和依赖，再把 `RDZV_ENDPOINT` 设为 node 0 上可达的地址：

```bash
# node 0
export RDZV_ENDPOINT=node0:29500
uv run --locked --extra torch-cpu torchrun \
  --nnodes=2 --node-rank=0 --nproc-per-node=2 \
  --rdzv-backend=c10d --rdzv-endpoint="$RDZV_ENDPOINT" \
  --rdzv-id=gdtensor-gloo-demo --module gdtensor_conn.gloo_torchrun

# node 1：使用相同的 RDZV_ENDPOINT
uv run --locked --extra torch-cpu torchrun \
  --nnodes=2 --node-rank=1 --nproc-per-node=2 \
  --rdzv-backend=c10d --rdzv-endpoint="$RDZV_ENDPOINT" \
  --rdzv-id=gdtensor-gloo-demo --module gdtensor_conn.gloo_torchrun
```

示例检查全票成功、每个 rank 单独失败时的全局失败传播，以及失败后的复用。`tests/torch/test_gloo_coordinator.py` 在同一主机的两个 torchrun agent 上执行四个 CPU rank；这不是物理双机证据。

## 仿真 CLI

```bash
uv run --locked python -m gdtensor_conn.sim --root /tmp/gdtensor-ck \
  --tp 4 --dp 4 --pp 2 --optimizer --layout hf --format safetensors
```

CLI 会重建指定的 `--root` 目录。报告和读写 trace 位于默认的 `<root>_report/`。

## 并行轴演示

`scripts/demo_axes.sh --tmux` 启动 tmux 会话 `gdt`，循环演示：四轴组合守卫、PP×DP×EP×TP checkpoint 的 CRC/arange、跨 EP 的多 checkpoint 合并与 expert 交换检测、16 个真实 torch 进程上的四轴 LAWA 与换拓扑。查看：`tmux attach -t gdt`。
