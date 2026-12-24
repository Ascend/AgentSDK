# Aura 流式数据集（Issue #147）

本实现为 one_step_off 和 verl hybrid 提供按批读取的 JSONL/Parquet 数据源，避免预先生成完整样本索引。默认关闭，非流式配置继续使用原有数据集。

## 实现

- `StreamingReader` 按文件、Parquet row group 或 JSONL 字节位置读取；长度为调度估计，构造和 `len()` 不扫描数据。
- one_step_off 通过流式加载器接入 DispatchActor。MindSpeed 使用 `StreamingTrainDataset`，verl 控制器直接使用 `StreamingPromptDataset`。开启 `data_optimized` 时按组读取。hybrid 通过 `RLStreamingDataset` 复用 verl 的逐条格式化逻辑。
- `batch_group` 保持连续组边界，保留 prompt ID、附加字段和采样次数；rollout 按源批次顺序交付结果。
- 输入、结果队列及未确认批次数均有上限。可选预取只提前读取数据，不提前确认训练进度。
- 数据 checkpoint 保存训练已确认的批次位置、shuffle buffer 和随机数状态，与同一步模型 checkpoint 配套恢复。未训练的预取批次会重放。
- 分发序号用于会话内 HTTP 重试去重；恢复要求整体重启模型与数据链路，不支持单独重启某个队列后继续旧会话。
- 控制进程延迟加载训练后端；推理权重使用有界写入、完整性检查及原子发布，失败向训练侧传播。存储凭据不进入配置日志。

## 边界

文件及 revision 必须保持不变；reader 只有一个游标拥有者，因此 `num_workers=0`。窗口 shuffle 不等于全量随机排列，预分组数据不允许逐行 shuffle。内存上限受 batch、预取、shuffle buffer 和待确认批次数共同影响。

远程读取使用 fsspec 和范围请求，客户端按需取数。HDFS 尚未实测。hybrid 当前仅支持文本，HF Hub streaming 和多模态接入待实现。

one_step_off 在完整的源批次生成后，通过 `FieldMapper.convert_rollout_tokens` 转换在线 rollout 的 token、掩码和位置编号。rollout 保留 prompt 分组和投递序号，经现有训练队列直接交付，训练侧从队列取批。自定义 Agent 可以沿用现有的 Token 轨迹格式。数据恢复继续按训练确认的源文件游标重放。

## 自验摘要

- 在线 rollout 经真实 worker 和训练队列按序交付两批，各完成一次 CPU 更新。[在线用例](../../aura/tests/integration/test_streaming_rollout_worker.py)
- S3 兼容服务完成 20 步 CPU 训练，第 10 步恢复后批次连续。`2c77c5b8` 在真实 OBS 单 row group 上完成 6 步 NPU 更新，HTTP Range 请求返回 206，客户端未落盘完整 Parquet。[远程读取用例](../../aura/tests/integration/test_streaming_remote.py)
- 两张 910B3 在 32 GiB 内存上限下使用约 50 GB 的 Parquet 清单，各训练 32 步且无 OOM。同轮开启 BF16 推理导出、绑定权重去重和分段读缓存，流式与 indexed 峰值分别为 14.66 GiB 和 16.41 GiB，降幅 10.68%。32 批逐步取批延迟全部达标。
- `2c77c5b8` 从第 32 步模型、优化器和数据游标恢复，接续第 33、34 批。上述优化版另行从 NPU 回读第 32 步推理权重，596,049,920 个值全部匹配。双机 A2 仍待实测。

配置和恢复方法见[使用说明](../zh/aura/04_user_guide/05_streaming_dataset.md)。
