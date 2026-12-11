# one_step_off 支持 Parquet 数据集

关联：AgentSDK issue #143。目标分支：`tech_v26.2.0`。

## 问题与目标

现有 one_step_off 依赖 MindSpeed 的 packed bin/idx 和元数据，用户无法直接复用 veRL 原生 Parquet。目标是在 veRL 分离模式增加原生加载入口，同时保留旧格式及普通/optimized 分组调度；hybrid 继续只支持 Parquet。

## 方案

```text
data_loader.format
  ├─ parquet → veRL create_rl_dataset / RLHFDataset → collate_fn → 字段适配
  ├─ bin_idx → 现有 bin/idx reader / loader → 兼容接口
  └─ auto    → 优先 Parquet，数据输入非法时才尝试 bin/idx
                                                    ↓
                           分组调度 → 单次 N 展开 → DataManager → RolloutWorker
```

`auto` 同时检查训练和已配置的验证文件；Parquet 有效时提示优先使用，非法时记录原因并尝试 `train_data_path`，均非法则报错。显式模式不回退。OOM、通信与其他运行故障不能触发换数据集。one_step_off 与 fully_async 共用此格式选择及加载入口；fully_async 保留普通数据路径，dummy_train 保持原加载入口。

复用 veRL 原生数据集、过滤规则及 `collate_fn`。原始消息与非张量 metadata 随行传递；`reward_model.ground_truth` 映射为兼容 `labels`，最终进入 `additional_keys_dict["ground_truth"]`，避免字符串被误当 token 解码。labels 与原生答案同时存在时必须一致。公共张量转换接口保持原契约，只在 prompt 传输入口处理非张量字段。

`global_batch_size` 按原始 prompt 数计数，N 条轨迹只展开一次。`batch_group` 保留逻辑边界，命名空间区分多个发送批中的局部 mini_batch_id；Parquet 完整逻辑组按调度批切分并同步切片所有字段，短尾批按明确策略丢弃或拒绝。旧 bin/idx optimized 保留整组迭代；旧格式两条路径保留 `consumed_train_samples // global_batch_size` 的恢复偏移，不整除时警告并向下取整，不套用 Parquet 的严格调度契约。

初始化时缓存模板 token 和行数据，缓存指纹包含数据、tokenizer、模板及长度配置；稳态仍执行原生 collate 和字段适配。初始化成本单独记录。原生长度过滤中的运行故障需要重新抛出，不能误当无效样本丢弃。

预处理 CLI 新增 `output_format=parquet`，在 MindSpeed 和 tokenizer 初始化前分流；支持原生 schema 直写、普通问答映射、附加列保留、分片回读及拒绝覆盖。默认仍为 bin_idx。

## 边界与兼容性

- 当前适配文本数据。math agent 保留原 question 工作流；不宣称任意多轮、system 消息或多模态执行与 hybrid 完全等价。
- Parquet checkpoint 续训尚未实现；实际选中 Parquet 且请求恢复时明确报错，不增加未验证的游标格式。旧格式不受该恢复拒绝逻辑影响。
- `data_optimized` 是仓库已有的数据路径，本次保证其与新格式兼容，不新增模型优化算法。
- 使用方法、参数和示例统一维护在 [one_step_off 使用指南](../../../zh/aura/04_user_guide/03_one_step_off.md)。

## 验证与已有自验摘要

验证格式优先级、输入非法回退、显式模式、附加字段、N 次展开、分组边界、缓存失效及旧格式兼容。双节点训练另外检查步数、有限正梯度、八个推理 rank 的同版本权重加载及缓存清理、最终模型和优化器分片存在且非空。

已完成验收候选以 Qwen3-8B + MATH 在两节点各 8 卡 A2 上运行：Parquet 普通/optimized 各 10 步，bin/idx 普通/optimized 各 4 步，均通过独立严格检查。该结论不证明与官方 32 卡部署的吞吐或扩展性能等价，也不包含 checkpoint 张量回读或续训一致性验证。

| 稳态单 batch 加载 | bin/idx 平均延迟 | Parquet 平均延迟 | Parquet/bin_idx |
|---|---:|---:|---:|
| 普通 | 4.758691 ms | 2.923933 ms | 0.6144 |
| optimized | 5.107013 ms | 2.959645 ms | 0.5795 |

同 payload、同批量，每种模式 5 对轮次，每轮 100 个正式 batch；均值比值及配对置信区间上界均小于 1.10。此结果不包含初始化、冷启动和端到端训练吞吐。

上述训练和性能数据记录已完成验收候选的结果。该候选的真实数据通路 21 项、预处理 20 项测试通过，覆盖格式选择、labels 传递、普通/optimized 分组调度与旧格式兼容；运行配置和原始日志按各验收 case 保存。

数据集由用户自行准备，仓库不附带数据文件。示例 YAML 沿用原 A3 16 卡训练模板，需要按实际资源与路径配置，不是上述 A2 训练日志的原始配置。以上已完成自验不包含本次新增的 fully_async Parquet 路径。

## 使用配置

veRL 分离模式现在可以直接读取原生 Parquet，数据读取、样本筛选及原始消息解释复用固定版本 veRL 的 `create_rl_dataset` / `RLHFDataset`，拼批复用其 `collate_fn`。已有 bin/idx 入口仍可使用。

### 可直接修改的示例

仓库提供 [Parquet 训练 YAML](../../../../aura/configs/train/verl_train_async_A3_t16_qwen3_8b_math_fsdp_parquet.yaml)。数据集由用户自行准备，可直接使用符合 veRL 原生格式的 MATH train/test Parquet；仓库不附带数据文件。

使用示例时，将 `base.conf` 的 `train_config_name` 设置为 `verl_train_async_A3_t16_qwen3_8b_math_fsdp_parquet`，再修改 YAML 中的配置搜索路径、模型路径和两份 Parquet 的绝对路径。该 YAML 沿用原模板的训练 16 卡、推理 16 卡部署参数，`total_train_steps=10`、`format=parquet`；资源不同时按本指南调整训练与推理并行度。正式验收应将数据路径替换为完整的 MATH train/test。

如需将自己的原生消息 JSONL 转为 Parquet，可从 `AgentSDK/aura` 运行以下命令。对 test 切分另执行一次，将输入和输出中的 train 改为 test；输出目录必须尚不存在。

```bash
python cli/preprocess_data.py gsm8k \
  +output_format=parquet \
  input=/data/math/train.jsonl \
  output_prefix=/data/parquet-example/train \
  hydra.job.chdir=false
```

### 配置

```yaml
verl_conf:
  data:
    train_files: /data/MATH/train.parquet
    val_files: /data/MATH/test.parquet  # 可省略；配置后必须有效
    train_batch_size: 16
    max_prompt_length: 4096
    filter_overlong_prompts: true
    return_raw_chat: true
    apply_chat_template_kwargs: {}
  extras:
    consumed_train_samples: 0
    data_loader:
      format: auto                  # auto | parquet | bin_idx
      train_data_path: /data/legacy/rl
      global_batch_size: ${verl_conf.data.train_batch_size}
      train_iters: ${verl_conf.total_train_steps}
      num_workers: 1
      seed: 0
      no_shuffle: false
      drop_last: true
      data_optimized: false
      dataset_additional_keys: [labels]
```

`auto` 优先使用 `data.train_files` 与 `data.val_files`。训练或已配置的验证文件非法时，整套 Parquet 候选失败，才尝试 `train_data_path`；日志记录原因。两套来源都非法时启动失败。显式 `parquet` 或 `bin_idx` 仅检查对应来源，不回退。OOM、通信异常、程序运行故障不触发数据切换。

原生 Parquet 正向验证应显式设置 `format: parquet`，避免把回退成功当成新格式成功。`hybrid` 只接受 `auto/parquet` 和合法 Parquet 文件，不使用 bin/idx 回退。

`one_step_off` 与 `fully_async` 共用上述格式选择和 Parquet 加载入口，均支持 `auto/parquet/bin_idx`、附加字段及分组调度。使用 `fully_async` 时仍需配置该模式原有的 `async_training` 参数。

训练与 rollout 共用 `extras.data_loader.data_optimized`。旧配置只有 `rollout_config.data_optimized` 时仍可读取；启动时同步为一个值，避免两端采取不同的数据路径。该开关在 `one_step_off` 生效；`fully_async` 使用普通数据路径加载所选格式，`dummy_train` 保留原有普通加载入口，启动时对两端统一关闭该开关并记录提示。

### 字段与任务边界

- `prompt`（或配置的 `prompt_key`）为消息列表，每条有文本 `role` 和 `content`。分离适配当前只支持文本消息，拒绝不支持的多模态内容。
- `reward_model.ground_truth` 映射到兼容字段 `labels`，以原始类型和内容传到奖励输入 `ground_truth`。同时存在 `labels` 时必须一致。旧 bin/idx 的标签继续按 token 序列解码。
- `extra_info`、原始 `raw_prompt`、稳定 `sample_uid` 及配置的附加字段随样本保留。`extra_info` 和 `reward_model` 必须为字典或 null；原始行在 veRL 使用 metadata 前校验，非法类型作为数据输入错误处理。字符串、字典和其他原生元数据不参与张量 padding。
- 固定 veRL 的 `raw_prompt` 是消息列表，**不是 token ID**。适配器使用同一 tokenizer/template 参数生成分离路径的 prompt token。

当前 math agent 仍沿用已有的 `question` 工作流：每条任务取最后一个 user 消息作为问题；完整 `raw_prompt` 通过 `AgentTask.extra_args` 保留。此变更不重写 agent 的消息构造算法，因此不宣称任意多轮或带 system 消息的数据在端到端执行时与 hybrid agent 完全等价。

### 分组、尾批与恢复

`global_batch_size` 始终以原始 prompt 计数；每题 N 条回答只在 rollout 入口展开一次。普通和 optimized 共用展开、padding 与元数据传输逻辑。

原生 Parquet 没有分组字段时按采样顺序构造逻辑组；有 `batch_group` 时保留连续边界并按组打乱。发送迭代器按组内原顺序切成 `global_batch_size` 大小的调度子批，所有字段同步切片，保留原 `batch_group` 和 `mini_batch_id`；本地 mini 批可小于训练批，也可跨调度子批，不能把 mini 数当训练步数。整组不被逐行打乱，不同组不会拼成一个训练批。组大小不是完整训练批的倍数时提前拒绝。同一组分散到多个不连续片段也会报错。这里的逻辑组与 Parquet row group 无关。

Parquet 的 `train_iters` 以调度子批计数，`consumed_train_samples` 以原始 prompt 数计数且必须落在完整调度批边界；同一原始行跨 epoch 再次出现时增加确定性的采样 occurrence，避免混合 rollout 把两次采样的回答合成同一 GRPO 组。N 条回答仍共享此次采样身份，原始行身份保留在 metadata 中。

旧 bin/idx optimized 仍一次迭代返回完整逻辑组，不套用 Parquet 的分组整除校验或切片策略。旧格式的普通与 optimized 加载器均保留 `consumed_train_samples // global_batch_size` 的恢复偏移，分别跳过完整 batch 或逻辑组；计数不整除时记录警告并向下取整，负数和非整数则明确报错。

Parquet 分离训练使用完整 batch。默认 `drop_last: true` 丢弃自然尾批；若设置为 false 且存在短尾批，训练工厂提前拒绝，避免现有固定批量调度在尾部等待。底层 sampler/collator 保留短批实际计数，供支持变长批量的消费者使用。

Parquet 路径目前仅支持新训练：`resume_mode=disable`，或 `auto` 且未发现 checkpoint。实际选择 Parquet 后若请求恢复，会明确报错，不自动换数据集。bin/idx 的既有 checkpoint 行为保持不变。本功能不新增 checkpoint 游标文件，也不声明已支持 Parquet 断点续训。

### 缓存与验证

初始化时批量应用聊天模板并分词，通过 Hugging Face Dataset 的 Arrow 缓存保存结果；缓存键包含数据指纹、tokenizer、模板、长度、截断和模板参数。建立行缓存时，在同一次遍历中先校验 Arrow 原始行，再读取并校验 veRL 行，避免仅为校验而重复调用原生数据集的逐行读取。缓存构建与行缓存初始化时间均记录在日志中，不能从性能报告中隐去。

启用原生超长过滤时，初始化使用当前进程执行过滤（复制配置中的 `filter_overlong_prompts_workers: null`，对应 `num_proc=None`），并在 tokenizer/processor 边界记录运行错误。固定 datasets 版本即使设置一个 worker 也会创建子进程，因此不能用 `1` 代替 `null`。固定 veRL 会在过滤函数内部捕获异常；守卫确保任一行的 OOM、RuntimeError 或 ENOMEM 仍以原异常终止启动，不会被当作超长样本静默丢弃或触发 auto 回退。合法超长样本仍按 veRL 原规则过滤。该设置仅作用于复制的初始化配置，不修改用户配置；构造结束后恢复真实 tokenizer/processor，守卫不进入行缓存或稳态批次处理。初始化并行度和耗时可能变化，须单独记录。

稳态每批仍执行真实 veRL `collate_fn`、字段适配和必要的 Tensor 包装。模板、分词器或语义配置变化会使缓存失效。用户始终填写原生 Parquet 路径，无需预先转换为缓存文件。

CPU 组件测试使用真实 veRL、Arrow、TensorDict、InferDataManager，以及官方 bin/idx writer/reader：

```bash
PYTHONPATH=aura:$PYTHONPATH python -m unittest discover \
  -s aura/tests/aura/trainer/train_adapter/verl/data -p test_parquet_pipeline.py -v
```

测试覆盖格式选择、非法回退、显式模式、原生标签和 metadata、N 次展开、组边界、已消费样本跳过与 checkpoint 恢复限制、缓存失效及 bin/idx 普通/optimized 回归。运行依赖缺失时集成测试会标记 skipped；skipped 不能作为验收通过。

双节点训练和加载性能须另行实测。比较前逐条确认两种格式的样本、prompt token、标签、过滤边界和顺序一致；旧 bin/idx 的预处理模板可能与原生 Parquet 不同。首批初始化、缓存复用、稳态完整 batch 分开报告，不能以缓存预构建隐藏初始化成本。

## 制作 Parquet 数据（可选）

`aura/cli/preprocess_data.py` 支持 `output_format=parquet|bin_idx`。缺省仍使用原有 `bin_idx` 处理流程、handler 和文件名。Parquet 分支在 MindSpeed 配置校验和 tokenizer 初始化之前执行，不需要下载模型，也不把文本先编码再解码。

训练已经使用原生 Parquet 时，不必运行本工具。下面的功能只负责制作数据，不代表 one_step_off 训练、旧格式回归或性能验收已经通过。

### 输入、输出和字段

- `input` 接受本地 `.json`（记录数组）、`.jsonl`、`.parquet` 文件，也接受文件列表、glob 或目录。文件列表保持给定顺序；glob 和目录按文件名排序，目录只读取当前层支持的文件。重复文件和空数据会报错。
- **每次只处理一个逻辑数据集切分。** 分别为 train、test 执行命令，不要把包含 train/test 的共同目录作为一次输入；工具不会自动划分训练和验证集。
- Parquet 模式的 `output_prefix` 表示一个尚不存在的输出目录。目录内生成 `part-00000-of-00001.parquet` 等分片，以及 `_manifest.json`（行数、来源文件、各分片大小和 SHA256）。已有目录或文件会报错，不覆盖。
- `n_subs` 默认为 1，指定连续、非空分片的数量；不可大于总样本数。所有分片使用相同 schema，保持输入顺序，不走旧 idx 合并流程。
- 原生 `prompt`（消息列表）、`reward_model`、`extra_info`、`data_source` 及附加列会保留。原生 Parquet 无需字段转换时，保留 Arrow 类型和 schema metadata。
- 普通问答使用 `map_keys.prompt` 指定问题列、`map_keys.response` 指定答案列。问题字符串变为一条 user 消息；已有消息列表保留角色、内容和附加属性。答案必须是字符串，写入 `reward_model={style: rule, ground_truth: 答案}`，空答案字符串也保留。源问题列、答案列及其他附加列保留。
- 缺少 `extra_info` 时生成全局顺序 `index`；缺少 `data_source` 时使用配置的 `data_source`，默认 `custom`。已提供的对应字段会校验且保留。
- 不自动新增 `labels`。如果输入已经含有 `labels`，必须与 `reward_model.ground_truth` 相同，否则报错。Parquet 消费端负责原生答案到兼容字段的适配。
- `map_keys` 支持 `prompt` 和 `response`；兼容旧 gsm8k 配置的空 `query`。非空 `query` 等其他映射明确报错，避免静默丢失问题上下文；请先在输入中构建完整消息列表。`merge_group_keys` 仅支持 bin_idx。

工具需要 `pyarrow`；CLI 使用仓库现有的 Hydra。当前实现按文件读取并在内存中统一 Arrow schema，适用于 MATH 等能容纳于主机内存的数据；`n_subs` 控制输出分片数量，不降低输入处理的峰值内存。

### 普通问答示例

以下命令从 `AgentSDK/aura` 目录运行，沿用已有 `gsm8k.yaml` 中 question/labels 的字段映射。配置文件原本没有的新字段需要 Hydra 的 `+` 前缀：

```bash
python cli/preprocess_data.py gsm8k \
  +output_format=parquet \
  input=/data/math/jsonl/train/train.jsonl \
  output_prefix=/data/math/parquet/train \
  +data_source=math +n_subs=2 \
  hydra.job.chdir=false
```

处理验证集时另一次指定 test 输入及不同输出目录。普通问答也可用已有消息列，例如：

```bash
python cli/preprocess_data.py gsm8k \
  +output_format=parquet \
  input=/data/chat/train.jsonl \
  output_prefix=/data/chat/parquet/train \
  'map_keys={prompt:messages,response:answer,query:""}' \
  hydra.job.chdir=false
```

### 原生 Parquet 示例

原生字段优先于配置中的旧问答映射，因此沿用 gsm8k 配置时无需更改其映射：

```bash
python cli/preprocess_data.py gsm8k \
  +output_format=parquet \
  input=/data/MATH/train.parquet \
  output_prefix=/data/MATH/native-shards/train \
  +n_subs=4 hydra.job.chdir=false
```

训练配置直接列出生成的 `.parquet` 文件，例如 `train_files: [/data/math/parquet/train/part-00000-of-00002.parquet, /data/math/parquet/train/part-00001-of-00002.parquet]`。验证集填写其独立分片列表。不要把 `_manifest.json` 作为数据文件。

所有分片在同级暂存目录写完后，逐片使用 PyArrow 回读比较值、schema 和 metadata，再一次重命名发布完整目录。可预期异常会清理本次暂存目录；进程被强行终止时可能留下隐藏暂存目录或 `.输出目录名.parquet.lock`，确认无运行中的写入者后才能人工清理。未发布目录不得用于训练。

### 验证

从仓库根目录运行 CPU 单元测试：

```bash
python -m unittest discover -s aura/tests/aura/trainer/train_adapter/verl/data -p 'test_parquet_preprocess.py' -v
```

在已安装项目所用 veRL、transformers 和 OmegaConf 的环境运行实际 `RLHFDataset` / `collate_fn` 往返测试，无需联网下载 tokenizer：

```bash
AURA_TEST_VERL=1 python -m unittest discover -s aura/tests/aura/trainer/train_adapter/verl/data -p 'test_parquet_preprocess.py' -v
```

未设置 `AURA_TEST_VERL=1` 时该集成测试明确跳过；不能将跳过记为已验证 veRL 兼容。bin/idx 的单元测试核对默认分派、tokenizer/handler 调用契约与合并入口，实际二进制数据回归仍需在完整 MindSpeed 依赖环境执行。
