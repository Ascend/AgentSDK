# 流式数据集

支持 one_step_off、verl hybrid 按批读取 JSONL/Parquet，默认关闭。设计见 [RFC](../../../rfc/aura-streaming-dataset.md)。

在已有训练环境中安装：

```bash
cd AgentSDK/aura
python -m pip install -e '.[streaming]'
# S3 或 OBS 的 S3 兼容接口：
python -m pip install -e '.[streaming-s3]'
```

## 官方镜像补丁

使用预构建镜像时，在更新 AgentSDK 代码后核对 `/verl` 的版本为
`e9972368aa6a6078eacd7f0678bdfdd0196ce7b5`。本功能使用
`verl-bounded-checkpoint-io.patch` 限制检查点读写缓存，使用
`verl-npu-direct-model-load.patch` 避免加载时保留完整 CPU 模型副本。
`accelerate-cpu-availability.patch` 用于 CPU 控制进程的设备探测。
从本仓构建镜像时，构建脚本会应用这些补丁。在已有官方镜像内执行以下命令：

```bash
cd /path/to/AgentSDK
streaming_source="$PWD"
test "$(git -C /verl rev-parse HEAD)" = e9972368aa6a6078eacd7f0678bdfdd0196ce7b5 || exit 1
for name in verl-bounded-checkpoint-io.patch verl-npu-direct-model-load.patch; do
  patch_file="$streaming_source/aura/third_party/patch/$name"
  if ! git -C /verl apply --reverse --check "$patch_file"; then
    git -C /verl apply --check "$patch_file" && git -C /verl apply "$patch_file" || exit 1
  fi
done
accelerate_site=$(python3 -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("accelerate").origin).parent.parent)')
patch_file="$streaming_source/aura/third_party/patch/accelerate-cpu-availability.patch"
if ! git -C "$accelerate_site" apply --reverse --check "$patch_file"; then
  git -C "$accelerate_site" apply --check "$patch_file" && git -C "$accelerate_site" apply "$patch_file" || exit 1
fi
```

上述命令会检查已经应用的补丁。补丁无法匹配当前依赖版本时，先根据报错核对依赖源码和镜像版本。

## one_step_off

可直接使用 [Qwen3-4B 流式分离配置](../../../../aura/configs/train/verl_train_async_streaming_A3_t16_qwen3_4b_math_fsdp.yaml)，
沿用原有分离配置的模型、服务和训练参数。修改该配置中的模型路径及 Hydra 搜索路径，
并修改新配置中的 `data_files`。输入沿用原 one_step_off 样本的 token 字段，
其中 `labels` 与 `dataset_additional_keys` 对应。
将 `aura/configs/base.conf` 的 `train_config_name` 设置为
`verl_train_async_streaming_A3_t16_qwen3_4b_math_fsdp` 后，使用原启动脚本。

将 `data_loader` 与 `actor_config` 放在同一级，其余训练参数沿用原配置：

```yaml
data_loader:
  streaming: true
  data_files: [/data/train-000.parquet, /data/train-001.parquet]
  chunk_size: 1024
  num_chunks: 10000
  revision: dataset-v1
  checkpoint_dir: /shared/checkpoints/my-run/streaming_data
  max_pending_batches: 32
  shuffle_buffer_size: 0
  prefetch_batches: 1
actor_config:
  num_workers: 0
  no_shuffle: true
  dataset_additional_keys: [labels]
generate_config:
  max_queue_size: 8
```

| 参数名 | 类型 | 说明 | 参数值建议 |
| --- | --- | --- | --- |
| `data_loader.streaming` | 布尔值 | 启用流式数据加载，默认 `false`。 | 使用流式 JSONL 或 Parquet 时设为 `true`。 |
| `data_loader.data_files` | 字符串或字符串列表 | JSONL 或 Parquet 文件路径，按给定顺序读取，支持远程 URI。 | 单个分片可填一个路径。多分片按预处理顺序列出。 |
| `data_loader.manifest` | 字符串 | 可选的预处理清单，读取器从中取得文件顺序和分片数。 | 分片较多时优先使用清单，避免手写长列表。 |
| `data_loader.chunk_size` | 正整数 | Parquet 每次 Arrow 读取的最大行数。未显式设置时取清单值或 1024。训练批次按 `global_batch_size` 或预分组边界组装。 | 从 1024 起测。样本长或 CPU 内存紧张时调小，内存充足时对照取批耗时逐步调大。 |
| `data_loader.num_chunks` | 正整数 | 无清单时按 `num_chunks × chunk_size` 估算行数。省略时用文件数乘以 `chunk_size`，不扫描数据行。 | 分片大小不均时，可用预处理行数除以 `chunk_size` 后向上取整。有清单时由清单提供。 |
| `data_loader.revision` | 字符串 | 数据版本标识，参与恢复校验。 | 使用固定版本号。数据源变更时使用新的版本标识和训练目录。 |
| `data_loader.checkpoint_dir` | 字符串 | 保存与模型训练步对应的数据游标。 | 每个任务使用独立目录。需要恢复时，选择重启后的训练进程可访问的路径。 |
| `data_loader.max_pending_batches` | 正整数 | 已投递、尚未得到训练确认的批次数上限，默认 256。 | 覆盖实际最大的在途批次数。扩大并发前测量峰值内存。 |
| `data_loader.shuffle_buffer_size` | 非负整数 | 普通输入随机打乱时保留的行数，默认 0。 | 普通输入设置 `no_shuffle: false` 时取至少 2。预分组输入使用 0。 |
| `data_loader.prefetch_batches` | 0 到 8 的整数 | 提前读取的数据批次数，默认 0。 | 出现取批等待时先试 1，按内存和取批耗时调整。 |
| `data_loader.max_group_samples` | 正整数 | 预分组模式下单个 `batch_group` 的行数上限，默认 `global_batch_size × n_samples_per_prompt`。 | 按最大的完整预采样组设置。 |
| `data_loader.prompt_key` | 字符串 | 没有 `input_ids` 时读取的文本或聊天消息字段，默认为 `prompt`。 | 原始数据使用其他字段名时填写实际名称。 |
| `actor_config.tokenizer_name_or_path` | 字符串 | 将原始文本或聊天消息转换成 token 的 tokenizer。 | 输入未预先分词时，使用与训练模型一致的 tokenizer。 |
| `actor_config.seq_length` | 正整数 | prompt 截断后的最大 token 数。 | 与训练和生成配置允许的输入长度对齐。 |
| `actor_config.num_workers` | 整数 | 数据加载 worker 数。流式游标由一个进程管理。 | 流式模式固定为 0。 |
| `actor_config.no_shuffle` | 布尔值 | 沿用训练配置的 shuffle 开关。设为 `false` 时需启用窗口 shuffle。 | 顺序读取时用 `true` 和 `shuffle_buffer_size: 0`，预分组输入固定使用这一组合。 |
| `actor_config.dataset_additional_keys` | 字符串列表 | 每条样本都需要提供的附加 token 字段。 | 按训练配置列出，例如 `[labels]`。 |
| `generate_config.max_queue_size` | 正整数 | rollout 队列最多等待的批次数，队列满时阻塞生产端。 | 按生成和训练的速度差设小容量起测，例如 8。 |

`data_optimized: true` 要求每条记录含整数 `batch_group`、`prompt_id` 和 `mini_batch_id`，同组连续排列。已预采样的数据直接按组使用。

对于单训练 rank 的 verl FSDP one_step_off，可在 `verl_conf.extras.inference_export_dtype` 中指定推理端实际使用的 `bfloat16`、`float16` 或 `float32`。浮点权重分块转换，训练模型及优化器检查点继续按原精度保存。仅在未量化的推理端以同一 dtype 加载所有浮点权重时配置。

当 Qwen3 推理端会从输入 embedding 恢复绑定的输出权重时，可以设置 `verl_conf.extras.inference_export_omit_tied_embedding: true`。导出时核对两个权重的参数和存储是否相同。上述两项均为可选配置，适用于直接生成 safetensors 的路径。

### 核对 one_step_off 的训练和推理概率

分离配置使用 `agent_instances[0].executor_kwargs.infer_service_params` 指定采样参数。
对照训练侧重算的 log 概率与 vLLM 返回的 `raw_logprobs` 时，示例采用温度 1、`top_p: 1`、
`extra_body.top_k: -1`，并让训练侧的 `actor_rollout_ref.rollout.temperature` 引用同一温度。
对同一策略版本、同一提示和回复 token，按 `response_mask` 选取有效位置，分别统计平均及最大绝对差。

此示例显式设置 `verl_conf.actor_rollout_ref.rollout.enable_prefix_caching: false`。
使用 `start_rl_with_verl_vllm.sh` 时，推理节点会将该布尔值传给外部 vLLM 服务，避免冷、热缓存
对相同前缀返回不同的分数。独立启动推理服务时，可设置 `ENABLE_PREFIX_CACHING=false`；
推理节点上显式设置的该环境变量优先于训练 YAML。关闭缓存会重新计算重复前缀，吞吐量需在目标负载上测量。

## verl hybrid

使用 [Qwen3-4B 共卡流式配置](../../../../aura/configs/train/verl_train_hybrid_streaming_A3_t16_qwen3_4b_math_fsdp.yaml) 时，
将 `verl_conf.data.train_files` 设为有序的训练分片列表，将 `val_files` 指向验证集，并填写模型路径和 Hydra 搜索路径。
在 `aura/configs/base.conf` 中选择以下配置，然后按原共卡流程启动训练。

```ini
work_mode=hybrid
train_config_name=verl_train_hybrid_streaming_A3_t16_qwen3_4b_math_fsdp
```

已有共卡配置可按下面的示例启用流式读取。

```yaml
verl_conf:
  extras:
    data_loader:
      streaming: true
      chunk_size: 1024
      num_chunks: 10000
      revision: dataset-v1
  data:
    train_files: [/data/train-000.parquet, /data/train-001.parquet]
    dataloader_num_workers: 0
    shuffle: false
  trainer:
    total_training_steps: 20
```

也可直接在 `verl_conf.data` 设置 reader 参数。验证数据沿用原加载方式；当前仅支持文本，不支持多模态 processor 或自定义 dataset 类。

## 远程文件与预处理

`data_files` 可使用远程 URI；`storage_options` 直接传给 fsspec，例如 `endpoint_url` 和服务所需凭据。凭据应通过运行环境注入，不写入提交的配置文件。原生 `obs://`、HDFS 等协议需要安装对应插件和运行环境。

可用以下命令生成新目录中的分片和 manifest，再将 reader 的 `manifest` 指向该清单：

```bash
PYTHONPATH=. python cli/preprocess_streaming.py \
  --input /data/raw.jsonl --output /data/chunks \
  --format parquet --chunk-size 1024 --tokenizer-name-or-path /models/tokenizer
```

## 恢复与限制

checkpoint 保存训练已确认的位置；未训练的预取数据会在恢复后重读。one_step_off 使用与模型 iteration 对应的 `checkpoint_dir/step_N.pt`，hybrid 使用原生 `global_step_N/data.pt`。每个训练任务使用独立目录，恢复时保持文件、revision、tokenizer、分组和批大小配置一致。

verl one_step_off 的流式检查点按完整权重同步周期保存。
`total_train_steps` 必须能被 `async_training.trigger_parameter_sync_step` 整除，
不满足时在训练开始前报错。例如同步周期为 2 时，可训练 20 或 22 步。
恢复时，先发布恢复的 actor 权重并取得推理侧版本确认，再发送首批数据。
分离训练沿用 `async_training.use_trainer_do_validate: false`；
该训练器尚未初始化训练侧验证所需的数据加载器和 rollout manager，显式启用时在初始化 worker 前报错。
共卡验证沿用 hybrid 的验证配置。

输入不足、文件变化、checkpoint 不匹配或传输失败会报错。HTTP 重试在同一进程会话内去重。恢复时需整体重启链路。

流式入口从 JSONL 或 Parquet 读取 prompt。one_step_off 的在线 rollout 每完成一批，`FieldMapper` 将轨迹打包为训练字段，再经现有训练队列交付。自定义 Agent 在 Token 模式下沿用 `prompt_tokens`、`response_tokens`、`response_masks`、`prompt_id` 和 `trajectory_reward` 等轨迹字段。训练直接消费队列中的批次，重启时按源文件游标重放。
