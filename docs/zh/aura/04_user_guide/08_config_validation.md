# 全参数校验与配置守卫使用指南

## 简介

配置守卫在启动阶段检查参数取值、模式兼容性和跨配置一致性，提前发现会阻止训练的配置问题，并输出错误位置和修复建议。校验读取 Hydra 合并后的实际配置，不自动修改 YAML。

当前覆盖范围如下；各字段的具体约束见 [Python 接口说明](../05_api_python.md#启动阶段校验约束)。

| 模式或后端 | 校验范围 |
|------------|----------|
| 启动路由 | 核对启动模式、训练后端和所选 YAML 中各训练实例的兼容性；断点续训检查实际选中的配置 |
| VERL One-Step-Off | 通用参数、默认值来源、采样数与步数联动、训练与外部推理并行度、路径和验证集容量 |
| VERL Fully Async | 共用的参数、路径和外部推理检查，以及独立的生产预算、流式消费批次和队列容量规则 |
| VERL Hybrid | 通用 VERL 参数、模式兼容性、默认值提示及分离模式冗余字段提示；数据集与内部并行拓扑由 VERL 原生流程检查 |
| 其他后端 | 启动路由检查；不表示已覆盖该后端的全部训练参数 |

配置检查不替代设备隔离、显存、通信及真实训练验证。

## 运行过程

校验随现有启动流程执行，不需要额外启动服务。

1. **Shell 启动入口**：检查 `base.conf` 导出的模式、后端与所选训练 YAML 是否兼容，再进入服务和 Ray 启动流程。
2. **Python pre-Ray 预检**：在 `ray.init()` 前执行适用规则。发现参数错误时先输出明细及配置的 JSON 报告，再按严格模式决定是否终止。
3. **训练实例初始化**：TrainExecutor 和对应 TaskRunner 分阶段执行适用规则、记录来源并输出报告。直接调用 Fully Async 入口时，也在创建 SampleQueue 和启动 rollout 前预检。
4. **训练循环**：不重复执行配置校验。

规则按实际模式启用。例如，One-Step-Off 要求 `calculate_log_probs`、`use_rollout_log_probs`、`use_remove_padding` 为布尔值 `true`，该固定值要求不套用到 Hybrid 或 Fully Async。Fully Async 的生产轮数可以不同于训练步数，但声明的生产容量必须覆盖消费预算。

## 使用方法

### 步骤 1：配置校验选项

在训练 YAML 的 `verl_conf` 下配置：

```yaml
verl_conf:
  config_validation:
    strict: true
    show_config_summary: true
    show_default_warnings: true
    report_path: /tmp/aura-validation.json
    max_io_workers: 8
    io_timeout: 30.0
```

| 选项 | 作用 |
|------|------|
| `strict` | 默认 `true`，普通参数 ERROR 阻止启动；`false` 保留错误报告并继续。启动路由与模式结构冲突始终阻止启动 |
| `show_config_summary` | 默认 `true`，输出解析后的配置摘要；设为 `false` 不隐藏错误明细 |
| `show_default_warnings` | 默认 `true`，提示继承的 VERL 默认值；设为 `false` 不隐藏其他警告和错误 |
| `report_path` | 默认 `null`，不写 JSON；指定非空路径后导出报告，排障时建议使用本地磁盘路径 |
| `max_io_workers` | 默认 `8`，限制文件检查并发数，须为正整数 |
| `io_timeout` | 默认 `30` 秒，为整批 I/O 检查的等待上限，须为有限正数，包含排队时间 |

布尔选项必须使用 YAML 布尔值，数值选项不接受 bool。`AURA_CONFIG_VALIDATION_STRICT` 环境变量可覆盖 YAML 的 `strict`，接受大小写不敏感的 `1/true/yes/on` 或 `0/false/no/off`。

### 步骤 2：按所选模式启动

沿用 [Hybrid](02_hybrid.md)、[One-Step-Off](03_one_step_off.md) 或 [Fully Async](04_fully_async.md) 的配置和部署步骤，不需要单独运行校验脚本。

```bash
# 执行位置：已按所选模式配置好的节点容器，Aura 仓库目录
# 此命令会按配置启动推理服务或训练
bash scripts/start_rl_with_verl_vllm.sh
```

### 步骤 3：根据报告修复配置

pre-Ray 参数预检发现 ERROR 时，会先输出汇总和逐项明细；配置了 `report_path` 时同时写出完整 JSON。报告包含：

| 字段 | 含义 |
|------|------|
| `rule_id`、`severity` | 规则标识及 ERROR、WARNING、INFO 级别 |
| `path`、`value`、`expected` | 参数路径、当前值和期望约束 |
| `source` | 参数来源，用于区分显式配置、框架默认值等 |
| `message`、`suggestion` | 错误原因及修复建议 |
| `summary`、`config` | 各级别数量及实际配置快照（JSON 报告） |

例如，`verl.trainer.device` 报告 `current='cuda'`、`expected='npu'` 时，应在所选训练 YAML 中修正 `verl_conf.trainer.device`，再重新启动。不要仅修改配置文件名。

pre-Ray 预检成功时不重复输出报告，由后续启动阶段记录。JSON 写入失败会记录路径和原因，仍保留原始参数错误；先修正目录权限或换用可写路径。`report_path=null` 时仍可从日志查看错误明细。

## 默认值提示与 I/O 超时

默认值提示根据参数来源判断：仅对仍继承 VERL 默认值的目标字段输出 WARNING/INFO，显式配置即使等于默认值也不误报。数学和代码任务的温度提示通过 `trainer.project_name`、`trainer.experiment_name` 中独立的 `math`、`code` 关键词识别，大小写不敏感。

I/O 检查超时后，报告保留已完成结果，并为未完成规则记录 `<rule_id>.timeout` ERROR。严格模式阻止启动；非严格模式返回无效报告。已阻塞的系统调用不能在线程内强制终止，`io_timeout` 也不包含日志和 JSON 报告写入时间；遇到存储问题应先检查挂载及服务端连通性。
