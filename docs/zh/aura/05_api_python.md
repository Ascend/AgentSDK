# Python接口说明

> 注意：Agent SDK可通过Python接口进行应用开发，从代码调用角度上来说所有Python侧接口都可以被调用。本章节仅列出业务提供的对外接口，其余未进行说明的接口用户请勿直接调用。

Agent SDK 是一个 Agent 训推调框架，支持对接任意 Agent 引擎、训练引擎、推理引擎。本文档介绍框架对外暴露的核心接口。

---

## 一、核心基类

核心基类是用户必须继承并实现的抽象类，用于自定义 Agent、环境、工具等核心组件。

### 1.1 BaseAgent - Agent 抽象基类

**功能描述**

Agent 抽象基类，负责与模型交互、维护对话状态、解析模型响应、记录轨迹。用户需要继承此类实现自定义 Agent。

**类定义**

```python
class BaseAgent(ABC):
    @property
    def chat_completions(self) -> list[dict[str, str]]: ...

    @property
    def trajectory(self) -> "Trajectory": ...

    @abstractmethod
    def update_from_env(self, observation: Any, reward: float, done: bool, info: dict, **kwargs): ...

    @abstractmethod
    def update_from_model(self, response: str, **kwargs) -> "Action": ...

    @abstractmethod
    def reset(self): ...

    def get_current_state(self) -> "Step | None": ...
```

**抽象方法说明**

| 方法名                 | 说明                            |
|---------------------|-------------------------------|
| `update_from_env`   | 从环境接收观测、奖励、终止信号，更新 Agent 内部状态 |
| `update_from_model` | 从模型接收响应，解析并返回动作               |
| `reset`             | 重置 Agent 状态，开始新的轨迹            |

**文件位置**: `aura/runner/agent_engine_wrapper/base/agent/base_agent.py`

---

### 1.2 BaseEnv - 环境抽象基类

**功能描述**

环境抽象基类，负责工具执行、奖励计算、状态管理。用户需要继承此类实现自定义环境。

**类定义**

```python
class BaseEnv(ABC):
    @abstractmethod
    def reset(self) -> tuple[dict, dict]: ...

    @abstractmethod
    def step(self, action: Any) -> tuple[Any, float, bool, dict]: ...

    def close(self): ...

    @staticmethod
    @abstractmethod
    def from_dict(info: dict) -> "BaseEnv": ...

    @staticmethod
    def is_multithread_safe() -> bool: ...
```

**抽象方法说明**

| 方法名         | 说明                           |
|-------------|------------------------------|
| `reset`     | 重置环境，返回初始观测和附加信息             |
| `step`      | 执行动作，返回 (观测, 奖励, 是否终止, 附加信息) |
| `from_dict` | 从配置字典创建环境实例                  |

**文件位置**: `aura/runner/agent_engine_wrapper/base/environment/base_env.py`

---

### 1.3 BaseEngineWrapper - 引擎包装器基类

**功能描述**

引擎包装器抽象基类，提供统一的 Agent 引擎适配接口。用户可继承此类对接不同的 Agent 引擎。

**类定义**

```python
class BaseEngineWrapper(ABC):
    @abstractmethod
    async def generate_trajectory(self, task: AgentTask, stream_queue=None, *args, **kwargs) -> "Trajectory": ...
```

**参数说明（构造函数参数）**

| 参数名                 | 类型     | 说明                  |
|---------------------|--------|---------------------|
| agent_name          | str    | Agent 场景名称          |
| tokenizer           | object | 文本分词器对象             |
| sampling_params     | dict   | 模型推理时的采样参数          |
| max_prompt_length   | int    | 输入提示的最大长度，默认 128k   |
| max_response_length | int    | 输出响应的最大长度，默认 8k     |
| n_parallel_agents   | int    | 并行执行的 Agent 数量，默认 8 |
| max_steps           | int    | Agent 执行的最大步骤数，默认 5 |

**文件位置**: `aura/runner/agent_engine_wrapper/base_engine_wrapper.py`

---

## 二、注册表接口

注册表接口用于注册自定义的Agent。

### 2.1 AGENTS_MAPPING - Agent 配置映射

**功能描述**

Agent 配置映射，存储已注册的 Agent 配置信息。

**数据结构**

```python
AGENTS_MAPPING = [
    {
        "name": "my_agent",
        ...
    }
]


def get_agent_by_name(name: str) -> Optional[dict]:
    for agent_config in AGENTS_MAPPING:
        if name == agent_config.get("name", ""):
            return agent_config

    return None
```

**配置项说明**：

| 字段                             | 类型       | 说明                                 |
|--------------------------------|----------|------------------------------------|
| `name`                         | str      | Agent 名称，配置文件中通过 `agent_name` 引用   |
| `env_class`                    | class    | 环境类，必须继承自 `BaseEnv`                |
| `env_args`                     | dict     | 环境初始化参数，传递给 `env_class` 构造函数       |
| `agent_class`                  | class    | Agent 类，必须继承自 `BaseAgent`          |
| `agent_args`                   | dict     | Agent 初始化参数，传递给 `agent_class` 构造函数 |
| `compute_trajectory_reward_fn` | callable | 轨迹奖励计算函数，用于计算最终奖励                  |

**使用方式**：

在配置文件中通过 `agent_name` 引用已注册的 Agent：

```yaml
agent_instances:
  - name: MY-AGENT
    executor_kwargs:
      agent_engine: rllm
      agent_engine_kwargs:
        agent_name: my_agent    # 引用注册的 Agent 名称
```

**文件位置**: `agents/agents_mapping.py`

---

## 三、数据类

数据类定义了 Agent 运行过程中的核心数据结构。

### 3.1 Step - 单步数据

**功能描述**

记录 Agent 运行的单步信息，包含对话上下文、动作、观测、奖励等。

**类定义**

```python
@dataclass
class Step:
    chat_completions: list[dict[str, str]] = field(default_factory=list)
    thought: str = ""
    action: Any = None
    observation: Any = None
    model_response: str = ""
    info: dict = field(default_factory=dict)
    reward: float = 0.0
    done: bool = False
    mc_return: float = 0.0
    step_id: int = 0
```

**参数说明**

| 参数名              | 类型                   | 说明                                                |
|------------------|----------------------|---------------------------------------------------|
| chat_completions | list[dict[str, str]] | 推理所有的完整对话上下文（含历史轮次），用于构造模型输入                      |
| thought          | str                  | 模型回复中 `<think>` 标签内的内容，表示模型在本步骤的内部推理              |
| action           | Any                  | 模型回复中 `<tool call>` 标签内的内容，表示模型决定执行的动作（如工具调用）     |
| observation      | Any                  | 本步骤接收到的外部观测：第 0 轮为用户原始提问，后续轮次为上一轮动作的执行结果（如工具返回）   |
| model_response   | str                  | 大模型生成的完整回复内容（即 `'role': 'assistant'` 的 `content`） |
| info             | dict                 | 附加信息字典，默认为空，可用于记录工具 ID、耗时等元数据                     |
| reward           | float                | 本步骤获得的即时奖励，默认为 `0.0`，反映当前动作的质量                    |
| done             | bool                 | 是否在本步骤终止轨迹，默认为 `False`，标识任务是否完成                   |
| mc_return        | float                | 从本步骤开始的 Monte Carlo 回报，默认为 `0.0`，用于策略梯度训练         |
| step_id          | int                  | 步骤编号                                              |

**文件位置**: `aura/runner/agent_engine_wrapper/base/agent/base_agent.py`

---

### 3.2 Trajectory - 轨迹数据

**功能描述**

记录 Agent 运行的完整轨迹信息，包含所有步骤和整体奖励。

**类定义**

```python
@dataclass
class Trajectory:
    task: Any = None
    steps: list[Step] = field(default_factory=list)
    reward: float = 0.0
    toolcall_reward: float = 0.0
    res_reward: float = 0.0
    prompt_id: int = 0
    data_id: str = None
    training_id: str = None
    epoch_id: int = 0
    iteration_id: int = 0
    sample_id: int = 0
    trajectory_id: int = 0
    application_id: str = ""
    termination_reason: str = "unknown"
```

**参数说明**

| 参数名                | 类型         | 说明     |
|--------------------|------------|--------|
| task               | Any        | 原始任务输入 |
| steps              | list[Step] | 所有步骤列表 |
| reward             | float      | 轨迹总奖励  |
| toolcall_reward    | float      | 工具调用奖励 |
| res_reward         | float      | 最终结果奖励 |
| termination_reason | str        | 终止原因   |

**文件位置**: `aura/runner/agent_engine_wrapper/base/agent/base_agent.py`

---

### 3.3 Action - 动作数据

**功能描述**

记录 Agent 决定的动作信息。

**类定义**

```python
@dataclass
class Action:
    action: Any = None
```

**文件位置**: `aura/runner/agent_engine_wrapper/base/agent/base_agent.py`

---

### 3.4 AgentTask - 任务数据

**功能描述**

定义 Agent 任务的数据结构。

**类定义**

```python
class AgentTask(BaseModel):
    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    sample_id: int
    iteration: int
    agent_name: str
    problem: str
    ground_truth: str = ""
    prompt_id: int = 0
    content: str = ""
    extra_args: dict[str, Any] = None
```

**参数说明**

| 参数名          | 类型   | 说明       |
|--------------|------|----------|
| task_id      | str  | 任务唯一标识   |
| sample_id    | int  | 样本编号     |
| iteration    | int  | 迭代次数     |
| agent_name   | str  | Agent 名称 |
| problem      | str  | 问题描述     |
| ground_truth | str  | 正确答案     |
| content      | str  | 额外内容     |
| extra_args   | dict | 额外参数     |

**文件位置**: `aura/runner/agent_engine_wrapper/base_engine_wrapper.py`

---

## 四、配置文件

### 服务启动说明

**命令格式**

```bash
bash scripts/start_rl_with_verl_vllm.sh
```

程序通过脚本 `start_rl_with_verl_vllm.sh` 启动，真实的 Python 入口为 `aura/start.py`，脚本内部通过以下指令执行：

```bash
python aura/start.py --config-name=${CONFIG_NAME} 2>&1 | tee ${LOG_PATH}/train_unit_${timestamp}.log
```

> 注意：运行 `start.py` 前，需先执行相关脚本以准备前置组件（如环境初始化、依赖服务启动等），确保运行环境就绪后再启动训练任务。

**hosts.conf 文件设置说明**

服务启动需要设置hosts.conf，该文件位于aura/configs目录下，用于设置单机或者双机部署，单机部署共卡模式，双机部署分离模式，具体示例详情可见“[修改hosts.conf](./03_quick_start.md#修改hostsconf)”。

**参数说明**

| 参数名                | 说明                           |
|--------------------|------------------------------|
| host               | 节点IP                         |
| index              | 当前节点的索引值。从0开始计数，用于区分不同节点     |
| train_master_index | 训练任务的主节点索引。为1时该节点启动训练任务      |
| infer_master_index | 推理任务的主节点索引。默认为0，为1时该节点启动推理任务 |

1. 单机部署共卡模式，单机设置单个节点，设置train_master_index和infer_master_index均为1。

2. 双机部署分离模式，双机设置两个节点，只需设置train_master_index分别为0和1，其中设置train_master_index为0是推理节点，设置为1是训练节点。

**base.conf 文件设置说明**

服务启动需要设置base.conf文件，该文件位于aura/configs目录下，用于设置工作模式与启动的配置文件，详情可见“[修改base.conf](./03_quick_start.md#修改baseconf)”。

**参数说明**

| 参数名               | 说明                                                                 |
|-------------------|--------------------------------------------------------------------|
| work_mode | hybrid（共卡）、one_step_off（一步延迟分离）、fully_async（全异步分离）；必须与所选训练YAML中各实例的work_mode匹配 |
| train_config_name | 训练yaml配置文件名                                                        |
| infer_config_name | 推理yaml配置文件名。共卡模式该配置不生效                                             |
| monitor_cmd       | 启动脚本名。需要监控的启动脚本，用于区分训练后端（verl和msrl）                                |
| max_retries       | 断点续训重试次数。默认为100次                                                   |
| clean_old_ckpt    | 第一次启动是否需要清空ckpt文件夹。0为不清理，1为需要清理                                    |

---

### 主配置文件参数

训练主配置文件采用YAML格式，主要包含以下几个部分：

1. **agentic_ai**: 全局配置，包括运行模式、日志级别等
2. **serve_conf**: 服务化部署配置（SERVE模式）
3. **direct_conf**: 直连模式配置（DIRECT模式）
4. **verl_conf**: 训练配置参数（verl后端）
5. **train_instances**: 训练任务实例配置
6. **agent_instances**: Agent服务实例配置
7. **infer_instances**: 推理服务实例配置

> 在分离模式（`one_step_off`）下，推理服务由独立的推理配置文件（`vllm_infer_*.yaml`
> ）驱动部署，详见 [推理服务配置参数](#推理服务配置参数)。主配置文件中的 `infer_instances` 仅用于服务发现与参数引用。

#### agentic_ai 配置

| 参数名       | 类型  | 说明     | 约束                                    |
|-----------|-----|--------|---------------------------------------|
| mode      | str | 运行模式选择 | 可选值为"serve"（服务化部署）或"direct"（直连模式）     |
| log_level | str | 日志级别   | 可选值为"DEBUG"、"INFO"、"WARNING"、"ERROR"等 |
| log_dir   | str | 日志目录路径 | 路径必须存在且具有写入权限                         |

#### serve_conf配置（SERVE模式）

| 参数名  | 类型  | 说明     | 约束                |
|------|-----|--------|-------------------|
| host | str | 服务监听地址 | 默认值为"0.0.0.0"     |
| port | int | 服务监听端口 | 应为有效的端口号，默认值为8030 |

#### direct_conf 配置（DIRECT模式）

| 参数名         | 类型   | 说明      | 约束                                |
|-------------|------|---------|-----------------------------------|
| entrypoints | list | 任务入口点列表 | 包含job_type、job_name、job_kwargs等字段 |

---

### 推理服务配置参数

分离模式（`one_step_off`）下，推理服务由独立的推理配置文件（`vllm_infer_*.yaml`
）驱动部署。配置文件示例参考 [configs/infer](../../../aura/configs/infer) 目录。使用前请根据实际环境修改以下配置项：

| 配置项                | 说明       |
|--------------------|----------|
| `infer_model_path` | 推理模型权重路径 |

#### 基础配置

| 参数名                    | 类型   | 说明       | 约束                                                                    |
|------------------------|------|----------|-----------------------------------------------------------------------|
| vllm_version           | str  | vLLM 版本号 | 应为有效的vLLM版本字符串                                                        |
| infer_model_name       | str  | 推理模型名称   | 应与主配置文件 `infer_instances.executor_kwargs.engine_kwargs.model_name` 对应 |
| infer_model_path       | str  | 模型权重路径   | 路径必须存在且包含完整的模型文件                                                      |
| enable_expert_parallel | bool | 是否开启专家并行 | MOE模型默认需要开启，Dense模型需要关闭，默认值为false                                     |

#### 部署模式配置

| 参数名                    | 类型  | 说明                    | 约束                                    |
|------------------------|-----|-----------------------|---------------------------------------|
| pd_mode                | int | 是否开启PD分离              | 1：PD分离（Prefill/Decode分离），0：PD混部，默认值为0 |
| prefill_instance_count | int | prefill实例数量           | 应为大于0的整数                              |
| decode_instance_count  | int | decode实例数量            | 应为非负整数，PD混部时需配置为0                     |
| tensor_parallel_size   | int | prefill/decode 张量并行大小 | 应为大于0的整数                              |
| data_parallel_size     | int | prefill/decode 数据并行大小 | 应为大于0的整数                              |
| npu_num_per_node | int | 本服务分配的逻辑卡数 | 可选正整数，不接受bool；未配置时沿用型号默认值。只指定卡数，不隔离设备；须与实际可见设备及TP/DP拓扑匹配 |

#### 推理性能配置

| 参数名                     | 类型    | 说明                          | 约束                  |
|-------------------------|-------|-----------------------------|---------------------|
| max_model_len           | int   | 模型最大上下文长度                   | 应为大于0的整数            |
| max_num_batched_tokens  | int   | 单次批量处理的最大token数             | 应为大于0的整数            |
| gpu_memory_utilization  | float | GPU显存利用率上限                  | 应为0到1之间的浮点数，默认值为0.6 |
| max_num_seqs            | int   | 最大并发序列数                     | 应为大于0的整数            |
| cudagraph_capture_sizes | list  | 图模式（Graph模式）的capture size列表 | 应为正整数列表             |

#### 高级配置

| 参数名                            | 类型   | 说明                     | 约束                           |
|--------------------------------|------|------------------------|------------------------------|
| kv_backend                     | str  | KV cache在PD节点之间同步传输的后端 | 可选值为"mooncake"或"llmdatadist" |
| enable_vllm_stat               | bool | 是否开启vLLM统计             | 默认值为false                    |
| enable_tensor_similarity_check | bool | 是否开启权重相似度检查            | 默认值为false                    |
| vllm_ascend_enable_flashcomm   | int  | 是否开启flash comm算法       | 0关闭，1开启                      |
| vllm_ascend_enable_flashcomm1  | int  | 是否开启flash comm1算法      | 0关闭，1开启                      |
| tool_call_enable               | bool | 是否开启tool call支持        | 默认值为false                    |
| use_vllm_opt                   | bool | 是否使用优化版vLLM            | 默认值为false                    |
| enforce_eager | bool | 使用vLLM原生eager参数 | 必须为YAML布尔值；true时要求use_vllm_opt=false；PD prefill保留上游默认eager行为 |

---

### 训练配置参数（verl后端）

#### 启动阶段校验约束

以下约束以Hydra合并后的配置为准：表中的`verl_conf.*`对应训练实例的`executor_kwargs.train_config.*`，
`rollout_config.*`对应`executor_kwargs.rollout_config.*`。不能用修改配置文件名代替修改实际参数。

启动流程、校验选项、默认值提示及错误报告的使用方法见[全参数校验与配置守卫使用指南](04_user_guide/08_config_validation.md)。

| 配置项 | 约束 | 不满足时的处理 |
|--------|------|----------------|
| `base.conf.work_mode` / `train_instances.*.executor_kwargs.work_mode` | Shell导出的`WORK_MODE`必须与各实例匹配；`dummy_train`仅可配合`one_step_off`用于控制器/纯Rollout测试 | 启动错误，防止跳过必要的外部推理集群或选择错误训练流程 |
| 实际启动后端 / `executor_kwargs.train_engine` | 正式VERL启动脚本要求实例的train_engine=verl；直接Python启动时如提供RL_TRAIN_BACKEND，也需与YAML匹配 | 后端选择冲突，启动前报错 |
| `verl_conf.actor_rollout_ref.hybrid_engine` | 解析后字段存在时，VERL hybrid必须为布尔值true；one_step_off/fully_async必须为布尔值false；未覆盖时使用原生默认值 | 模式结构冲突，启动前报错 |
| hybrid中的分离模式专属字段 | 已知不会生效的字段见下表；共享模板可以保留，但不能据此控制hybrid训练 | WARNING并说明替代字段，不静默修改YAML，也不阻断合法共享模板 |

直接调用Python入口且未提供`WORK_MODE`时，不会擅自读取另一个`base.conf`：按YAML选择模式并检查内部兼容性。
当前内置注册表中，VERL支持上述四种实例模式，MindSpeed-RL不注册fully_async；不支持的后端/模式组合会提前报错。
如果需要复现Shell部署行为，应传入相同的`WORK_MODE`。启动路由或`hybrid_engine`结构冲突不受`strict=false`放行；
常规参数规则由下述`config_validation.strict`控制。

守卫对`one_step_off`和`fully_async`提供数值、来源、跨配置一致性、路径及验证容量检查，分别使用各自的步数规则；
hybrid执行通用VERL参数、模式兼容性和默认值提示，数据集与内部并行拓扑仍由原生VERL检查。
Fully Async入口还会在创建SampleQueue或启动rollout前执行预检，实际模式随训练配置传到共享TaskRunner，
不会因复用训练器而误套one_step_off规则。其他后端复用启动路由检查，不代表已覆盖其全部参数。

| hybrid中不生效的字段 | 应使用的hybrid配置 |
|----------------------|-------------------|
| `extras.data_loader.train_data_path` / `test_data_path` | `data.train_files` / `data.val_files` |
| `extras.data_loader.train_iters`、`rollout.total_rollout_steps` | `trainer.total_training_steps` / `trainer.total_epochs` |
| `extras.validate_num_samples` | `data.val_max_samples` |
| `rollout.test_freq` | `trainer.test_freq` |
| `rollout_config.train_tensor_parallel_size` / `infer_tensor_parallel_size` / `infer_expert_parallel_size` | `actor_rollout_ref.rollout`中的原生拓扑配置 |
| `rollout_config.train_iters` / `use_on_policy` / `enable_version_control` / `hybrid_batch_num` / `wait_available_weight_timeout` | 删除分离控制器选项，使用原生rollout/trainer配置 |

这些警告不把`extras.agent_service`、`extras.infer_service`、`extras.traj_output_path`判为冗余：hybrid实际仍会使用这些共享字段。

#### verl_conf 步数与异步配置

| 参数名 | 类型 | 说明 | 约束 |
|--------|------|------|------|
| total_train_steps | int | 分离训练有效步数 | one_step_off和fully_async要求正整数，不接受bool；是共享分离训练器的停止预算 |
| rollout.nnodes / n_gpus_per_node | int | 分离rollout节点/卡数 | 正整数，分别与trainer同名值一致 |
| rollout.n | int | 每个提示词的采样数 | 正整数，与actor_rollout_ref.rollout.n及rollout_config.n_samples_per_prompt一致 |
| rollout.total_rollout_steps | int | 声明的rollout步数 | 正整数；one_step_off建议等于total_train_steps，不等时WARNING。该字段不是当前分离生产循环的实际停止条件，实际使用rollout_config.train_iters |
| rollout.test_freq | int | 分离rollout测试频率 | 不单独强制配置test_data_path；测试数据未提供时跳过验证数据构建，hybrid使用trainer.test_freq |
| async_training.trigger_parameter_sync_step | int | 权重同步触发间隔 | one_step_off和fully_async要求正整数，不接受bool |
| async_training.staleness_threshold | number | 陈旧度阈值 | one_step_off和fully_async要求0到1之间的有限数，包含边界，不接受bool |
| async_training.require_batches | int | 预取批次数 | one_step_off和fully_async要求正整数，不接受bool |
| async_training.partial_rollout | bool | 部分rollout开关 | one_step_off和fully_async要求布尔值 |
| async_training.use_trainer_do_validate | bool | 训练侧验证开关 | 要求布尔值；为true时需配置非空data.val_files；trainer.test_freq>0也要求该验证数据 |

Fully Async额外按实际SampleQueue消费路径执行以下检查，不要求生产轮数与训练步数一一对应：

| 配置项 | Fully Async约束 |
|--------|-----------------|
| actor_rollout_ref.actor.ppo_mini_batch_size | 正整数，不接受bool；每个训练步消费required_samples=ppo_mini_batch_size×require_batches个prompt组，每组含rollout.n条轨迹 |
| 自动注入的max_required_samples | int(required_samples×(1+staleness_threshold)×trigger_parameter_sync_step)；须能有限计算且不小于required_samples×trigger_parameter_sync_step，避免反压早于下一次权重发布 |
| extras.data_loader.train_iters / rollout_config.train_iters | 均为正整数且相等，控制prompt调度和rollout生产；可以不同于total_train_steps |
| extras.data_loader.global_batch_size / rollout_config.hybrid_batch_num | 均为正整数，不接受bool；分别控制每批prompt数量和每次rollout合并的批次数，避免空批或生产循环不推进 |
| 生产容量与消费预算 | train_iters×extras.data_loader.global_batch_size不得小于total_train_steps×required_samples；该条件仅检查无过滤时的生产上限，不保证实际数据质量或过滤后数量 |
| trainer.total_training_steps / trainer.total_epochs | 前者如非null，应与total_train_steps相等；后者须为正整数，并提示实际停止由total_train_steps控制 |
| FSDP/FSDP2流式batch | 使用required_samples×rollout.n检查实际消费批次，PPO mini-batch和消费批次均须能被actor数据并行度整除；数据并行度=总训练卡数/ulysses_sequence_parallel_size，后者须为正整数且整除总卡数 |

`calculate_log_probs=true`、`use_rollout_log_probs=true`和`use_remove_padding=true`的固定值守卫仍只适用于one_step_off；
Fully Async不因复用同一个训练器而继承这些固定值限制，具体组合仍需配套运行时验证。

#### verl_conf.config_validation 配置

| 参数名 | 类型 | 说明 | 约束 |
|--------|------|------|------|
| strict | bool | 常规校验错误是否阻止启动 | 默认true；false保留ERROR记录但不因普通参数规则抛错，不放行启动模式结构冲突 |
| show_config_summary | bool | 输出配置摘要 | 默认true，必须为YAML布尔值 |
| show_default_warnings | bool | 输出继承VERL默认值的提示 | 默认true；false仅关闭默认值提示，不隐藏模式冗余警告或其他校验结果 |
| report_path | str/null | JSON报告路径 | 默认null；配置字符串时必须非空 |
| max_io_workers | int | 启动文件检查并发数 | 默认8，必须为正整数，不接受bool |
| io_timeout | number | 整批启动I/O规则的等待上限，单位秒 | 默认30；必须为有限正数，不接受bool，且不超过threading.TIMEOUT_MAX；包含排队时间，不是每条规则分别计时 |

报告行为、严格模式环境变量和 I/O 超时处理见[全参数校验与配置守卫使用指南](04_user_guide/08_config_validation.md)。

#### verl_conf.extras 配置

| 参数名           | 类型  | 说明           | 约束                        |
|---------------|-----|--------------|---------------------------|
| agent_service | str | 依赖的Agent服务名称 | 应与agent_instances中的name对应 |
| infer_service | str | 依赖的推理服务名称    | 应与infer_instances中的name对应 |
| delta | int | 保留权重版本间隔 | one_step_off要求正整数，不接受bool |
| update_weights_interval | int | 权重更新间隔 | one_step_off要求正整数，不接受bool |
| validate_num_samples | int | 分离模式验证采样数 | 非负整数；明确提供验证集时必须>0；未提供验证集时允许为0。超过可识别索引容量只警告，实际取min(请求数,容量)；不能确认过滤后容量时警告 |
| max_queue_size | int | 分离模式队列容量 | 正整数且不小于data.train_batch_size，防止取不到完整训练批次 |
| weight_save_dir | str | 发布权重目录 | 由训练保存流程自动创建，无需预建；目录创建及写入错误由运行时保存流程报告 |
| data_loader.train_data_path | str | 分离模式训练数据源 | one_step_off和fully_async要求可读非空文件/目录，或完整可读非空packed bin/idx前缀；hybrid不使用此数据源 |
| data_loader.test_data_path | str/null | 分离模式测试数据源 | null或空字符串表示不构建验证数据；明确提供时，无论test_freq取值都需满足与训练前缀相同的文件要求 |
| data_loader.dataset_additional_keys | list[str] | 附加数据字段 | packed前缀须包含input_ids、attention_mask及指定字段的bin/idx文件；与rollout_config同名值保持一致 |
| data_loader.train_iters | int | 分离模式生产者步数 | 正整数且等于total_train_steps，与rollout_config.train_iters一致 |
| data_loader.global_batch_size | int | 分离模式数据批次 | 与rollout_config.global_batch_size一致 |
| data_loader.max_prompt_length | int/null | packed验证加载器的可选扩展过滤长度 | 容量守卫同时兼容此扩展项；不能仅据索引原始条数确认过滤后容量 |

#### verl_conf.algorithm 配置

| 参数名             | 类型    | 说明     | 约束                          |
|-----------------|-------|--------|-----------------------------|
| adv_estimator | str | 优势评估器 | 当前one_step_off守卫支持gae、gdpo、grpo、reinforce_with_advantage、remax |
| kl_ctrl.kl_coef | float | KL散度系数 | 应为大于0的浮点数，默认值为0.001         |

#### verl_conf.data 配置

| 参数名                     | 类型   | 说明                         | 约束                                                                    |
|-------------------------|------|----------------------------|-----------------------------------------------------------------------|
| train_files | str | 训练数据文件路径 | hybrid由原生数据加载器读取，需为有效的Parquet路径；one_step_off的数据源使用extras.data_loader.train_data_path |
| val_files | str | 验证数据文件路径 | 启用训练侧验证时应配置非空验证数据；实际可读性由后端数据加载器检查 |
| train_batch_size | int | 训练批次大小 | 正整数，不接受bool；当前Ascend VERL守卫要求(train_batch_size×actor_rollout_ref.rollout.n)能被总NPU数整除 |
| max_prompt_length | int | 最大提示词长度 | 应为正整数，默认值为2048；设置时容量守卫提示索引原始条数不能证明过滤后的验证集容量 |
| max_response_length     | int  | 最大响应长度                     | 应为大于0的整数，默认值为2048                                                     |
| filter_overlong_prompts | bool | 是否过滤超过max_prompt_length的样本 | 默认值为True                                                              |
| truncation              | str  | 截断方式                       | 默认值为"error"。verl 默认仅支持 "error" 模式，其他截断方式（left、right、middle）需自定义数据集类实现 |

#### verl_conf.actor_rollout_ref.model 配置

| 参数名                           | 类型   | 说明                                      | 约束               |
|-------------------------------|------|-----------------------------------------|------------------|
| path                          | str  | 模型权重路径                                  | 路径必须存在且包含完整的模型文件 |
| use_remove_padding | bool | 是否在训练时"移除 padding token，只对真实 token 做计算" | one_step_off要求布尔值true；hybrid不强制为true，交由VERL按实际配置处理 |
| enable_gradient_checkpointing | bool | 用"以计算换显存"的方式，减少训练时的显存占用                 | 默认值为True         |

> **enable_gradient_checkpointing 参数说明**：
>
> - **关闭时**：
>
>   ```text
>   forward → 保存所有中间激活值 → backward 直接用
>   ```
>
>   训练速度会提升，但非常吃显存。
>
> - **开启后**：
>
>   ```text
>   forward → 不保存中间激活值
>   backward → 重新计算一遍 forward → 再求梯度
>   ```
>
>   训练变慢，显存大幅下降。

#### verl_conf.actor_rollout_ref.actor 配置

| 参数名                          | 类型    | 说明                              | 约束                                                        |
|------------------------------|-------|---------------------------------|-----------------------------------------------------------|
| strategy | str | 训练分布式策略 | 当前Ascend VERL守卫支持megatron、fsdp、fsdp2 |
| optim.lr                     | float | 学习率                             | 应为大于0的浮点数，默认值为5e-7                                        |
| entropy_coeff                | float | 熵正则化系数，控制模型"要不要多探索"             | 应为非负数，默认值为0.001                                           |
| ppo_mini_batch_size          | int   | 每次 PPO 更新时，用多少样本做一次梯度更新         | 应为大于0的整数，默认值为2                                            |
| ppo_micro_batch_size_per_gpu | int   | 每张卡一次 forward/backward 实际处理的样本数 | 应为大于0的整数，默认值为2                                            |
| use_kl_loss                  | bool  | 是否把 KL loss 添加到 loss 里作为惩罚项     | 默认值为True，与 use_kl_in_reward 互斥使用                          |
| kl_loss_coef                 | float | KL loss的系数                      | 应为0与1之间的浮点数，默认值为0.001                                     |
| kl_loss_type                 | str   | KL loss计算方式                     | 可选值为"kl"、"abs"、"mse"、"low_var_kl"、"full"，默认值为"low_var_kl" |
| use_rollout_log_probs | bool | 复用推理返回的log-prob | one_step_off要求true；hybrid允许false并由VERL重算，不作全模式固定值限制 |

#### verl_conf.actor_rollout_ref.actor.megatron 配置

| 参数名                                        | 类型   | 说明                                                     | 约束             |
|--------------------------------------------|------|--------------------------------------------------------|----------------|
| seed                                       | int  | 随机种子                                                   | 应为非负整数，默认值为0   |
| pipeline_model_parallel_size               | int  | 流水线并行大小                                                | 应为大于0的整数，默认值为1 |
| tensor_model_parallel_size                 | int  | 张量并行大小                                                 | 应为大于0的整数，默认值为4 |
| override_transformer_config.use_flash_attn | bool | 是否使用Flash Attention（减少显存访问 + 融合 kernel 的高效attention实现） | 默认值为True       |

#### verl_conf.actor_rollout_ref.rollout 配置

| 参数名                               | 类型    | 说明                                                                         | 约束                  |
|-----------------------------------|-------|----------------------------------------------------------------------------|---------------------|
| prompt_length                     | int   | 提示词长度                                                                      | 应为大于0的整数，默认值为2048   |
| response_length                   | int   | 响应长度                                                                       | 应为大于0的整数，默认值为2048   |
| agent.agent_loop_manager_class    | str   | Agent循环管理器类路径                                                              | 应为有效的Python类路径      |
| log_prob_micro_batch_size_per_gpu | int   | 每张卡处理micro_batch_size的个数                                                   | 应为大于0的整数，默认值为2      |
| enable_chunked_prefill            | bool  | 是否把"prompt 预填充（prefill）阶段"拆成多个 chunk 来执行，开启时，对于长prompt，可有效减少KV cache 的显存占用 | 默认值为False           |
| tensor_model_parallel_size | int | 张量并行大小 | 正整数且为2的幂（包含1），不接受bool；one_step_off需满足TP×DP=trainer.n_gpus_per_node×trainer.nnodes |
| name | str | 推理引擎名称 | 当前Ascend VERL守卫要求vllm |
| gpu_memory_utilization            | float | rollout 推理引擎（比如vllm）允许占用的 GPU 显存比例上限                                       | 应为0到1之间的浮点数，默认值为0.6 |
| n | int | 每个 prompt 生成多少条候选 response | 正整数，不接受bool；one_step_off中须与verl_conf.rollout.n、rollout_config.n_samples_per_prompt一致 |
| do_sample                         | bool  | 是否进行采样                                                                     | 默认值为False           |
| mode | str | rollout执行方式 | one_step_off要求async；hybrid沿用原生VERL选择 |
| calculate_log_probs | bool | 推理时计算log-prob | one_step_off要求true；hybrid不强制true |
| data_parallel_size | int | rollout数据并行数 | one_step_off要求正整数且TP×DP等于训练总NPU数；hybrid拓扑由原生VERL推导 |
| temperature | float | 采样温度 | 若仍继承VERL默认值，且任务名称含独立math/code关键词，则输出调优警告；不强制固定温度 |

#### verl_conf.actor_rollout_ref.ref 配置

| 参数名                                   | 类型  | 说明                       | 约束             |
|---------------------------------------|-----|--------------------------|----------------|
| log_prob_micro_batch_size_per_gpu     | int | 每张卡处理micro_batch_size的个数 | 应为大于0的整数，默认值为2 |
| megatron.pipeline_model_parallel_size | int | 流水线并行大小                  | 应为大于0的整数，默认值为2 |
| megatron.tensor_model_parallel_size   | int | 张量并行大小                   | 应为大于0的整数，默认值为2 |

#### verl_conf.trainer 配置

| 参数名              | 类型   | 说明                                                                   | 约束                              |
|------------------|------|----------------------------------------------------------------------|---------------------------------|
| val_before_train | bool | 是否在训练前进行验证，测量"初始模型水平"，用于判断训练是否真的有效                                   | 默认值为False                       |
| device | str | 训练设备 | 当前one_step_off/hybrid的Ascend VERL守卫要求npu |
| critic_warmup    | int  | Actor 更新延迟开关。只有当当前 global step 大于等于 critic_warmup 时，才会执行 Actor 模型的更新 | 应为非负整数，默认值为0                    |
| project_name     | str  | 项目名称                                                                 | 用于标识训练项目                        |
| experiment_name  | str  | 实验名称                                                                 | 用于标识训练实验                        |
| n_gpus_per_node | int | 每个节点的GPU/NPU数量 | 正整数，不接受bool；one_step_off须与verl_conf.rollout.n_gpus_per_node一致 |
| nnodes | int | 节点数量 | 正整数，不接受bool；one_step_off须与verl_conf.rollout.nnodes一致 |
| save_freq        | int  | 每隔多少 step 保存一次 checkpoint                                            | 应为-1或大于0的整数，-1表示不保存，默认值为-1      |
| test_freq        | int  | 每隔多少 step 做一次评估（evaluation）                                          | 应为-1或大于0的整数，-1表示不进行测试，默认值为-1    |
| total_epochs | int | 整个训练数据集要完整跑多少轮 | 正整数；hybrid按原生VERL流程使用。one_step_off实际按total_train_steps停止，不要求epoch数等于步数 |
| logger           | list | 日志记录器                                                                | 可包含"console"、"tensorboard"等     |
| total_training_steps | int/null | 原生训练步数预算 | one_step_off显式设置时必须为正整数且等于total_train_steps；未设置或为null时由Aura按total_train_steps设置优化器预算 |

---

### 训练实例配置

#### train_instances 配置

| 参数名                            | 类型   | 说明          | 约束                                   |
|--------------------------------|------|-------------|--------------------------------------|
| name                           | str  | 训练服务名称      | 必须唯一，建议使用有意义的命名                      |
| executor_num                   | int  | 执行器数量       | 应为大于0的整数，默认值为1                       |
| executor_kwargs.work_mode | str | 集群模式 | hybrid、one_step_off、fully_async或控制器测试用dummy_train；须与启动模式兼容，见启动阶段校验约束 |
| executor_kwargs.train_engine   | str  | 训练引擎        | 可选值为"mindspeed_rl"、"verl"等，默认为"verl" |
| executor_kwargs.train_config   | dict | 训练配置        | 应引用verl_conf配置                       |
| executor_kwargs.rollout_config | dict | Rollout配置   | 默认为空字典                               |
| executor_kwargs.agent_service  | str  | Agent服务名称   | 应引用agent_instances中的name             |
| executor_kwargs.infer_service  | str  | 推理服务名称      | 应引用infer_instances中的name             |
| resource_info                  | list | 整个训练服务的资源描述 | 默认为空列表                               |

---

#### train_instances.executor_kwargs.rollout_config 配置

下表约束适用于one_step_off；hybrid不使用分离控制器的生产步数和外部TP参数。

| 参数名 | 类型 | 说明 | 约束 |
|--------|------|------|------|
| n_samples_per_prompt | int | 分离采样数 | 与train_config.actor_rollout_ref.rollout.n完全一致 |
| tokenizer_name_or_path | str | 采样器模型路径 | 与train_config.actor_rollout_ref.model.path完全一致 |
| llm_tokenizer_path | str | LLM分词器目录 | 已存在的目录，且包含tokenizer_config.json |
| dataset_additional_keys | list[str] | 附加数据字段 | 与train_config.extras.data_loader.dataset_additional_keys完全一致 |
| global_batch_size | int | 分离全局批次 | 与train_config.extras.data_loader.global_batch_size完全一致 |
| train_iters | int | 生产循环预算 | 正整数，且等于train_config.total_train_steps和extras.data_loader.train_iters |
| train_tensor_parallel_size | int | 训练侧rollout TP | 正整数，且与actor_rollout_ref.rollout.tensor_model_parallel_size一致；FSDP分片不等于训练模型TP |
| infer_tensor_parallel_size | int | 外部推理TP | 正整数；无需等于训练侧rollout TP。Dense Qwen3还需满足注意力头数可被TP整除，且KV头数可被TP整除或TP可被KV头数整除 |
| infer_expert_parallel_size | int | 消费端并行参数 | 正整数；不能通过令它等于训练TP来代替外部推理拓扑检查 |

上述重复字段按值及类型比较；其他架构的外部TP兼容性会提示需要按实际模型确认。
参数校验不能替代显存、卡数隔离、通信、软件版本及真实权重加载测试。

### Agent实例配置

#### agent_instances 配置

| 参数名                                                        | 类型   | 说明                   | 约束                                    |
|------------------------------------------------------------|------|----------------------|---------------------------------------|
| name                                                       | str  | Agent服务名称            | 必须唯一，建议使用有意义的命名                       |
| executor_num                                               | int  | 执行器数量                | 应为大于0的整数，默认值为1                        |
| executor_kwargs.agent_engine                               | str  | Agent引擎类型            | 可选值为"rllm"等                           |
| executor_kwargs.agent_engine_kwargs.agent_name             | str  | Agent名称              | 应为有效的内置Agent名称，如"math"                |
| executor_kwargs.agent_engine_kwargs.simplify_think_content | bool | 是否简化思考内容             | 默认值为false                             |
| executor_kwargs.agent_engine_kwargs.max_steps              | int  | 最大步数                 | 应为大于0的整数，默认值为5                        |
| executor_kwargs.agent_engine_kwargs.max_prompt_length      | int  | agent 输入 prompt 最大长度 | 应为大于0的整数，默认值为2048                     |
| executor_kwargs.agent_engine_kwargs.max_model_len          | int  | 模型最大上下文长度            | 应为大于0的整数，默认值为4096                     |
| executor_kwargs.agent_engine_kwargs.n_parallel_agents      | int  | 并行Agent数量            | 应为大于0的整数，默认值为1024                     |
| executor_kwargs.agent_engine_kwargs.tokenizer              | str  | 分词器路径                | 应为有效的分词器路径                            |
| executor_kwargs.infer_service_params                       | dict | 推理服务参数               | 包含top_p、temperature、max_tokens、model等 |
| executor_kwargs.trajectory_save_dir                        | str  | 轨迹保存目录               | 应为有效的文件路径                             |
| resource_info                                              | list | 整个agent服务的资源描述       | 默认为空列表                                |

#### 黑盒 Agent 模式（vaee）配置

当 `agent_engine` 设置为 `vaee` 时，表示使用黑盒虚拟引擎模式，Agent 运行在外部独立服务中，通过 HTTP 通信。除上述通用参数外，还需配置以下参数：

| 参数名 | 类型 | 说明 | 约束 |
|--------|------|------|------|
| executor_kwargs.agent_engine | str | Agent 引擎 | 必须为 vaee |
| executor_kwargs.agent_engine_kwargs.agent_name | str | Agent 场景名称   | 对应agents_mapping.py中的 proxy 配置 |
| executor_kwargs.agent_engine_kwargs.agent_proxy_args.agent_addr | str | 外部 Agent 服务的 HTTP 地址 | 应为有效的通信地址 |
| executor_kwargs.agent_engine_kwargs.agent_proxy_args.traj_addr | str | TrajProxy 服务地址 | 应与traj_proxy_args.infer_url一致 |
| executor_kwargs.agent_engine_kwargs.agent_proxy_args.run_id | str | 运行标识，TrajProxy 按此分组管理轨迹 | 应为唯一标识 |
| executor_kwargs.agent_engine_kwargs.traj_proxy_args.infer_url | str | TrajProxy 服务地址，用于拉取轨迹 | 应为有效的通信地址 |
| executor_kwargs.agent_engine_kwargs.res_reward_func | str | 步骤级奖励函数路径（可选） | 应为有效的函数路径 |
| executor_kwargs.agent_engine_kwargs.traj_refine_func | str | 轨迹聚合函数路径（可选），不配置则使用默认实现 | 应为有效的函数路径 |

**黑盒 Agent 配置示例**：

```yaml
agent_instances:
  - name: proxy_agent
    executor_num: 1
    executor_kwargs:
      agent_engine: vaee
      agent_engine_kwargs:
        agent_name: proxy
        env_args:
          max_steps: 5
        traj_proxy_args:
          infer_url: "http://0.0.0.0:12300"
        agent_proxy_args:
          agent_addr: "http://0.0.0.0:28124"
          traj_addr: "http://0.0.0.0:12300"
          run_id: app_math_blackbox
        res_reward_func: "agents.proxy_agent.math.ozy_math_reward.math_res_reward_fn"
        traj_refine_func: "agents.proxy_agent.math.ozy_traj_refine_reward.ozy_token_traj_refine_func"
        tokenizer: ${verl_conf.actor_rollout_ref.model.path}
      infer_service_params:
        temperature: 1.0
        top_p: 1.0
        max_tokens: 8192
        model: ${infer_instances.0.name}
      trajectory_save_dir: ${hydra:runtime.cwd}/outputs
    resource_info: []
```

---

### 推理实例配置

#### infer_instances 配置

| 参数名                                               | 类型   | 说明                      | 约束                                       |
|---------------------------------------------------|------|-------------------------|------------------------------------------|
| name                                              | str  | 推理服务名称                  | 必须唯一，建议使用模型名称                            |
| executor_num                                      | int  | 执行器数量                   | 应为大于0的整数，默认值为1                           |
| executor_kwargs.engine                            | str  | 推理引擎类型                  | 默认值为"vllm_proxy"，表示通过 HTTP 调 vLLM server |
| executor_kwargs.engine_kwargs.chat_server         | str  | vLLM HTTP 推理服务地址        | 应为有效的HTTP/HTTPS地址                        |
| executor_kwargs.engine_kwargs.prefill_server_list | list | 专门处理 prefill的 server 列表 | 可为空列表                                    |
| executor_kwargs.engine_kwargs.decode_server_list  | list | 专门处理 decode的 server 列表  | 可为空列表                                    |
| executor_kwargs.engine_kwargs.model_name          | str  | 推理服务加载的模型名称             | 应为有效的模型名称                                |
| resource_info                                     | list | 整个推理服务的资源描述             | 默认为空列表                                   |

---

### 配置文件示例

以下是一个完整的配置文件示例（verl 后端，hybrid 模式），其他配置文件参考[configs](../../../aura/configs)
目录。使用前请根据实际环境修改以下配置项：

| 配置项                         | 说明           |
|-----------------------------|--------------|
| `hydra.searchpath`          | Hydra 配置搜索路径 |
| `train_files` / `val_files` | 训练集和验证集路径    |
| `model.path`                | 模型权重路径       |
| `tokenizer`                 | 分词器路径        |
| `trajectory_save_dir`       | 轨迹数据保存路径     |

```yaml
# 全局配置
agentic_ai:
  mode: direct
  log_level: DEBUG
  log_dir: /var/log/

# DIRECT模式配置
direct_conf:
  entrypoints:
    - job_type: train
      job_name: ${train_instances.0.name}
      job_kwargs: { }

# Hydra配置
hydra:
  searchpath:
    - file:///verl/verl/trainer/config
    - file:///path/to/AgentSDK/aura/configs/train/verl_conf

defaults:
  - ppo_megatron_trainer
  - ppo_megatron_trainer@verl_conf
  - _self_

# 训练配置
verl_conf:
  extras:
    agent_service: ${agent_instances.0.name}
    infer_service: ${infer_instances.0.name}
  algorithm:
    adv_estimator: grpo
    kl_ctrl:
      kl_coef: 0.001
  data:
    train_files: /path/to/train.parquet
    val_files: /path/to/test.parquet
    train_batch_size: 16
    max_prompt_length: 2048
    max_response_length: 2048
    filter_overlong_prompts: True
    truncation: 'error'
  actor_rollout_ref:
    model:
      path: /path/to/model
      use_remove_padding: False
      enable_gradient_checkpointing: True
    actor:
      strategy: megatron
      optim:
        lr: 5e-7
      entropy_coeff: 0.001
      ppo_mini_batch_size: 2
      ppo_micro_batch_size_per_gpu: 2
      use_kl_loss: True
      kl_loss_coef: 0.001
      kl_loss_type: low_var_kl
      megatron:
        seed: 0
        pipeline_model_parallel_size: 1
        tensor_model_parallel_size: 4
        override_transformer_config:
          use_flash_attn: True
    rollout:
      prompt_length: 2048
      response_length: 2048
      agent:
        agent_loop_manager_class: aura.trainer.train_adapter.verl.hybrid.agent_loop_manager.HybridAgentLoopManager
      log_prob_micro_batch_size_per_gpu: 2
      enable_chunked_prefill: False
      tensor_model_parallel_size: 4
      name: vllm
      gpu_memory_utilization: 0.6
      n: 2
      do_sample: False
    ref:
      log_prob_micro_batch_size_per_gpu: 2
      megatron:
        pipeline_model_parallel_size: 2
        tensor_model_parallel_size: 2
  trainer:
    val_before_train: False
    device: npu
    critic_warmup: 0
    project_name: 'verl_grpo_example'
    experiment_name: 'qwen2_7b_experiment'
    n_gpus_per_node: 8
    nnodes: 1
    save_freq: -1
    test_freq: -1
    total_epochs: 1
    logger: [ 'console','tensorboard' ]

# 训练实例
train_instances:
  - name: RL-QWEN-7B-TRAIN
    executor_num: 1
    executor_kwargs:
      cluster_mode: hybrid
      train_engine: verl
      train_config: ${verl_conf}
      rollout_config: { }
      agent_service: ${agent_instances.0.name}
      infer_service: ${infer_instances.0.name}
    resource_info: [ ]

# Agent实例
agent_instances:
  - name: MATH-AGENT
    executor_num: 1
    executor_kwargs:
      agent_engine: rllm
      agent_engine_kwargs:
        agent_name: math
        simplify_think_content: false
        max_steps: 5
        max_prompt_length: 2048
        max_model_len: 4096
        n_parallel_agents: 1024
        tokenizer: /path/to/tokenizer
      infer_service_params:
        top_p: 1
        temperature: 1
        max_tokens: 4096
        model: ${infer_instances.0.name}
      trajectory_save_dir: /path/to/trajectory.jsonl
    resource_info: [ ]

# 推理实例
infer_instances:
  - name: QWEN2.5-7B
    executor_num: 1
    executor_kwargs:
      engine: vllm_proxy
      engine_kwargs:
        chat_server: "http://0.0.0.0:8080"
        prefill_server_list: [ ]
        decode_server_list: [ ]
        model_name: Qwen2.5-7B-Instruct
    resource_info: [ ]
```

---

## 五、黑盒 Agent 训练接口说明

### 概述

VAEE（Virtual Agent Engine Execution Wrapper）是黑盒 Agent 模式的虚拟引擎，负责通过 HTTP 与外部 Agent 服务通信，并完成轨迹聚合与奖励计算。VAEE 模式将 Agent 视为"黑盒"，不关心其内部实现，只通过标准化接口交互。

### 对外暴露的接口

#### 5.1 AgentProxyClient — 发送 prompt 到外部 Agent

**功能描述**

向外部 Agent 服务发送 prompt，触发 agent loop 执行。

**HTTP 请求**

| 项目 | 说明 |
|------|------|
| 方法 | `POST` |
| 路径 | 由配置 `agent_proxy_args.agent_addr` 指定，外部 Agent 服务需暴露 `POST /v1/chat/completions` |
| Content-Type | `application/json` |

**请求体（发送给外部 Agent 服务）**

```json
{
  "model": "Qwen3-8B",
  "messages": [
    {"role": "system", "content": "You are a math assistant..."},
    {"role": "user", "content": "Solve: 1+2+...+100 = ?"}
  ],
  "infer_params": {
    "temperature": 1.0,
    "top_p": 1.0,
    "max_tokens": 8192,
    "model": "/path/to/model"
  },
  "extra_params": {},
  "infer_url": "http://trajproxy:12300/s/run_id/session_id/v1/"
}
```

**参数说明**

| 字段 | 类型 | 说明 |
|------|------|------|
| `model` | str | 模型名称，供 Agent 服务识别使用哪个模型 |
| `messages` | list | 对话历史，包含 system 和 user 消息 |
| `infer_params` | dict | 推理采样参数（temperature、top_p、max_tokens 等） |
| `extra_params` | dict | 扩展参数，预留字段 |
| `infer_url` | str | **TrajProxy 地址**，Agent**必须**将请求发到此地址：`http://{traj_addr}/s/{run_id}/{session_id}/v1/` |

**文件位置**: `aura/runner/agent_engine_wrapper/proxy_client/agent_proxy_client.py`

#### 5.2 TrajProxyClient — 拉取轨迹记录

**功能描述**

从 TrajProxy 服务拉取指定 session 的所有 LLM 调用记录，用于后续轨迹聚合与奖励计算。

**HTTP 请求**

| 项目 | 说明 |
|------|------|
| 方法 | `GET` |
| 路径 | `/trajectory?session_id={session_id}` |
| 服务地址 | 由配置 `traj_proxy_args.infer_url` 指定 |

**响应体**

```json
{
  "records": [
    {
      "unique_id": "7f3d8a2e...",
      "session_id": "session_xxx",
      "messages": [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "..."}
      ],
      "raw_request": {
        "model": "Qwen3-8B",
        "messages": [...],
        "stream": false
      },
      "raw_response": {
        "choices": [{"message": {"role": "assistant", "content": "..."}, "logprobs": {...}}]
      },
      "start_time": 1700000000.123,
      "end_time": 1700000002.456,
      "error_traceback": null
    }
  ]
}
```

**参数说明**

| 字段 | 类型 | 说明 |
|------|------|------|
| `records` | list | LLM 调用记录列表，按 `start_time` 排序 |
| `unique_id` | str | 记录唯一标识 |
| `session_id` | str | 会话 ID，关联同一次 agent loop 的所有 LLM 调用 |
| `messages` | list | 该次 LLM 调用时发送的完整对话历史 |
| `raw_request` | dict | 原始 LLM 请求体 |
| `raw_response` | dict | 原始 LLM 响应体（含 logprobs） |
| `start_time` | float | 请求发起时间戳 |
| `end_time` | float | 响应返回时间戳 |
| `error_traceback` | str/null | 错误堆栈，为 null 表示正常 |

**文件位置**: `aura/runner/agent_engine_wrapper/proxy_client/traj_proxy_client.py`

### 5.3 黑盒 Agent 接入约束

#### 约束 1：必须实现 HTTP 接口 `POST /v1/chat/completions`

外部 Agent 服务必须暴露 `POST /v1/chat/completions` 接口，接收训练框架发送的 prompt。该接口的请求体由 `AgentProxyClient` 构造，包含 `messages`、`infer_params`、`infer_url` 等字段。

**Agent loop 中的 LLM 调用必须走 `infer_url`**，Agent 服务的每一步 LLM 调用，**必须将请求发送到 `infer_url`**（即 TrajProxy），而非直接调用 vLLM，确保每一步 LLM 调用都经过 TrajProxy。

```python
# 正确：走 infer_url → TrajProxy 记录轨迹
url = f"{self.infer_url}/chat/completions"
response = await httpx.post(url, json=body)

# 错误：直连 vLLM，TrajProxy 收不到任何记录，轨迹为空
response = await httpx.post("http://vllm:8000/v1/chat/completions", json=body)
```

**最小参考实现**：

```python
from fastapi import FastAPI
from pydantic import BaseModel
import httpx

app = FastAPI()

class ChatCompletionRequest(BaseModel):
    model: str
    messages: list
    infer_params: dict = {}
    extra_params: dict = {}
    infer_url: str = ""

class LLMClient:
    """LLM 调用客户端，必须将请求发到 infer_url"""
    def __init__(self, infer_url: str, model: str, infer_params: dict):
        self.infer_url = infer_url.rstrip("/")
        self.model = model
        self.infer_params = infer_params
        self.client = httpx.AsyncClient(timeout=300.0)

    async def chat_completion(self, messages: list) -> dict:
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            **{k: v for k, v in self.infer_params.items() if k != "model"},
        }
        # 关键：请求发到 infer_url，而非直连 vLLM
        url = f"{self.infer_url}/chat/completions"
        resp = await self.client.post(url, json=body)
        resp.raise_for_status()
        return resp.json()

class MyAgentSession:
    """用户自定义的 agent loop 逻辑"""
    def __init__(self, infer_url, model, infer_params, max_steps=5):
        self.llm_client = LLMClient(infer_url, model, infer_params)
        self.messages = []
        self.max_steps = max_steps

    def initialize(self, system_prompt: str, problem: str):
        self.messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": problem},
        ]

    async def run(self):
        for step in range(self.max_steps):
            # 1. 调用 LLM（经 infer_url → TrajProxy）
            resp = await self.llm_client.chat_completion(self.messages)
            content = resp["choices"][0]["message"]["content"]
            self.messages.append({"role": "assistant", "content": content})

            # 2. 解析 tool calls 并执行（用户自定义逻辑）
            # tool_calls = parse_tool_calls(content)
            # obs = execute_tools(tool_calls)
            # self.messages.extend(obs)
            pass

@app.post("/v1/chat/completions")
async def handle(body: ChatCompletionRequest):
    session = MyAgentSession(
        infer_url=body.infer_url,
        model=body.model,
        infer_params=body.infer_params,
    )
    # 从 body.messages 中提取 system prompt 和 user problem
    system_prompt = "You are a helpful assistant."
    problem = ""
    for msg in body.messages:
        if msg["role"] == "user":
            problem = msg.get("content", "")
            break
    session.initialize(system_prompt, problem)
    await session.run()
    return {"code": 0}
```

#### 约束 2：轨迹聚合与奖励函数需符合签名

如果自定义 `traj_refine_func`、`res_reward_func`，其函数签名必须符合下述接口定义，否则训练流程会因类型错误而中断。如果不配置，框架使用默认实现。

##### traj_refine_func — 轨迹聚合函数

**功能描述**: 将从 TrajProxy 拉取的原始请求/响应记录（`List[RequestRecord]`）聚合为轨迹级轨迹（`Episode`）。

**函数示例**

```python
def traj_refine_func(
    task_id: str,
    task: dict,
    records: List[RequestRecord],
    tokenizer=None,
    *args, **kwargs
) -> Episode:
```

**核心类型**

| 类型 | 说明 |
|------|------|
| `RequestRecord` | 原始 LLM 调用记录，包含 messages、raw_response、start_time、error_traceback 等 |
| `Step` | 单步数据，包含 prompt_ids、response_ids、logprobs、reward、action、tool_outputs 等 |
| `Trajectory` | 轨迹数据，包含多个 Step 和整体奖励 |
| `Episode` | 包含一个或多个 `Trajectory`，每个 `Trajectory` 包含多个 `Step` |

**参考实现**: aura/agents/proxy_agent/math/ozy_traj_refine_reward.py

##### traj_reward_func — 轨迹级奖励函数

**功能描述**: 为整个轨迹计算最终奖励。

**函数示例**

```python
def traj_reward_func(
    episode: Episode,
    answer: Optional[str] = None,
    *args, **kwargs
) -> Episode:
```

**参考实现**: aura/agents/proxy_agent/math/ozy_math_reward.py
