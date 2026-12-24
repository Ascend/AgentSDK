# Qwen3-4B 共卡模式快速入门指南

## **容器环境部署**

本文档以Atlas 900 A3 SuperPoD超节点（16 × 64 GB）、Ubuntu 系统为例进行说明。

第一步：拉取预构建镜像：

```shell
docker pull swr.cn-south-1.myhuaweicloud.com/ascendhub/agentsdk:26.2.0-cann9.0.0-torch_npu2.10.0-a3-ubuntu22.04-py3.11
```

第二步：创建容器：

```shell
docker run --name your_container_name \
    --hostname agent \
    --network host \
    -it -d --shm-size=500g \
    --device=/dev/davinci0 --device=/dev/davinci1 \
    --device=/dev/davinci2 --device=/dev/davinci3 \
    --device=/dev/davinci4 --device=/dev/davinci5 \
    --device=/dev/davinci6 --device=/dev/davinci7 \
    --device=/dev/davinci8 --device=/dev/davinci9 \
    --device=/dev/davinci10 --device=/dev/davinci11 \
    --device=/dev/davinci12 --device=/dev/davinci13 \
    --device=/dev/davinci14 --device=/dev/davinci15 \
    --device=/dev/davinci_manager \
    --device=/dev/hisi_hdc \
    --device=/dev/devmm_svm \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    -v /usr/share/zoneinfo/Asia/Shanghai:/etc/localtime \
    -v /usr/local/sbin:/usr/local/sbin \
    swr.cn-south-1.myhuaweicloud.com/ascendhub/agentsdk:26.2.0-cann9.0.0-torch_npu2.10.0-a3-ubuntu22.04-py3.11  \
    sleep infinity
```

第三步：进入容器环境

```shell
docker exec -it your_container_name bash
```

第四步：更新代码（推荐）

预构建镜像中的代码为镜像构建时刻的快照，可能与代码仓发布分支的最新代码不一致。建议进入容器后先检查本地与远程对应分支的最新 commit 是否一致，如不一致可拉取最新代码更新。

使用流式数据集时，更新代码后按 [官方镜像补丁说明](../../04_user_guide/05_streaming_dataset.md#官方镜像补丁)
核对依赖版本并应用检查点读写、NPU 模型加载和 CPU 设备探测补丁，然后安装流式依赖。
按指南中的共卡配置示例启用流式读取后开始训练。

## **模型获取**

本实验使用 Qwen3-4B 模型，相关模型可以通过[ModelScope Qwen3-4B 模型仓库](https://www.modelscope.cn/models/Qwen/Qwen3-4B)获取。

```shell
modelscope download --model Qwen/Qwen3-4B --local_dir /path/to/Qwen3-4B
```

## **数据集获取**

### **下载数据集**

本实验使用的 math 领域的 gsm8k 数据集可通过[ModelScope gsm8k 数据集](https://www.modelscope.cn/datasets/AI-ModelScope/gsm8k)获取。

```shell
modelscope download --dataset AI-ModelScope/gsm8k --local_dir /path/to/gsm8k
```

### **数据集处理**

使用 verl 官方提供的数据处理脚本[gsm8k.py](https://github.com/verl-project/verl/blob/v0.7.0/examples/data_preprocess/gsm8k.py)处理数据集：

```shell
# 处理数据集
python3 gsm8k.py \
    --local_dataset_path /path/to/gsm8k \
    --local_save_dir /path/to/gsm8k-output
```

## **文件修改**

在快速入门 Qwen3-4B Math 场景前，需要修改以下配置文件。需要修改的配置点汇总如下，YAML 文件中的参数含义可参见对应文件头的注释：

| # | 配置文件 | 必改参数 | 说明 |
|---|---------|---------|------|
| 1 | `aura/configs/train/verl_train_hybrid_A3_t16_qwen3_4b_math_fsdp.yaml` | `hydra.searchpath`、`verl_conf.data.train_files`、`verl_conf.data.val_files`、`verl_conf.actor_rollout_ref.model.path` | 共卡模式使用 parquet 数据集，无需转换为 bin/idx |
| 2 | `aura/configs/hosts.conf` | `host`、`index`、`train_master_index`、`infer_master_index` | 单机训推共部署时，后两列均填 1，见下文 |
| 3 | `aura/configs/base.conf` | `work_mode`、`train_config_name` | 共卡模式下 `infer_config_name` 不生效，见下文 |
| 4 | `aura/configs/env/env.local` | `DEFAULT_SOCKET_IFNAME`、`ASCEND_RT_VISIBLE_DEVICES` | 见下文 |

### 修改训练/推理配置文件

参数含义可参见文件头的注释。训练配置至少需要修改以下路径（其余参数保持默认即可）：

- [共卡训练配置文件](../../../../../aura/configs/train/verl_train_hybrid_A3_t16_qwen3_4b_math_fsdp.yaml)

```yaml
hydra:
  searchpath:
    - file:///verl/verl/trainer/config
    - file:///path/to/AgentSDK/aura/configs/train/verl_conf # 改为本代码仓 aura/configs/train/verl_conf 的绝对路径

verl_conf:
  data:
    train_files: /path/to/data/train.parquet # 训练数据集（parquet），由 gsm8k.py 处理生成
    val_files: /path/to/data/test.parquet # 测试数据集（parquet），由 gsm8k.py 处理生成
  actor_rollout_ref:
    model:
      path: /path/to/models/Qwen3-4B # 模型权重路径
```

### 修改hosts.conf

- [hosts.conf](../../../../../aura/configs/hosts.conf)

修改为单机对应的 IP 地址：

```shell
# [单机训练+推理]
# 单机，训推共节点部署, 方便本地调测
# host,index,train_master_index,infer_master_index(可选)
<节点IP>,0,1,1
```

### 修改base.conf

- [base.conf](../../../../../aura/configs/base.conf)

```shell
# [train]
# 启动训练相关参数
# 工作模式：hybrid 共卡模式 | one_step_off 单步异步分离模式 | fully_async 全异步分离模式
work_mode=hybrid

# 共卡和分离模式均需要配置训练yaml文件
train_config_name=verl_train_hybrid_A3_t16_qwen3_4b_math_fsdp

# 分离模式需要单独配置推理yaml文件
infer_config_name=vllm_infer_i16_qwen3_4b

# [resume]
# 启动断点续训相关参数
# 需要监控的启动脚本：start_rl_with_msrl_vllm.sh | start_rl_with_verl_vllm.sh
monitor_cmd=start_rl_with_verl_vllm.sh

# 断点续训重试次数, 默认100次
max_retries=100

# 第一次启动是否需要清空ckpt文件夹: 0 不清理; 1 需要清理
clean_old_ckpt=0
```

## **配置环境变量**

一键拉起脚本默认读取 `aura/configs/env/env.conf`。如需按本机环境覆盖网卡、可见 NPU 等变量，请创建 `aura/configs/env/env.local`，并以每行一个 `KEY=VALUE` 的格式写入覆盖值，无需添加 `export`。临时调试也可以先在 shell 中 `export`，其优先级最高。训练和推理业务参数仍在对应的 YAML 文件中配置；完整说明请参见【[环境变量配置](../../02_installation_guide.md#环境变量配置)】。

```shell
touch aura/configs/env/env.local
```

### 配置 DEFAULT_SOCKET_IFNAME

包含正确本地 IP 的网络接口名称。

1. 执行 ifconfig 命令，查看网络配置：

    ```shell
    ifconfig
    ```

2. 假设得到打印信息（部分）为：

    ```text
    docker0: flags=4163<UP,BROADCAST,RUNNING,MULTICAST>  mtu 1500
            inet 172.17.0.1  netmask 255.255.0.0  broadcast 172.17.255.255

    enp189s0f0: flags=4163<UP,BROADCAST,RUNNING,MULTICAST>  mtu 1500
            inet 192.168.0.1  netmask 255.255.0.0  broadcast 192.168.255.255

    enp189s0f1: flags=4099<UP,BROADCAST,MULTICAST>  mtu 1500
            inet 192.168.100.100  netmask 255.255.255.0  broadcast 192.168.100.255
    ```

3. 假设本地 IP 为 192.168.0.1，那么指向本地 IP 对应虚拟网桥的值即为 enp189s0f0 ，即需要写入 `aura/configs/env/env.local`：

    ```text
    DEFAULT_SOCKET_IFNAME=enp189s0f0
    ```

### 配置 ASCEND_RT_VISIBLE_DEVICES

配置可用的 NPU 的卡数。

```text
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
```

## **启动训练**

启动训练脚本

```shell
# 进入自己的工作目录
cd /home/work/AgentSDK/aura
# 启动训练脚本
bash scripts/start_rl_with_verl_vllm.sh
```

> [!NOTE]
> 本文档专门针对 Qwen3-4B 共卡模式（hybrid）的启动示例，提供该场景下的快速入门步骤；通用且详细的完整启动流程请参考 [快速入门指南](../../03_quick_start.md)。
