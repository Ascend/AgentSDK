# Qwen3-30B-A3B快速拉起指南

## **前置**

请确保已经阅读过[快速开始指南](../03_quick_start.md)。

## **基于原有官方镜像应用补丁**

当前版本将 Qwen3-30B-A3B 统一至默认 Python 环境中的 vLLM 0.16 运行（无需再激活旧的 `/home/work/model_env/qwen3_moe` 环境）。如果使用原有官方镜像直接挂载最新代码运行训练，请在容器内执行以下步骤应用新补丁：

1. 以 editable 方式重新安装 Aura，注册 vLLM 运行时采样插件（`aura_ascend_sampler`）：

   ```shell
   pip install --no-deps -e /path/to/AgentSDK/aura
   ```

2. 应用 `verl` 适配补丁（默认 `VERL_ROOT=/verl`，脚本支持重复执行校验）：

   ```shell
   PATCH_FILE=/path/to/AgentSDK/aura/third_party/patch/verl-vllm016.patch \
     bash /path/to/AgentSDK/docker/aura/patch/patch_verl.sh
   ```

> [!IMPORTANT]
>
> - 请勿激活旧的 `/home/work/model_env/qwen3_moe` 虚拟环境，直接使用镜像默认 Python 环境即可。
> - 挂载最新代码时建议覆盖 `/home/work/AgentSDK` 或在最新代码目录下启动，避免加载镜像内旧版 `aura`。
> - 若环境中显式设置了 `VLLM_PLUGINS` 白名单，需包含 `aura_ascend_sampler`。
> - 分离模式下，训练节点与推理节点容器均需完成上述补丁与插件安装。

## **模型获取**

本实验使用Qwen3-30B-A3B模型，相关模型可以通过[ModelScope 模型页面](https://www.modelscope.cn/models/Qwen/Qwen3-30B-A3B)获取。

## **数据集获取**

本实验使用的Math数据集可通过快速安装中的[准备训练数据](../02_installation_guide.md#准备训练数据)章节查看获取。

## **文件修改**

在快速拉起Qwen3-30B-A3B math场景前，需修改以下文件，需要进行修改的参数可以参照文件头的注释。

共卡模式请修改：

1. [共卡配置文件](../../../../aura/configs/train/verl_train_hybrid_A3_t16_qwen3_30b_a3b_math_fsdp.yaml)

分离模式请修改：

1. [分离配置文件](../../../../aura/configs/train/verl_train_async_A3_t16_qwen3_30b_a3b_math_fsdp.yaml)
2. [分离推理配置](../../../../aura/configs/infer/vllm_infer_i16_qwen3_30b_a3b.yaml)

> [!NOTE]
>
>- 共卡模式使用verl后端默认使用parquet数据集
>- 分离模式在verl后端时暂时仅支持megatron的bin格式数据集
>- 分离多机器模式下请将代码、权重均保存在共享盘内，保证数据可以同时被所有机器获取

另需按照[快速开始指南](../03_quick_start.md)根据模式修改[base.conf](../../../../aura/configs/base.conf)和[hosts.conf](../../../../aura/configs/hosts.conf)，随后根据相应的命令一键拉起实验。
