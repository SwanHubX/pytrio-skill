# 分享和使用公开权重

## 发布与获取

在控制台的「权重」中打开自己的 checkpoint，将它设为公开，填写名称和训练说明，然后复制分享链接。分享 **Train** 可让他人恢复权重和优化器状态。分享 **Sampler** 可供直接推理，也可在 SDK v0.2.12 起作为新训练任务的初始权重。接收者使用自己的 PyTRIO 凭据调用服务。[权重公开公告](https://docs.pytrio.com/changelog/2026-12-05%20public%20weights)

| 拿到的值 | 用途 |
|---|---|
| 分享链接 `https://pytrio.com/checkpoints/…` | 打开详情页，查看类型、基础模型并复制权重路径。 |
| 权重 ID `ckpt_…` | 在工作区用 `trio checkpoint info` 查详情，用 `trio checkpoint download` 下载。 |
| 权重路径 `trio://…` | 传给训练或推理接口。下方示例中的路径替换为详情页复制的值。 |

## 从公开 Train 或 Sampler 开始新的训练阶段

用他人公开的 Train 或 Sampler 做 SFT 或 RL，调用 `create_training_client_from_state` 加载权重，从新的优化器状态开始训练。SDK 从 checkpoint 读取基础模型和 LoRA 配置。

```python
import pytrio as trio

service = trio.ServiceClient()
trainer = service.create_training_client_from_state(
    path="trio://RUN_ID/sampler_weights/NAME",  # 也可传入公开的 Train 路径
    display_name="ticket-qa-sft",
    description="用工单问答样本微调公开权重。",
)
```

训练数据和 loss 按新任务设置。用一条问答执行 `forward_backward` 和 `optim_step`、保存新权重的完整代码见[单步 SFT 示例](../examples/sft_from_public_checkpoint.py)。

### 恢复优化器

从包含优化器状态的 Train checkpoint 接着训练时，用 `service.create_training_client_from_state_with_optimizer(path=train_path)` 同时恢复模型权重和优化器状态。训练脚本从上次记录的步数和数据位置继续。[继续训练](https://docs.pytrio.com/guide/resume)

## 用公开 Sampler 推理

创建采样客户端时，将 `base_model` 和 `model_path` 替换为公开页显示的基础模型和 Sampler 路径。

```python
import pytrio as trio

service = trio.ServiceClient()
sampler = service.create_sampling_client(
    base_model="Qwen/Qwen3.5-4B",
    model_path="trio://RUN_ID/sampler_weights/NAME",
)
```

使用 OpenAI 兼容接口时，将同一条 Sampler 路径传给 `model`。

```python
import os
from openai import OpenAI

client = OpenAI(base_url="https://pytrio.com/api/openai/v1", api_key=os.environ["PYTRIO_API_KEY"])
reply = client.chat.completions.create(
    model="trio://RUN_ID/sampler_weights/NAME",
    messages=[{"role": "user", "content": "写一句话介绍长城。"}],
)
print(reply.choices[0].message.content)
```

已有 Train 时，在加载它的 trainer 上调用 `trainer.save_weights_for_sampler(name="for-inference").result().path` 即可取得用于推理的 Sampler 路径。[Train 转 Sampler](https://docs.pytrio.com/guide/advanced/train_to_sampler) · [OpenAI 兼容接口](https://docs.pytrio.com/guide/advanced/openai)
