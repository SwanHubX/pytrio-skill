# Harness RL · SWE-Gym

PyTRIO 可以用真实编码 harness 的多轮交互做强化学习。官方案例用 Qwen3.5-4B 驱动 Codex 修复 GitHub issue，Rondo-RL 组织 rollout 和评分，PyTRIO 负责采样并更新模型的 LoRA 权重。

## 从一次修复到一次更新

1. 对同一个 issue 启动多个独立的 Codex session。每次尝试使用自己的 Docker 容器和仓库副本，Codex 可以读文件、改代码和运行测试。
2. 将 harness 的模型请求发给 Rondo-RL 网关。网关按 session ID 归集每轮真实的输入 token、回复 token 和采样 logprobs。工具执行结果随下一轮输入返回模型。
3. 取出每次尝试留下的补丁并运行评分测试，得到 0 或 1 的 reward。在同一 issue 内减去组平均 reward，得到各次尝试的 advantage。
4. 将每次尝试的 advantage 分配给该次尝试中各轮的模型回复 token，屏蔽输入和工具输出。使用采样时记录的 logprobs，通过 PyTRIO 的 `importance_sampling` 更新策略。

复现时从官方案例的快速启动开始。先用 `rondo.rollout` 检查独立环境、逐轮记录和补丁评分，再用同一份配置运行 `rondo.train`。[官方教程](https://docs.pytrio.com/examples/agentic-rl/swegym) · [教程对应的配置与源码](https://github.com/KMnO4-zx/Rondo-RL/tree/ea532f5df3759ff4e1dec0976b62b71c9adb0ed2/examples/swegym_grpo)

## 先跑通一个小规模 rollout

按上面的固定版本检出 Rondo-RL，在其仓库根目录操作。案例使用支持 Docker 的 x86_64 Linux（glibc），依赖 uv、Node.js 22 和 npm。宿主机登录 PyTRIO，由网关访问远程采样服务。各个 Codex 容器用独立的 session ID 访问同一网关，以便把并发请求归回对应的修复尝试。

```bash
uv sync --frozen
uv run trio login
PYTHONPATH=src uv run python -m rondo.harness

example=examples/swegym_grpo
uv run --with 'swegym @ git+https://github.com/SWE-Gym/SWE-Bench-Package.git@16dd480cce9b27bf111a362d280881c6def5d2a7' \
  python "$example/prepare.py" --limit 8
cp "$example/config.yaml" "$example/small.yaml"
```

在 `small.yaml` 中设置 `tasks: tasks.py` 和 `steps: 2`。默认的 `tasks_240.py` 会检查是否有 240 道不同的题。使用在线实验记录时先运行 `uv run swanlab login`，也可以将配置里的 `swanlab.mode` 设为 `offline`。

```bash
PYTHONPATH=src uv run python -m rondo.rollout "$example/small.yaml" --sessions 4
```

默认每步取 4 道题，上面的命令对每题独立尝试 4 次。打开运行目录中的 `step-*/`，选一次尝试，对照逐轮工具调用、最终 diff 和评分测试输出。确认补丁能被独立评分后，再用 `PYTHONPATH=src uv run python -m rondo.train "$example/small.yaml"` 启动训练。`--sessions 4` 只对这次 rollout 生效，训练的组大小由 YAML 的 `sessions_per_task` 决定。

## 从 harness 请求构造 Datum

在网关采样时保留每轮的 prompt token ID、回复 token ID 和逐 token 的旧策略 logprob。换自己的 harness 时，先检查一次带工具调用的真实请求，确认回复 ID 和 logprob 等长。磁盘上 `*.trace.jsonl` 的 `response_tokens` 是数量，训练所需的 ID 在网关的 `Session.requests` 中。

- **连续对话**：逐个比较 token ID。若下一轮 prompt 以「上一轮 prompt + 上一轮回复」开头，就只追加新增的工具结果等上下文，以及本轮回复。这样前一轮生成的工具调用只贡献一次训练信号。
- **上下文压缩或分支**：若前缀不匹配，用当前请求的完整 prompt 开新链。旧链保留已有回复，新链中的摘要作为输入。同一次修复可以产生多个 Datum，它们共享该 session 的 advantage。
- **右移对齐**：每条链用 `tokens[:-1]` 作输入，`tokens[1:]` 作 `target_tokens`。按目标位置填写旧 `logprobs` 和 `advantages`。预测工具输出时两项填 0，预测模型生成的第一个回复 token 时就要填入它的采样 logprob 和本次 advantage。

## 如何评分和更新

评分器从工作目录提取 diff，在同镜像的新容器中应用补丁并运行任务测试。逐项核对 `FAIL_TO_PASS` 与 `PASS_TO_PASS`，全部指定测试均出现且状态为 `PASSED` 或 `XFAIL` 才得 1 分。达到 50 次模型调用上限时，已有补丁仍送评；整个 harness 触及 40 分钟超时则记 0 分。排查时分别看 session 结束原因和补丁得分。

按 issue 计算 `advantage = reward - mean(issue_rewards)`。例如同题 4 次尝试仅一次成功，则成功轨迹的所有回复 token 得到 +0.75，其余轨迹得到 −0.25。全对或全错的组没有相对训练信号。若整批都没有可训练样本，跳过更新。

非空 batch 复用网关记录的采样 logprob。训练前向会用当前策略重新计算目标 token 的概率，完成反向后再更新 LoRA。下一步 rollout 使用更新后的采样权重。

```python
await (await trainer.forward_backward_async(data, loss_fn="importance_sampling"))
await (await trainer.optim_step_async(trio.AdamParams(learning_rate=cfg.lr)))
```

## 评测与排查

用 `prepare.py --split validation` 准备评测清单，复制任务脚本并将其输入改为 `tasks.validation.jsonl`。让评测 YAML 指向该脚本，固定任务集合、harness 配置和每题尝试次数。用 `rondo.rollout` 评基座，再加 `--checkpoint` 传入 `checkpoints.jsonl` 中的 sampler 权重 URI 评训练后的模型。

| 看到的现象 | 先检查什么 |
|---|---|
| session 提前结束，但 reward 为 1 | 查看结束原因和评分测试输出。达到调用次数上限的 session 可能已留下正确补丁。 |
| 一道题多次 rollout 都没有更新 | 核对同题各次 reward。若全部为 0，先用标准补丁验证评分环境；若全部为 1，各次 advantage 也都是 0。 |
| 一次修复产生多个训练样本 | 检查相邻请求的实际 token 前缀。上下文压缩可以合法地产生多条链，按同一个 session 关联最终 reward。 |
| pass@16 持平，avg@16 上升 | 分别统计至少成功一次的题数和全部尝试中的成功次数。案例中第 30、60 步都解出 9/15 题，通过的尝试从 60/240 增至 76/240。 |
