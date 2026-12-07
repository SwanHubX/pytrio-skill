# 使用 trio CLI

运行 `trio --version` 查看 SDK 版本，`trio <子命令> --help` 查看参数。以下示例使用 PyTRIO 0.2.11。[CLI 总览](https://docs.pytrio.com/api/cli/trio)

## 身份、工作区和模型

| 任务 | 命令 | 如何读结果 |
|---|---|---|
| 登录或退出 | `trio login`、`trio logout` | 登录保存当前 profile 的凭据，退出时清除。CI 可直接设置 `PYTRIO_API_KEY`，需要保存到 profile 时执行 `trio login --yes`。 |
| 查看当前身份 | `trio --format json status` | 显示通过认证的用户、Workspace 和 profile。 |
| 切换环境 | `trio profile list`、`trio profile show`、`trio profile use dev` | list/show 读取本地配置，use 切换或创建 profile。0.2.11 将旧的 `trio env` 替换为 `trio profile`。 |
| 选择模型 | `trio --format json model list` | 从 `supported_models` 读取模型名、最大上下文，以及 `training.available`、`sampling.available`。按名称筛选可用 `trio model list --name qwen`。 |

## Checkpoint 和文件

- `trio checkpoint list --limit 10` 列出当前 Workspace 最多 10 个训练 run 下的权重。指定 run 用 `trio checkpoint list --run-id RUN_ID`。JSON 输出按 `runs[].checkpoints[]` 分组，其中 `checkpoint_type` 为 `training`（Train）或 `sampler`（Sampler）。
- `trio --format json checkpoint info CHECKPOINT_ID` 查看权重和来源 run。`trio checkpoint download CHECKPOINT_ID -o ./weights.tar` 用权重 ID 下载。`trio checkpoint delete CHECKPOINT_ID` 删除指定权重。
- `trio file upload requests.jsonl` 返回 `file_id`。用 `trio file list`、`trio file info FILE_ID` 查询文件，`trio file download FILE_ID -o ./requests.jsonl` 下载，`trio file delete FILE_ID` 删除。

## 用 JSONL 做批量推理

在 `requests.jsonl` 中每行放一个请求，用 `custom_id` 对应输入和输出。将 `body.model` 填为当前可采样的模型 ID 或可用的 Sampler 权重路径。

```jsonl
{"custom_id":"eval-001","method":"POST","url":"/v1/chat/completions","body":{"model":"Qwen/Qwen3.5-4B","messages":[{"role":"user","content":"写一句话介绍长城。"}],"max_tokens":64}}
```

```bash
trio --format json batch create --file requests.jsonl
# 把返回的 batch_id 填入下面两条命令
trio --format json batch info BATCH_ID
# 任务发布结果文件后执行
trio batch download BATCH_ID -o ./results
```

已上传的文件可直接用 `trio batch create FILE_ID` 提交。下载结果包括已生成的输出文件和错误文件，均为 JSONL。输入格式错误可在 `batch info` 的 `validation_errors` 中查看行号。提交时连接中断，可用 `trio batch list` 查找刚才的任务。取消任务用 `trio batch cancel BATCH_ID`。[Batch API 指南](https://docs.pytrio.com/guide/advanced/batch)

## 在脚本中调用

`--format json` 或 `--format csv` 放在子命令之前。支持它们的有 `status`、`model list`、`checkpoint list/info` 和全部 `file`、`batch` 子命令。登录、退出、profile 操作和 checkpoint 下载、删除使用文本输出。

解析 stdout，诊断信息从 stderr 读取。退出码 `0` 表示成功，`1` 表示认证、网络或服务操作失败，`2` 表示参数或交互用法错误。在非交互终端执行需要确认的操作（例如删除 checkpoint 或取消 batch）时，显式传入 `--yes`。
