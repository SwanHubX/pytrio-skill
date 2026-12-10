"""从公开的 Train 或 Sampler checkpoint 加载权重，用一条问答做一次 SFT 更新。

使用 pytrio>=0.2.12，适用于带 chat template 的文本模型。使用自己的 PyTRIO 凭据运行：

    python sft_from_public_checkpoint.py 'trio://RUN_ID/training_states/NAME' \
        --prompt '工单里用哪个词标记修复完成？' --answer '已修复'
    python sft_from_public_checkpoint.py 'trio://RUN_ID/sampler_weights/NAME' --prompt '工单状态？' --answer '已修复'
"""

import argparse

import numpy as np
import pytrio as trio


def make_datum(tokenizer, question: str, answer: str) -> trio.Datum:
    prompt_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_tokens = tokenizer.encode(prompt_text, add_special_tokens=False)
    answer_tokens = tokenizer.encode(answer, add_special_tokens=False)
    if not prompt_tokens or not answer_tokens:
        raise ValueError("问题模板和回答都必须包含 token")
    if tokenizer.eos_token_id is not None:
        answer_tokens.append(tokenizer.eos_token_id)

    tokens = prompt_tokens + answer_tokens
    # 预测首个回答 token 的位置在 prompt 的最后一个 token。
    weights = [0.0] * (len(prompt_tokens) - 1) + [1.0] * len(answer_tokens)
    return trio.Datum(
        model_input=trio.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": np.asarray(tokens[1:], dtype=np.int64),
            "weights": np.asarray(weights, dtype=np.float32),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="从公开 Train 或 Sampler 权重做一次单样本 SFT")
    parser.add_argument("checkpoint_path", help="公开详情页复制的 Train 或 Sampler 权重路径（trio://…）")
    parser.add_argument("--prompt", required=True, help="用户问题")
    parser.add_argument("--answer", required=True, help="期望的 assistant 回答")
    args = parser.parse_args()
    if not args.checkpoint_path.startswith("trio://"):
        parser.error("请从公开权重详情页复制 trio:// 权重路径")
    if not args.prompt.strip() or not args.answer.strip():
        parser.error("--prompt 和 --answer 都需要提供文本")

    service = trio.ServiceClient()
    trainer = service.create_training_client_from_state(
        path=args.checkpoint_path,
        display_name="public-checkpoint-sft",
        description="从公开权重开始，用一条问答做一次 SFT 更新。",
    )
    datum = make_datum(trainer.get_tokenizer(), args.prompt, args.answer)
    trainer.forward_backward([datum], loss_fn="cross_entropy").result()
    trainer.optim_step(trio.AdamParams(learning_rate=1e-5)).result()

    print("Train:", trainer.save_state(name="sft-step-1").result().path, flush=True)
    print("Sampler:", trainer.save_weights_for_sampler(name="sft-step-1-sampler").result().path)


if __name__ == "__main__":
    main()
