import argparse
import torch
from fastchat.utils import str_to_torch_dtype
from evaluation.mt_bench.eval import run_eval as run_eval_mt_bench
from evaluation.he_local.eval import run_eval as run_eval_human_eval
from evaluation.gsm8k.eval import run_eval as run_eval_gsm8k
from transformers import AutoTokenizer, AutoConfig
from llamacu.speculative.eagle import LLM_with_eagle

def eagle_forward(inputs, model, tokenizer, max_new_tokens, max_length, teminators):
    input_ids = inputs.input_ids.int()

    prefill_length = len(input_ids[0])
    max_new_tokens = min(max_new_tokens, max_length - prefill_length)
    
    # generate
    output_ids, accept_length_list, model_step, shortlist_size = model.generate(
        input_ids=input_ids,
        generation_length=max_new_tokens,
        teminators=teminators,
    )

    new_token = len(output_ids)
    return output_ids, new_token, model_step, accept_length_list, shortlist_size


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--eagle-path",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--eagle-num-iter",
        type=int,
        default=6,
    )
    parser.add_argument(
        "--eagle-tree-size",
        type=int,
        default=60,
    )
    parser.add_argument(
        "--memory-limit",
        type=float,
        default=0.8,
    )
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
    )
    parser.add_argument("--model-id", type=str, default="baseline-llama-3-70b-fp16")
    parser.add_argument(
        "--bench-name",
        type=str,
        default="mt_bench",
        help="The name of the benchmark question set.",
    )
    parser.add_argument(
        "--question-begin",
        type=int,
        help="A debug option. The begin index of questions.",
    )
    parser.add_argument(
        "--question-end",
        type=int,
        help="A debug option. The end index of questions."
    )
    parser.add_argument("--answer-file", type=str, help="The output answer file.")
    parser.add_argument(
        "--max-length",
        type=int,
        default=100000,
        help="The maximum length of the model input length.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1024,
        help="The maximum number of new generated tokens.",
    )
    parser.add_argument(
        "--num-choices",
        type=int,
        default=1,
        help="How many completion choices to generate.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="The temperature for eagle sampling.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float32", "float64", "float16", "bfloat16"],
        help="Override the default dtype. If not set, it will use float16 on GPU.",
    )
    parser.add_argument(
        "--chat-template",
        type=str,
        default="llama-2",
    )
    parser.add_argument(
        "--V",
        type=int,
        default=-1,
    )
    parser.add_argument(
        "--token2meta-path",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--num-meta-classes",
        type=int,
        default=2000,
    )
    parser.add_argument(
        "--topk-meta-classes",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--first-token-topk-meta-classes",
        type=int,
        default=1000,
    )
    parser.add_argument(
        "--using-meta-clf",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--using-ffn-meta-clf",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--ffn-meta-hidden-size",
        type=int,
        default=1024,
    )
    parser.add_argument(
        "--use-stream-priorities",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--calc-stream-priority",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--meta-stream-priority",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--use-profile",
        action="store_true",
        default=False,
    )

    args = parser.parse_args()

    if args.bench_name == "gsm8k":
        question_file = f"data/gsm8k/gsm8k/main"
    else:
        question_file = f"data/{args.bench_name}/question.jsonl"

    if args.answer_file:
        answer_file = args.answer_file
    else:
        answer_file = f"data/{args.bench_name}/model_answer/{args.model_id}.jsonl"

    print(f"Output to {answer_file}")
    
    config = AutoConfig.from_pretrained(args.model_path)
    max_length = min(args.max_length, config.max_position_embeddings)

    model = LLM_with_eagle(
        base_path=args.model_path,
        eagle_path=args.eagle_path,
        memory_limit=args.memory_limit,
        chunk_length=max_length,
        V=args.V if args.V != -1 else config.vocab_size,
        dtype=str_to_torch_dtype(args.dtype),
        cuda_graph=args.cuda_graph,
        num_iter=args.eagle_num_iter,
        tree_size=args.eagle_tree_size,
        num_meta_classes=args.num_meta_classes,
        topk_meta_classes=args.topk_meta_classes,
        first_token_topk_meta_classes=args.first_token_topk_meta_classes,
        using_meta_clf=args.using_meta_clf,
        using_ffn_meta_clf=args.using_ffn_meta_clf,
        ffn_meta_hidden_size=args.ffn_meta_hidden_size,
        use_stream_priorities=args.use_stream_priorities,
        calc_stream_priority=args.calc_stream_priority,
        meta_stream_priority=args.meta_stream_priority,
    )
    model.init_storage()
    if args.V != -1:
        with open(f'{args.eagle_path}/freq_{args.V}.pt', 'rb') as f:
            token_id_remap = torch.tensor(torch.load(f, weights_only=True), dtype=torch.int32, device="cpu")
        print(f'Load token_id_remap from {args.eagle_path}/freq_{args.V}.pt')
    else:
        token_id_remap = torch.arange(config.vocab_size, dtype=torch.int32, device="cpu")
    model._load("token_id_remap", token_id_remap, cls="eagle")
    if args.using_meta_clf:
        token_id2meta_id = torch.load(f'{args.token2meta_path}', weights_only=False)
        token_id2meta_id = token_id2meta_id.to(torch.int32) # the dtype of token_id2meta_id is int64, so we need to convert it to int32
        print(f'Load token_id2meta_id from {args.token2meta_path}, the number of clusters is {max(token_id2meta_id) + 1}')
        model._load("token_id2meta_id", token_id2meta_id, cls="eagle")
    model.load_from_hf()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    if "llama-3" in args.model_id or "llama_3" in args.model_id:
        teminators = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot_id|>")]
    else:
        teminators = [tokenizer.eos_token_id]

    if args.temperature > 0:
        do_sample = True
    else:
        do_sample = False
        
    if args.bench_name == "mt_bench" or args.bench_name == "spec_bench" or args.bench_name == "qa_bench" or args.bench_name == "sum_bench" or args.bench_name == "rag_bench" or args.bench_name == "math_bench" or args.bench_name == "conv_bench":
        run_eval = run_eval_mt_bench
    elif args.bench_name == "human_eval":
        run_eval = run_eval_human_eval
    elif args.bench_name == "gsm8k":
        run_eval = run_eval_gsm8k    
    else:
        raise ValueError(f"Unknown benchmark name: {args.bench_name}")
        
    run_eval(
        model=model,
        tokenizer=tokenizer,
        forward_func=eagle_forward,
        model_id=args.model_id,
        question_file=question_file,
        question_begin=args.question_begin,
        question_end=args.question_end,
        answer_file=answer_file,
        max_new_tokens=args.max_new_tokens,
        max_length=args.max_length,
        num_choices=args.num_choices,
        chat_template=args.chat_template,
        teminators=teminators,
        use_profile=args.use_profile,
    )
