import torch
import argparse
from datasets import load_dataset
from transformers import GPT2TokenizerFast

from load_model import load_model
import sampling

def main():
    parser = argparse.ArgumentParser(description="Evaluate SEDD on the 50 held-out s1K Test Samples")
    # 填入你跑完训练后生成的 outputs 目录里的最新文件夹路径
    parser.add_argument("--model_path", required=True, type=str, help="Path to your trained checkpoint dir")
    parser.add_argument("--steps", type=int, default=512, help="Sampling steps (higher = better quality, slower)")
    parser.add_argument("--num_samples", type=int, default=5, help="只测前几道题（全部测完填 50）")
    args = parser.parse_args()

    # 1. 强制对齐训练时的序列长度
    SEQ_LEN = 2048 
    device = torch.device('cuda')
    
    print("🚀 正在加载 tokenizer 和模型权重...")
    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    model, graph, noise = load_model(args.model_path, device)
    model.eval() # 极其重要：切断 Dropout 等训练行为

    # 2. 严谨复刻 data.py 的切分逻辑，把那 50 道盲测题原封不动地抓出来
    print("📦 正在拉取 s1K 数据集并提取 Test 集...")
    dataset = load_dataset("simplescaling/s1K-1.1")
    # 必须使用一模一样的 seed=42，保证抽出来的是同一批题
    test_data = dataset["train"].train_test_split(test_size=50, seed=42)["test"]

    # 3. 开始自动化阅卷循环
    print(f"\n========================================================")
    print(f"🎯 开始执行盲测评估，计划抽取 {args.num_samples} 道题...")
    print(f"========================================================\n")

    for idx, example in enumerate(test_data):
        if idx >= args.num_samples:
            break
            
        question = example.get("question", "")
        ground_truth = example.get("solution", "")
        
        # 组装我们规定的 SFT 格式
        prompt_text = f"<|user|>\n{question}\n<|assistant|>\n"
        
        input_ids = tokenizer(prompt_text).input_ids
        input_locs = list(range(len(input_ids)))
        
        # 准备张量并移至 GPU
        input_ids_tensor = torch.tensor(input_ids, device=device)[None]

        # 闭包：强制覆写序列前 N 个 Token 为我们的题目
        def proj_fun(x):
            x[:, input_locs] = input_ids_tensor
            return x
            
        # 实例化采样器 (batch_size=1)
        sampling_fn = sampling.get_pc_sampler(
            graph, noise, (1, SEQ_LEN), 'analytic', args.steps, device=device, proj_fun=proj_fun
        )

        print(f"▶️  [题目 {idx+1}/{args.num_samples}] 正在生成推导过程... (步数: {args.steps})")
        
        # 执行扩散逆向生成！
        with torch.no_grad():
            samples = proj_fun(sampling_fn(model))
            
        generated_text = tokenizer.decode(samples[0])
        
        # 截取 <|assistant|> 之后模型自己生成的内容
        try:
            model_answer = generated_text.split("<|assistant|>\n")[1].replace("<|endoftext|>", "").strip()
        except IndexError:
            model_answer = generated_text # 如果截取失败，打印全部
            
        print("\n" + "-"*40 + f" 📝 第 {idx+1} 题详情 " + "-"*40)
        print(f"❓ 【问题】:\n{question}\n")
        print(f"🤖 【模型生成的思维链】:\n{model_answer}\n")
        print(f"✅ 【真实的参考答案】:\n{ground_truth}\n")
        print("-" * 100 + "\n")

if __name__=="__main__":
    main()
