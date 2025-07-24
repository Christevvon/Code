import torch
import torch.utils.data
from collections import OrderedDict
import os
import json
import argparse
from functools import partial

# 确保导入我们所有的自定义模块
from utils import utils
from data import dataset
from model.HTR_VT import HTRHybridModel  # 导入新的混合模型
from utils.utils import HybridLabelConverter # 导入新的Converter

def main():
    parser = argparse.ArgumentParser(description="Inference script for HTRHybridModel")
    
    # --- 1. 扩展命令行参数 ---
    # 我们需要从命令行获取所有必要的路径和配置
    parser.add_argument('--exp_name', type=str, required=True, help='Name of the experiment to test.')
    parser.add_argument('--out_dir', type=str, default='./output', help='Directory where experiments are saved.')
    parser.add_argument('--data_list', default='/home/djy/New-HTR-VT/HTR-VT-main/data/tkhmth2000/val.ln',type=str, required=True, help='Path to the data list file for inference (e.g., val.ln or test.ln).')
    
    # 添加必要的训练时参数，以便正确构建模型和数据加载器
    parser.add_argument('--train_data_list', default='/home/djy/New-HTR-VT/HTR-VT-main/data/tkhmth2000/train.ln',type=str, required=True, help='Path to the training data list file (to build vocab).')
    parser.add_argument('--data_path', default='/home/djy/New-HTR-VT/HTR-VT-main/data/tkhmth2000/lines',type=str, required=True, help='Root path to the line images folder.')
    parser.add_argument('--img_size', default=[512, 64], type=int, nargs='+', help='Image size [width, height].')
    
    parser.add_argument('--checkpoint_name', type=str, default='best_AR.pth', help='Name of the checkpoint file.')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for inference.')
    
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # --- 2. 移除对 args.json 的依赖，直接使用传入的参数 ---
    args.save_dir = os.path.join(args.out_dir, args.exp_name) # 手动构建 save_dir

    print("--- Running Inference with following args ---")
    print(json.dumps(vars(args), indent=4))

    # --- 动态初始化模型 (逻辑保持不变) ---
    train_dataset_for_vocab = dataset.myLoadDS(args.train_data_list, args.data_path, args.img_size)
    converter = HybridLabelConverter(character=train_dataset_for_vocab.ralph.values(), pad_id=0)
    actual_vocab_size = len(converter.char_list)
    print(f"Vocabulary size loaded: {actual_vocab_size}")

    model = HTRHybridModel(
        vocab_size=actual_vocab_size,
        img_size=args.img_size[::-1],
        embed_dim=768, depth=4, num_heads=6
    )
    
    # --- 加载权重 (逻辑保持不变) ---
    pth_path = os.path.join(args.save_dir, args.checkpoint_name)
    print(f"Loading checkpoint: {pth_path}")
    
    checkpoint = torch.load(pth_path, map_location='cpu')
    state_dict = checkpoint.get('state_dict_ema', checkpoint['model'])
    
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v
        
    model.load_state_dict(new_state_dict, strict=True)
    model = model.to(device)
    model.eval()

    # --- 准备推理数据 (逻辑保持不变) ---
    inference_dataset = dataset.myLoadDS(args.data_list, args.data_path, args.img_size, ralph=train_dataset_for_vocab.ralph)
    inference_loader = torch.utils.data.DataLoader(
        inference_dataset, batch_size=args.batch_size, shuffle=False,
        pin_memory=True, num_workers=0, collate_fn=partial(dataset.SameTrCollate, args=args,is_training=False)
    )
    
    print("\n--- Starting Inference ---")
    
    # --- 批量推理并输出结果 (逻辑保持不变) ---
    with torch.no_grad():
        for i, (images, raw_texts) in enumerate(inference_loader):
            images = images.to(device)
            ctc_log_probs, _ = model(images)
            _, preds_indices = ctc_log_probs.max(2)
            preds_str = converter.ctc_decode(preds_indices)
            
            print("-" * 80)
            print(f"--- Batch {i+1} ---")
            for gt, pred in zip(raw_texts, preds_str):
                print(f"GT  : {gt}")
                print(f"PRED: {pred}\n")

    print("--- Inference Finished ---")

if __name__ == '__main__':
    main()