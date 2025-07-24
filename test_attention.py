import torch
import torch.utils.data
from collections import OrderedDict
import os
import json
import argparse
from functools import partial
import torch.nn.functional as F

# 确保导入我们所有的自定义模块
from utils import utils
from data import dataset
from model.HTR_VT import HTRHybridModel
from utils.utils import HybridLabelConverter

# --------------------------------------------------------------------------------
# 核心组件: Attention专用束搜索解码器
# --------------------------------------------------------------------------------
def attention_beam_search(model, memory, converter, device, beam_size=5, max_len=100):
    """
    一个【仅Attention】的束搜索解码器，返回最佳结果的ID序列。
    """
    model.eval()
    beams = [(0.0, [converter.sos_id])]
    
    for _ in range(max_len):
        new_beams = []
        any_beam_still_running = False
        for score, seq in beams:
            if seq[-1] == converter.eos_id:
                new_beams.append((score, seq))
                continue
            any_beam_still_running = True
            tgt_tensor = torch.LongTensor([seq]).to(device)
            att_logits = model.attention_decoder(tgt_tensor, memory)
            att_log_probs = F.log_softmax(att_logits[:, -1], dim=1)
            topk_log_probs, topk_indices = att_log_probs.topk(beam_size)
            for i in range(beam_size):
                token_id = topk_indices[0, i].item()
                token_log_prob = topk_log_probs[0, i].item()
                new_seq = seq + [token_id]
                new_score = score + token_log_prob
                new_beams.append((new_score, new_seq))
        if not any_beam_still_running:
            break
        new_beams.sort(key=lambda x: x[0], reverse=True)
        beams = new_beams[:beam_size]
        
    best_seq = beams[0][1]
    return best_seq

# --------------------------------------------------------------------------------
# 主诊断函数
# --------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Diagnostic Script for the Attention Decoder")
    parser.add_argument('--exp_name', type=str, required=True, help='Name of the experiment to test.')
    parser.add_argument('--data_list', type=str, required=True, help='Path to the validation/test data list file.')
    args, unknown = parser.parse_known_args()
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # --- 智能加载配置 ---
    args.out_dir = './output'
    args.save_dir = os.path.join(args.out_dir, args.exp_name)
    config_path = os.path.join(args.save_dir, 'args.json')
    
    print(f"--- Loading full config from {config_path} ---")
    with open(config_path, 'r') as f:
        train_args = argparse.Namespace(**json.load(f))

    # --- 动态初始化模型和Converter ---
    print('Loading train dataset to build vocabulary...')
    train_dataset_for_vocab = dataset.myLoadDS(train_args.train_data_list, train_args.data_path, train_args.img_size)
    converter = HybridLabelConverter(character=train_dataset_for_vocab.ralph.values(), pad_id=0)
    actual_vocab_size = len(converter.char_list)
    print(f"Vocabulary size loaded: {actual_vocab_size}")

    model = HTRHybridModel(vocab_size=actual_vocab_size, img_size=train_args.img_size[::-1])
    
    # --- 加载模型权重 ---
    pth_path = os.path.join(args.save_dir, 'best_AR.pth')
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

    # --- 准备数据加载器 ---
    print(f"Loading data from: {args.data_list}")
    dataset_to_test = dataset.myLoadDS(args.data_list, train_args.data_path, train_args.img_size, ralph=train_dataset_for_vocab.ralph)
    test_loader = torch.utils.data.DataLoader(
        dataset_to_test, batch_size=8, # batch_size可以设大一点
        shuffle=False, pin_memory=True, num_workers=0,
        collate_fn=partial(dataset.SameTrCollate, args=train_args, is_training=False)
    )
    
    # --- 执行诊断 ---
    print("\n--- Running Diagnosis on Attention Decoder ---")

    with torch.no_grad():
        for i, (images, raw_texts) in enumerate(test_loader):
            print(f"--- Batch {i+1} ---")
            images = images.to(device)
            batch_size = images.size(0)

            _, memory = model(images)
            
            for j in range(batch_size):
                single_memory = memory[j].unsqueeze(0)
                gt_text = raw_texts[j]
                
                # 只调用Attention束搜索
                attn_pred_ids = attention_beam_search(model, single_memory, converter, device, beam_size=5)
                pred_str = converter.att_decode([attn_pred_ids])[0]
                
                print(f"GT  : {gt_text}")
                print(f"PRED: {pred_str}\n")

if __name__ == '__main__':
    main()