import torch

import os
import re
import json
import valid
import argparse
from utils import utils
from utils import option
from utils import decode
from data import dataset
from model import HTR_VT
from collections import OrderedDict
from train import HybridLoss
from valid import validation_hybrid
from valid import validation_hybrid_Spike_Window_Decoding
from functools import partial
from model.HTR_VT import HTRHybridModel
from tqdm import tqdm
#旧的main函数
"""
def main():

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    args.save_dir = os.path.join(args.out_dir, args.exp_name)
    os.makedirs(args.save_dir, exist_ok=True)
    logger = utils.get_logger(args.save_dir)
    logger.info(json.dumps(vars(args), indent=4, sort_keys=True))

    model = HTR_VT.create_model(nb_cls=args.nb_cls, img_size=args.img_size[::-1])

    pth_path = args.save_dir + '/best_CR.pth'
    #pth_path = args.save_dir + '/best_AR.pth'
    logger.info('loading HWR checkpoint from {}'.format(pth_path))

    ckpt = torch.load(pth_path, map_location='cpu')
    model_dict = OrderedDict()
    pattern = re.compile('module.')

    for k, v in ckpt['state_dict_ema'].items():
        if re.search("module", k):
            model_dict[re.sub(pattern, '', k)] = v
        else:
            model_dict[k] = v

    model.load_state_dict(model_dict, strict=True)
    model = model.cuda()

    logger.info('Loading test loader...')
    train_dataset = dataset.myLoadDS(args.train_data_list, args.data_path, args.img_size)

    test_dataset = dataset.myLoadDS(args.test_data_list, args.data_path, args.img_size, ralph=train_dataset.ralph)
    test_loader = torch.utils.data.DataLoader(test_dataset,
                                              batch_size=args.val_bs,
                                              shuffle=False,
                                              pin_memory=True,
                                              num_workers=args.num_workers)

    converter = utils.CTCLabelConverter(train_dataset.ralph.values())
    criterion = torch.nn.CTCLoss(reduction='none', zero_infinity=True).to(device)

    model.eval()
    with torch.no_grad():
        val_loss, val_ar, val_cr, preds, labels = valid.validation(model,
                                                                     criterion,
                                                                     test_loader,
                                                                     converter)

    logger.info(
        f'Test. loss : {val_loss:0.3f} \t AR : {val_ar:0.4f} \t CR : {val_cr:0.4f} ')
"""

def main():
    # 读取命令行参数
    args = option.get_args_parser()
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    # 保存目录
    args.save_dir = os.path.join(args.out_dir, args.exp_name)
    os.makedirs(args.save_dir, exist_ok=True)
    logger = utils.get_logger(args.save_dir)
    logger.info(json.dumps(vars(args), indent=4, sort_keys=True))

    # 动态初始化模型和Converter
    print('Loading train dataset to build vocabulary for model creation...')
    train_dataset_for_vocab = dataset.myLoadDS(args.train_data_list, args.data_path, args.img_size)
    converter = utils.HybridLabelConverter(character=train_dataset_for_vocab.ralph.values(), pad_id=0)
    actual_vocab_size = len(converter.char_list)
    print(f"Vocabulary size loaded: {actual_vocab_size}")

    # 创建模型
    model = HTRHybridModel(
        vocab_size=actual_vocab_size,
        img_size=args.img_size[::-1],
        # 在这里填入您模型需要的其他参数，例如：
        embed_dim=768, 
        depth=4, 
        num_heads=6
    )

    # 加载训练好的模型
    #pth_path = os.path.join(args.save_dir, args.checkpoint_name)
    pth_path = args.save_dir + '/best_AR.pth'
    print(f"Loading checkpoint: {pth_path}")

    checkpoint = torch.load(pth_path, map_location='cpu')
    state_dict = checkpoint.get('state_dict_ema', checkpoint['model'])

    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v

    model.load_state_dict(new_state_dict, strict=True)
    model = model.to(device)

    # 加载测试集数据
    print(f"Loading test data from: {args.test_data_list}")
    test_dataset = dataset.myLoadDS(args.test_data_list, args.data_path, args.img_size, ralph=train_dataset_for_vocab.ralph)
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=args.val_bs, shuffle=False,  # 使用val_bs
        pin_memory=True, num_workers=0,
        collate_fn=partial(dataset.SameTrCollate, args=args, is_training=False)
    )
    
    dummy_criterion = HybridLoss(ctc_weight=0.3, blank_id=converter.blank_id, ignore_index=converter.pad_id)
    
    print("\n--- Running Final Evaluation on Test Set ---")
    """
    test_loss, test_ar, test_cr, _, _ = validation_hybrid(
        model,
        dummy_criterion,
        test_loader,
        converter,
        args,
        device  # 传递原始args
    )"""
    #测试spike windows
    test_loss, test_ar, test_cr, _, _ = validation_hybrid_Spike_Window_Decoding(
        model,
        dummy_criterion,
        test_loader,
        converter,
        args,
        device  # 传递原始args
    )

    # 记录测试结果
    #logger = utils.get_logger(os.path.join(args.save_dir, 'test_run.log'))
    logger.info("-" * 40)
    logger.info("--- FINAL TEST RESULTS ---")
    logger.info(f"  Test Loss            : {test_loss:.4f} (For reference only)")
    logger.info(f"  Accuracy Rate (AR)   : {test_ar:.4f}")
    logger.info(f"  Correctness Rate (CR): {test_cr:.4f}")
    logger.info("-" * 40)
    
    # 打印到屏幕
    print("-" * 40)
    print("--- FINAL TEST RESULTS ---")
    print(f"  Accuracy Rate (AR)   : {test_ar:.4f}")
    print(f"  Correctness Rate (CR): {test_cr:.4f}")
    print("-" * 40)

"""
    print("\n--- Running Final Evaluation on Test Set using Joint Beam Search ---")
    all_preds_str, all_labels_str = [], []

    with torch.no_grad():
        for i, (images, raw_texts) in enumerate(tqdm(test_loader,desc="Testing")):
            batch_size = images.size(0)
            images = images.to(device)

            # --- 1. 编码器只运行一次 ---
            ctc_log_probs, memory = model(images)
            
            # --- 2. 两位专家各自给出Top-K候选列表 ---
            ctc_probs = torch.exp(ctc_log_probs)
            ctc_candidates_batch = decode.ctc_beam_search_decoder_py(ctc_probs, converter, beam_size=5)

            for j in range(batch_size):
                single_memory = memory[j].unsqueeze(0)
                gt_text = raw_texts[j]
                
                ctc_candidates = ctc_candidates_batch[j]
                attn_candidates = decode.attention_beam_search(model, single_memory, converter, device, beam_size=5)
                
                # --- 3. 进行Top-K融合仲裁 ---
                final_pred_text = decode.top_k_fusion(ctc_candidates, attn_candidates)
                
                all_preds_str.append(final_pred_text)
                all_labels_str.append(gt_text)

    # --- 计算并记录测试结果 ---
    total_lines = len(all_labels_str)
    total_S, total_D, total_I, total_N = 0, 0, 0, 0
    for pred, gt in zip(all_preds_str, all_labels_str):
        s, d, i = valid.calculate_s_d_i_new(pred, gt)
        total_S += s
        total_D += d
        total_I += i
        total_N += len(gt)

    # === 关键修正：严格按照您提供的公式计算 AR 和 CR ===
    # CR (Correctness Rate)
    test_cr = (total_N - total_S - total_D) / float(total_N) if total_N > 0 else 0.0
    
    # AR (Accuracy Rate) - 对应论文公式 (Nt - De - Se - Ie) / Nt
    test_ar = (total_N - total_S - total_D - total_I) / float(total_N) if total_N > 0 else 0.0
    
    # 记录到日志文件
    logger.info("-" * 40)
    logger.info("--- FINAL TEST RESULTS (Two-Pass Rescoring) ---")
    logger.info(f"  Accuracy Rate (AR)   : {test_ar:.4f}")
    logger.info(f"  Correctness Rate (CR): {test_cr:.4f}")
    logger.info("-" * 40)
    
    # 打印到屏幕
    print("-" * 40)
    print("--- FINAL TEST RESULTS (Two-Pass Rescoring) ---")
    print(f"  Accuracy Rate (AR)   : {test_ar:.4f}")
    print(f"  Correctness Rate (CR): {test_cr:.4f}")
    print("-" * 40)
"""



    



if __name__ == '__main__':
    main()





"""旧的主函数入口
if __name__ == '__main__':
    args = option.get_args_parser()
    main()
"""
