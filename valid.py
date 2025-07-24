import torch
import torch.utils.data
import torch.backends.cudnn as cudnn

import numpy as np
from utils import utils
from utils import decode
#import editdistance
import Levenshtein





import torch
import numpy as np
import os


def validation_hybrid_Spike_Window_Decoding(model, criterion, evaluation_loader, converter, args, device):
    """
    使用Spike Window Decoding (SWD)算法来验证CTC分支的性能。
    """
    model.eval()

    total_loss = 0.0
    total_S, total_D, total_I = 0, 0, 0
    total_N = 0
    
    all_preds_str = []
    all_labels_str = []
    
    with torch.no_grad():
        for i, (images, raw_texts) in enumerate(evaluation_loader):
            batch_size = images.size(0)
            images = images.to(device)

            # 用于混合损失计算的标准设置
            targets_dict = converter.encode(raw_texts)
            for key, value in targets_dict.items():
                if isinstance(value, torch.Tensor):
                    targets_dict[key] = value.to(device)
            
            att_input_tokens = targets_dict['att_sos_targets']
            
            # --- 1. 模型前向传播 ---
            # 从CTC头获取完整的对数概率序列
            ctc_log_probs, attention_logits = model(images, tgt_tokens=att_input_tokens)
            
            # --- 2. Spike Window Decoding (SWD) 核心实现 ---
            # 此逻辑在解码前应用于CTC的输出。
            
            # 超参数：定义每个“尖峰”帧周围的窗口大小。
            # `window_size = 1` 对应论文中的 {0, ±1}，即包含“尖峰”帧本身、其左侧一个和右侧一个相邻帧。
            window_size = 1 

            # 按照标准，假定“空白”字符的索引为0。
            blank_index = 0
            
            # 找到每个时间步最可能的token的索引 (argmax)
            _, max_indices = ctc_log_probs.max(2) # 输出形状: (batch_size, sequence_length)

            # 识别“尖峰”帧：即预测的token不是“空白”token的帧 
            non_blank_spike_mask = (max_indices != blank_index)
            
            batch_final_indices = []
            for j in range(batch_size):
                # 找到当前样本中所有非空白“尖峰”帧的具体时间步索引
                spike_indices = non_blank_spike_mask[j].nonzero(as_tuple=False).squeeze(1)
                
                # 如果没有找到任何“尖峰”帧（例如，模型预测整个序列为空白），
                # 我们回退到对所有帧进行标准的贪心解码，以防止后续处理出错。
                if spike_indices.numel() == 0:
                    _, ctc_preds_indices = ctc_log_probs[j].unsqueeze(0).max(2)
                    batch_final_indices.append(ctc_preds_indices.squeeze(0))
                    continue

                # 使用set来自动处理重叠的窗口，正如论文中所述 
                # 这对应于构建窗口化的帧序列
                windowed_frame_indices = set()
                
                # 为每个“尖峰”帧，创建一个围绕它的窗口
                for spike_idx_tensor in spike_indices:
                    # 1. 在循环开始时，立刻将张量转换为Python整数
                    spike_idx = spike_idx_tensor.item()

                    # 2. 现在所有的计算都是在整数上进行的
                    start = max(0, spike_idx - window_size)
                    end = min(ctc_log_probs.size(1), spike_idx + window_size + 1)
                    
                    # 3. 'end' 此时必然是整数，直接使用即可，不再需要 .item()
                    windowed_frame_indices.update(range(start, end))
                
                # 对窗口内的索引进行排序，以保持原始的时间顺序
                sorted_window_indices = torch.tensor(sorted(list(windowed_frame_indices)), device=device)
                
                # 从原始的对数概率中，只选择我们构建的窗口内的帧
                # 这将创建一个用于最终解码的、更短的序列
                windowed_log_probs = ctc_log_probs[j, sorted_window_indices, :]
                
                # 在这个缩短的、窗口化的序列上执行贪心解码
                _, windowed_preds_indices = windowed_log_probs.max(1)
                batch_final_indices.append(windowed_preds_indices)

            # 将处理后的索引解码成字符串
            # 注意：您的converter.ctc_decode需要能处理一个包含不同长度张量的列表
            preds_str = converter.ctc_decode(batch_final_indices)
            
            # --- 3. 损失计算与评估指标聚合 ---
            # 损失函数依然在原始的、完整的输出上计算，以保证模型训练的正确性。
            model_outputs = (ctc_log_probs, attention_logits)
            T = ctc_log_probs.size(1)
            targets_dict['input_lengths'] = torch.full(
                size=(batch_size,), fill_value=T, dtype=torch.long, device=device
            )
            
            loss = criterion(model_outputs, targets_dict)
            total_loss += loss.item()

            all_preds_str.extend(preds_str)
            all_labels_str.extend(raw_texts)
            
    # --- 4. 最终评估指标计算 ---
    for pred, gt in zip(all_preds_str, all_labels_str):
        s, d, i = calculate_s_d_i_new(pred, gt)
        total_S += s
        total_D += d
        total_I += i
        total_N += len(gt)

    val_loss_avg = total_loss / len(evaluation_loader)
    
    # 计算字符识别率 (CR) 和 准确率 (AR)
    CR = (total_N - total_S - total_D) / float(total_N) if total_N > 0 else 0.0
    AR = (total_N - total_S - total_D - total_I) / float(total_N) if total_N > 0 else 0.0
    
    model.train()
    
    return val_loss_avg, AR, CR, all_preds_str, all_labels_str




def validation_hybrid(model, criterion, evaluation_loader, converter, args, device):
    model.eval()

    total_loss = 0.0
    total_S, total_D, total_I = 0, 0, 0
    total_N = 0
    
    all_preds_str = []
    all_labels_str = []
    
    with torch.no_grad():
        for i, (images, raw_texts) in enumerate(evaluation_loader):
            batch_size = images.size(0)
            images = images.to(device)

            targets_dict = converter.encode(raw_texts)
            for key, value in targets_dict.items():
                if isinstance(value, torch.Tensor):
                    targets_dict[key] = value.to(device)
            
            att_input_tokens = targets_dict['att_sos_targets']
            ctc_log_probs, attention_logits = model(images, tgt_tokens=att_input_tokens)
            
            model_outputs = (ctc_log_probs, attention_logits)
            T = ctc_log_probs.size(1)
            targets_dict['input_lengths'] = torch.full(
                size=(batch_size,), fill_value=T, dtype=torch.long, device=device
            )
            
            loss = criterion(model_outputs, targets_dict)
            total_loss += loss.item()

            _, ctc_preds_indices = ctc_log_probs.max(2)
            preds_str = converter.ctc_decode(ctc_preds_indices)
            
            all_preds_str.extend(preds_str)
            all_labels_str.extend(raw_texts)
    """with torch.no_grad():
        for i, (images, raw_texts) in enumerate(evaluation_loader):
            batch_size = images.size(0)
            images = images.to(device)
            
            # --- 1. 编码器只运行一次，获取所有需要的信息 ---
            ctc_log_probs, memory = model(images)

            # --- 2. 两位专家并行解码 ---
            # 2.1 CTC专家交卷 (贪心解码，非常快)
            _, ctc_preds_indices = ctc_log_probs.max(2)
            ctc_preds_batch = converter.ctc_decode(ctc_preds_indices)

            # 2.2 Attention专家逐一交卷，并立即进行融合
            for j in range(batch_size):
                single_memory = memory[j].unsqueeze(0)
                gt_text = raw_texts[j]
                
                # Attention专家用自己的束搜索解码
                attn_pred_ids = decode.attention_beam_search(model, single_memory, converter, device, beam_size=5)
                attn_pred_text = converter.att_decode([attn_pred_ids])[0]
                
                # 获取CTC专家的答案
                ctc_pred_text = ctc_preds_batch[j]
                
                # 进行CTC优先的简单融合
                final_pred_text = decode.fuse_ctc_priority(ctc_pred_text, attn_pred_text)
                
                all_preds_str.append(final_pred_text)
                all_labels_str.append(gt_text)"""
        
    for pred, gt in zip(all_preds_str, all_labels_str):
        s, d, i = calculate_s_d_i_new(pred, gt)
        total_S += s
        total_D += d
        total_I += i
        total_N += len(gt)

    val_loss_avg = total_loss / len(evaluation_loader)
    
    # 关键修正：这里的变量名现在与论文的定义完全对应
    
    # CR (Correct Rate) - 对应论文公式 (Nt - De - Se) / Nt
    CR = (total_N - total_S - total_D) / float(total_N) if total_N > 0 else 0.0
    
    # AR (Accuracy Rate) - 对应论文公式 (Nt - De - Se - Ie) / Nt,一般以AR为主
    AR = (total_N - total_S - total_D - total_I) / float(total_N) if total_N > 0 else 0.0
    
    model.train()
    
    # 返回与论文完全一致的 AR 和 CR
    return val_loss_avg, AR, CR, all_preds_str, all_labels_str



def calculate_s_d_i_new(pred_str, gt_str):
    """
    使用可靠的 Levenshtein 库的 opcodes 方法来精确计算 S, D, I。
    """
    s, d, i = 0, 0, 0

    # === 关键修正：正确解包5个值的元组 ===
    # 我们只关心第一个值 (操作类型 op)，其余4个值（索引）用 *_ 忽略掉
    # for op, _, _ in Levenshtein.opcodes(pred_str, gt_str): # 旧的错误代码
    for op, *rest in Levenshtein.opcodes(pred_str, gt_str): # 正确的代码
        if op == 'replace':
            s += 1
        elif op == 'delete':
            d += 1
        elif op == 'insert':
            i += 1
    return s, d, i


"""旧的validation
def validation(model, criterion, evaluation_loader, converter):
    # validation or evaluation with precise AR and CR metrics 
    
    # --- 初始化所有指标计数器 ---
    total_S, total_D, total_I = 0, 0, 0 # 替换、删除、插入总数
    total_N = 0                         # 真实标签总字符数
    correct_lines = 0                   # 完全正确的行数
    total_lines = 0                     # 总行数
    
    valid_loss = 0.0
    count = 0
    all_preds_str = []
    all_labels = []

    for i, (image_tensors, labels) in enumerate(evaluation_loader):
        batch_size = image_tensors.size(0)
        image = image_tensors.cuda()
        
        # --- 模型预测部分保持不变 ---
        text_for_loss, length_for_loss = converter.encode(labels)
        preds = model(image)
        preds = preds.float()
        preds_size = torch.IntTensor([preds.size(1)] * batch_size)
        preds = preds.permute(1, 0, 2).log_softmax(2)
        
        torch.backends.cudnn.enabled = False
        cost = criterion(preds, text_for_loss, preds_size, length_for_loss).mean()
        torch.backends.cudnn.enabled = True
        
        _, preds_index = preds.max(2)
        preds_index = preds_index.transpose(1, 0).contiguous().view(-1)
        preds_str = converter.decode(preds_index.data, preds_size.data)
        
        valid_loss += cost.item()
        count += 1
        
        all_preds_str.extend(preds_str)
        all_labels.extend(labels)

    # --- 使用精准定义计算新指标 ---
    total_lines = len(all_labels)
    for pred, gt in zip(all_preds_str, all_labels):
        # 计算 S, D, I
        s, d, i = calculate_s_d_i(pred, gt)
        total_S += s
        total_D += d
        total_I += i
        total_N += len(gt)

        # AR: 只有当 S, D, I 全为0时，才算整行正确
        if s == 0 and d == 0 and i == 0:
            correct_lines += 1

    val_loss = valid_loss / count
    
    # AR: 整行完全正确的比例
    AR = correct_lines / float(total_lines) if total_lines > 0 else 0
    
    # CR: 严格按照 (N - S - D) / N 公式计算
    CR = (total_N - total_S - total_D) / float(total_N) if total_N > 0 else 0
    
    # 返回新的指标 AR 和 CR
    return val_loss, AR, CR, all_preds_str, all_labels
"""

#旧的validation以CER和WER作为评价指标
"""
def validation(model, criterion, evaluation_loader, converter):
    #validation or evaluation

    norm_ED = 0
    norm_ED_wer = 0

    tot_ED = 0
    tot_ED_wer = 0

    valid_loss = 0.0
    length_of_gt = 0
    length_of_gt_wer = 0
    count = 0
    all_preds_str = []
    all_labels = []

    for i, (image_tensors, labels) in enumerate(evaluation_loader):
        batch_size = image_tensors.size(0)
        image = image_tensors.cuda()

        text_for_loss, length_for_loss = converter.encode(labels)

        preds = model(image)
        preds = preds.float()
        preds_size = torch.IntTensor([preds.size(1)] * batch_size)
        preds = preds.permute(1, 0, 2).log_softmax(2)

        torch.backends.cudnn.enabled = False
        cost = criterion(preds, text_for_loss, preds_size, length_for_loss).mean()
        torch.backends.cudnn.enabled = True

        _, preds_index = preds.max(2)
        preds_index = preds_index.transpose(1, 0).contiguous().view(-1)
        preds_str = converter.decode(preds_index.data, preds_size.data)
        valid_loss += cost.item()
        count += 1

        all_preds_str.extend(preds_str)
        all_labels.extend(labels)

        for pred_cer, gt_cer in zip(preds_str, labels):
            tmp_ED = editdistance.eval(pred_cer, gt_cer)
            if len(gt_cer) == 0:
                norm_ED += 1
            else:
                norm_ED += tmp_ED / float(len(gt_cer))
            tot_ED += tmp_ED
            length_of_gt += len(gt_cer)

        for pred_wer, gt_wer in zip(preds_str, labels):
            pred_wer = utils.format_string_for_wer(pred_wer)
            gt_wer = utils.format_string_for_wer(gt_wer)
            pred_wer = pred_wer.split(" ")
            gt_wer = gt_wer.split(" ")
            tmp_ED_wer = editdistance.eval(pred_wer, gt_wer)

            if len(gt_wer) == 0:
                norm_ED_wer += 1
            else:
                norm_ED_wer += tmp_ED_wer / float(len(gt_wer))

            tot_ED_wer += tmp_ED_wer
            length_of_gt_wer += len(gt_wer)

    val_loss = valid_loss / count
    CER = tot_ED / float(length_of_gt)
    WER = tot_ED_wer / float(length_of_gt_wer)

    return val_loss, CER, WER, preds_str, labels
"""