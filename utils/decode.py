# 可以放在 valid.py 或一个新的 utils/decode.py 文件中
import torch
import torch.nn.functional as F
import numpy as np
import Levenshtein
from collections import defaultdict

def fuse_ctc_priority(text_ctc, text_attn):
    """
    一个以CTC为基准、Attention为辅助的融合函数。
    """
    # 使用 Levenshtein.opcodes 进行对齐，注意顺序：attn -> ctc
    opcodes = Levenshtein.opcodes(text_attn, text_ctc)
    
    fused_text = ""
    for op, i1, i2, j1, j2 in opcodes:
        if op == 'equal':
            # 相同部分，直接采纳
            fused_text += text_attn[i1:i2]
        elif op == 'replace':
            # 冲突部分，听CTC的
            fused_text += text_ctc[j1:j2]
        elif op == 'delete':
            # Attention有，CTC没有 -> 删掉 (听CTC的)
            pass
        elif op == 'insert':
            # Attention没有，CTC有 -> 加上 (听CTC的)
            fused_text += text_ctc[j1:j2]
            
    return fused_text


def top_k_fusion(ctc_candidates, attn_candidates, rank_weight=1.0, reward_bonus=1.0):
    """
    实现您PPT中提出的Top-K融合与重排序策略。

    Args:
        ctc_candidates (list): CTC的候选列表，格式为 [('文本A', score_A), ...]
        attn_candidates (list): Attention的候选列表，格式同上。
        rank_weight (float): 排名得分的权重。
        reward_bonus (float): “英雄所见 Protokoll”的奖励分。
    """
    final_scores = defaultdict(float)
    
    # 为了方便查找，将列表转为字典
    ctc_map = {text: score for text, score in ctc_candidates}
    attn_map = {text: score for text, score in attn_candidates}
    
    # 收集所有不重复的候选文本
    all_candidates_texts = set(ctc_map.keys()) | set(attn_map.keys())
    
    # 1. 基础得分：我们以Attention的基础分为主，因为它通常包含更丰富的上下文信息
    for text in all_candidates_texts:
        # 使用 .get(text, -100) 提供一个很大的负数作为默认值
        final_scores[text] = attn_map.get(text, -100.0)

    # 2. 排名得分：排名越前，得分越高。这里用一个简单的线性衰减。
    for i, (text, _) in enumerate(ctc_candidates):
        rank_score = rank_weight * (len(ctc_candidates) - i) / len(ctc_candidates)
        final_scores[text] += rank_score

    for i, (text, _) in enumerate(attn_candidates):
        rank_score = rank_weight * (len(attn_candidates) - i) / len(attn_candidates)
        final_scores[text] += rank_score
        
    # 3. 奖励得分
    for text in all_candidates_texts:
        if text in ctc_map and text in attn_map:
            # 如果两个模型都推荐了，给予奖励分
            final_scores[text] += reward_bonus

    if not final_scores:
        return ctc_candidates[0][0] if ctc_candidates else ""
        
    # 选出总分最高的
    best_candidate = max(final_scores.items(), key=lambda x: x[1])[0]
    return best_candidate



def attention_beam_search(model, memory, converter, device, beam_size=5, max_len=100):
    """
    一个【仅Attention】的束搜索解码器，返回Top-K个候选结果及其对数概率分数。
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
        
    final_beams = []
    for score, seq in beams:
        if seq[-1] == converter.eos_id:
            text = converter.att_decode([seq])[0]
            final_beams.append((text, score)) # 返回 (文本, 对数概率)
            
    return final_beams



def score_sequence_with_attention(model, memory, sequence_ids, converter, device):
    """使用Attention解码器为一个完整的ID序列评分。"""
    if not sequence_ids: return -float('inf')
    tgt_in = torch.LongTensor([[converter.sos_id] + sequence_ids]).to(device)
    tgt_out = torch.LongTensor([sequence_ids + [converter.eos_id]]).to(device)
    att_logits = model.attention_decoder(tgt_in, memory)
    att_log_probs = F.log_softmax(att_logits, dim=2)
    score = torch.gather(att_log_probs, 2, tgt_out.unsqueeze(2)).squeeze(-1).sum()
    return score.item()


def ctc_beam_search_decoder_py(probs, converter, beam_size=5):
    """
    纯Python实现的CTC束搜索解码器，返回Top-K候选及其对数概率分数。
    """
    B, T, C = probs.shape
    probs = probs.cpu().numpy()
    all_beams = []

    for b in range(B):
        beams = {(): 1.0}
        for t in range(T):
            new_beams = defaultdict(float)
            top_indices = np.argsort(probs[b, t, :])[-beam_size:]
            for prefix_tuple, prob in beams.items():
                prefix_list = list(prefix_tuple)
                for char_idx in top_indices:
                    new_prefix_list = prefix_list.copy()
                    if char_idx == converter.blank_id: pass
                    elif len(new_prefix_list) > 0 and char_idx == new_prefix_list[-1]: pass
                    else: new_prefix_list.append(char_idx)
                    new_prefix_tuple = tuple(new_prefix_list)
                    new_beams[new_prefix_tuple] += (prob * probs[b, t, char_idx])
            sorted_beams = sorted(new_beams.items(), key=lambda x: x[1], reverse=True)
            beams = dict(sorted_beams[:beam_size])
            
        sample_beams_scored = []
        for prefix_tuple, prob in beams.items():
            text = converter.att_decode([list(prefix_tuple)])[0]
            # 返回 (文本, 对数概率) 的元组，对数概率在计算中更稳定
            score = np.log(prob) if prob > 0 else -float('inf')
            sample_beams_scored.append((text, score))
        all_beams.append(sample_beams_scored)
        
    return all_beams


def ctc_prefix_score(log_probs, prefix, blank_id=0):
    """
    计算一个前缀序列在CTC输出下的对数概率。
    """
    T, C = log_probs.shape
    prefix_len = len(prefix)

    prefix_with_blanks = [blank_id] * (2 * prefix_len + 1)
    for i in range(prefix_len):
        prefix_with_blanks[2 * i + 1] = prefix[i]
    
    len_prime = len(prefix_with_blanks)

    alpha = torch.full((T, len_prime), -float('inf'), device=log_probs.device)
    
    alpha[0, 0] = log_probs[0, blank_id]
    if prefix_len > 0:
        alpha[0, 1] = log_probs[0, prefix_with_blanks[1]]

    for t in range(1, T):
        for s in range(len_prime):
            current_char = prefix_with_blanks[s]
            prev_alpha = alpha[t-1, s]
            if s > 0:
                prev_alpha = torch.logaddexp(prev_alpha, alpha[t-1, s-1])
            if s > 1 and current_char != blank_id and current_char == prefix_with_blanks[s-2]:
                prev_alpha = torch.logaddexp(prev_alpha, alpha[t-1, s-2])
            alpha[t, s] = prev_alpha + log_probs[t, current_char]

    if prefix_len == 0:
        final_score = alpha[-1, 0]
    else:
        final_score = torch.logaddexp(alpha[-1, -1], alpha[-1, -2])
        
    return final_score.item()


# 可以放在 valid.py 或一个新的 utils/decode.py 文件中

def ctc_driven_joint_beam_search(model, image, converter, beam_size=5, ctc_weight=0.5, max_len=100):
    """
    对单个图像执行CTC驱动的CTC/Attention联合束搜索。

    Args:
        model: 您的 HTRHybridModel 模型。
        image: 单个图像的Tensor (C, H, W)。
        converter: 您的 HybridLabelConverter 实例。
        beam_size (int): 束搜索的宽度。
        ctc_weight (float): CTC分数在总分中的权重。
        max_len (int): 生成文本的最大长度。

    Returns:
        list: 最终识别出的最佳ID序列。
    """
    model.eval()
    device = image.device

    # 1. 编码器只运行一次
    ctc_log_probs_full, memory = model(image.unsqueeze(0))
    ctc_log_probs_single = ctc_log_probs_full.squeeze(0) # (T, C)
    T, C = ctc_log_probs_single.shape
    
    # 2. 初始化束
    # 格式: {prefix_tuple: (ctc_score, att_score)}
    # 我们用元组作为键，因为列表不能做字典的键
    beams = {(): (0.0, 0.0)} # 初始时只有一个空前缀
    
    # 3. 时间同步循环 (Time-synchronous loop)
    for t in range(T):
        new_beams = {}
        
        # 获取当前时间步的CTC最高概率的k个token
        topk_log_probs, topk_indices = ctc_log_probs_single[t].topk(beam_size)
        
        for prefix_tuple, (ctc_score, att_score) in beams.items():
            prefix_list = list(prefix_tuple)
            
            for i in range(beam_size):
                token_id = topk_indices[i].item()
                token_log_prob = topk_log_probs[i].item()
                
                new_prefix_list = prefix_list.copy()
                
                # CTC解码逻辑：
                # 如果是blank，前缀不变
                if token_id == converter.blank_id:
                    pass
                # 如果和最后一个字符相同，前缀不变
                elif len(new_prefix_list) > 0 and token_id == new_prefix_list[-1]:
                    pass
                # 否则，将新token加入前缀
                else:
                    new_prefix_list.append(token_id)

                new_prefix_tuple = tuple(new_prefix_list)
                
                # --- 核心区别：只有在形成新前缀时，才计算Attention分数 ---
                # 如果前缀发生了变化，我们需要重新计算Attention分数
                if new_prefix_tuple not in beams and new_prefix_tuple not in new_beams:
                    if not new_prefix_list: # 如果是空列表
                         new_att_score = 0.0
                    else:
                        tgt_tensor = torch.LongTensor([[converter.sos_id] + new_prefix_list]).to(device)
                        att_logits = model.attention_decoder(tgt_tensor, memory)
                        att_log_probs = F.log_softmax(att_logits, dim=2)
                        
                        # 计算整个序列的Attention得分
                        new_att_score = 0.0
                        for step in range(len(new_prefix_list)):
                            new_att_score += att_log_probs[0, step, new_prefix_list[step]].item()
                else:
                    # 如果前缀没变，直接继承旧的Attention分数
                    new_att_score = att_score
                
                # 更新CTC分数，并累加到新束中
                new_ctc_score = ctc_score + token_log_prob
                
                # 使用 logaddexp 安全地合并具有相同前缀的路径的分数
                if new_prefix_tuple not in new_beams:
                    new_beams[new_prefix_tuple] = (-float('inf'), -float('inf'))
                
                prev_ctc, _ = new_beams[new_prefix_tuple]
                merged_ctc_score = np.logaddexp(prev_ctc, new_ctc_score)
                
                new_beams[new_prefix_tuple] = (merged_ctc_score, new_att_score)

        # 4. 剪枝：计算联合分数并保留最好的k个
        # joint_score = ctc_score * ctc_weight + att_score * (1 - ctc_weight)
        # 为了避免数值下溢，我们直接在log域操作
        # log(joint_score) = log(w1*p1 + w2*p2) -> 无法直接简化
        # 所以我们先转回概率域，再加权，再转回log域，但这很复杂
        # 实际工程中，通常直接在log域进行线性加权:
        joint_scores = {
            prefix: ctc_s * ctc_weight + att_s * (1 - ctc_weight)
            for prefix, (ctc_s, att_s) in new_beams.items()
        }
        
        # 排序并剪枝
        sorted_beams = sorted(joint_scores.items(), key=lambda x: x[1], reverse=True)[:beam_size]
        
        # 将剪枝后的结果放回beams，准备下一次迭代
        beams = {prefix: new_beams[prefix] for prefix, score in sorted_beams}

    # 5. 返回最终的最佳序列
    # 循环结束后，分数最高的那个前缀就是我们的最终结果
    if not beams:
        return []
    
    best_prefix_tuple = max(beams, key=lambda p: beams[p][0] * ctc_weight + beams[p][1] * (1-ctc_weight))
    return list(best_prefix_tuple)



def joint_beam_search(model, image, converter, beam_size=5, ctc_weight=0.5, max_len=100):
    """
    对单个图像执行Attention驱动的CTC/Attention联合束搜索。
    """
    model.eval()
    device = image.device

    ctc_log_probs_full, memory = model(image.unsqueeze(0))
    ctc_log_probs_single = ctc_log_probs_full.squeeze(0)
    
    beams = [(0.0, [converter.sos_id])]
    
    for _ in range(max_len):
        new_beams = []
        for score, seq in beams:
            if seq[-1] == converter.eos_id:
                new_beams.append((score, seq))
                continue

            tgt_tensor = torch.LongTensor([seq]).to(device)
            att_logits = model.attention_decoder(tgt_tensor, memory)
            att_log_probs = F.log_softmax(att_logits[:, -1], dim=1)
            topk_log_probs, topk_indices = att_log_probs.topk(beam_size)
            
            for i in range(beam_size):
                token_id = topk_indices[0, i].item()
                token_log_prob = topk_log_probs[0, i].item()
                new_seq = seq + [token_id]
                att_score = score + token_log_prob

                ctc_prefix = [tok for tok in new_seq if tok not in [converter.sos_id, converter.eos_id]]
                ctc_score = ctc_prefix_score(ctc_log_probs_single, ctc_prefix, blank_id=converter.blank_id)
                
                joint_score = (1 - ctc_weight) * att_score + ctc_weight * ctc_score
                new_beams.append((joint_score, new_seq))

        new_beams.sort(key=lambda x: x[0], reverse=True)
        beams = new_beams[:beam_size]
        
        if all(b[1][-1] == converter.eos_id for b in beams):
            break
            
    best_seq = beams[0][1]
    final_seq = [tok for tok in best_seq if tok not in [converter.sos_id, converter.eos_id]]
    return final_seq