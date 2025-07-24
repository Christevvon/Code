import torch
import torch.distributed as dist
from torch.distributions.uniform import Uniform

import os
import re
import sys
import math
import logging
from copy import deepcopy
from collections import OrderedDict

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def randint(low, high):
    return int(torch.randint(low, high, (1, )))


def rand_uniform(low, high):
    return float(Uniform(low, high).sample())


def get_logger(out_dir):
    logger = logging.getLogger('Exp')
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

    file_path = os.path.join(out_dir, "run.log")
    file_hdlr = logging.FileHandler(file_path)
    file_hdlr.setFormatter(formatter)

    strm_hdlr = logging.StreamHandler(sys.stdout)
    strm_hdlr.setFormatter(formatter)

    logger.addHandler(file_hdlr)
    logger.addHandler(strm_hdlr)
    return logger


def update_lr_cos(nb_iter, warm_up_iter, total_iter, max_lr, optimizer, min_lr=1e-7):

    if nb_iter < warm_up_iter:
        current_lr = max_lr * (nb_iter + 1) / (warm_up_iter + 1)
    else:
        current_lr = min_lr + (max_lr - min_lr) * 0.5 * (1. + math.cos(math.pi * nb_iter / (total_iter - warm_up_iter)))

    for param_group in optimizer.param_groups:
        param_group["lr"] = current_lr

    return optimizer, current_lr

"""
class CTCLabelConverter(object):
    def __init__(self, character):
        dict_character = list(character)
        self.dict = {}
        for i, char in enumerate(dict_character):
            self.dict[char] = i + 1
        if len(self.dict) == 87:     # '[' and ']' are not in the test set but in the training and validation sets.
            self.dict['['], self.dict[']'] = 88, 89
        self.character = ['[blank]'] + dict_character

    def encode(self, text):
        length = [len(s) for s in text]
        text = ''.join(text)
        text = [self.dict[char] for char in text]

        return (torch.IntTensor(text).to(device), torch.IntTensor(length).to(device))

    def decode(self, text_index, length):
        texts = []
        index = 0

        for l in length:
            t = text_index[index:index + l]
            char_list = []
            for i in range(l):
                if t[i] != 0 and (not (i > 0 and t[i - 1] == t[i])) and t[i]<len(self.character):
                    char_list.append(self.character[t[i]])
            text = ''.join(char_list)

            texts.append(text)
            index += l
        return texts
"""
#添加了UNK，并解决keyerror这个问题
class CTCLabelConverter(object):
    """
    一个修正版的、能够处理OOV字符的CTC标签转换器。
    它接收一个不含特殊字符的列表，并自动添加[blank]和<UNK>。
    """
    def __init__(self, character):
        # 1. 接收从训练集统计出的、不含特殊字符的列表
        corpus_character = list(character)
        
        # 2. 定义并添加我们需要的特殊字符
        self.character = ['[blank]', '<UNK>'] + corpus_character

        # 3. 创建字符到ID的映射字典
        # [blank] -> 0, <UNK> -> 1, 语料中的第一个字符 -> 2, 以此类推
        self.dict = {char: i for i, char in enumerate(self.character)}
        
        # 4. 保存<UNK>字符对应的ID，方便在encode时使用
        self.unk_id = self.dict['<UNK>']

        # 5. 移除了原有的硬编码逻辑，因为<UNK>提供了更通用的解决方案
        # if len(self.dict) == 87: ... 这部分不再需要

    def encode(self, text_batch):
        """
        将一批文本字符串安全地编码为ID序列。
        这个方法现在可以处理包含OOV字符的文本了。
        """
        length = [len(s) for s in text_batch]
        
        encoded_ids = []
        # 将批次中的所有字符串连接起来统一处理
        full_text = ''.join(text_batch)

        for char in full_text:
            # 关键修改：使用 .get() 方法安全地查找ID
            # 如果char存在于字典中，就返回它的ID
            # 如果char不存在（是OOV字符），就返回我们预设的unk_id
            char_id = self.dict.get(char, self.unk_id)
            encoded_ids.append(char_id)

        return (torch.IntTensor(encoded_ids).to(device), torch.IntTensor(length).to(device))

    def decode(self, text_index, length):
        """
        将ID序列解码为文本字符串，此部分无需修改。
        """
        texts = []
        index = 0
        for l in length:
            t = text_index[index:index + l]
            char_list = []
            for i in range(l):
                # CTC解码规则：忽略blank (ID=0) 和连续重复的字符
                if t[i] != 0 and (not (i > 0 and t[i - 1] == t[i])):
                    # 检查索引有效性
                    if t[i] < len(self.character):
                        # 如果模型预测出<UNK> (ID=1)，这里也能正确解码出来
                        char_list.append(self.character[t[i]])
            text = ''.join(char_list)
            texts.append(text)
            index += l
        return texts


#一个可以处理CTC和Attention解码器的Converter
class HybridLabelConverter(object):
    """
    一个混合标签转换器，能够同时为CTC和Attention模型准备数据。
    """
    def __init__(self, character, pad_id=0):
        """
        Args:
            character (list or str): 从训练集中统计出的所有不重复的普通字符。
            pad_id (int): 用于填充的token ID，通常与blank_id一致。
        """
        # 1. 定义所有特殊字符
        self.char_list = ['<blank>', '<unk>', '<sos>', '<eos>'] + list(character)
        
        # 2. 创建字符到ID的映射
        self.char2id = {char: i for i, char in enumerate(self.char_list)}
        
        # 3. 创建ID到字符的映射，用于解码
        self.id2char = {i: char for i, char in enumerate(self.char_list)}
        
        # 4. 保存特殊字符的ID，方便使用
        self.blank_id = self.char2id['<blank>']
        self.unk_id = self.char2id['<unk>']
        self.sos_id = self.char2id['<sos>']
        self.eos_id = self.char2id['<eos>']
        
        # 确保 blank_id 和 pad_id 一致
        if self.blank_id != pad_id:
            # 这是一个重要的假设，因为CTC的blank和Attention的padding通常共享同一个ID (0)
            # 如果不一致，你需要更复杂的padding处理
            raise ValueError(f"CTC blank_id ({self.blank_id}) must be same as pad_id ({pad_id})")
        self.pad_id = pad_id

    def encode(self, text_batch):
        """
        将一批原始文本字符串编码为CTC和Attention都需要的数据格式。

        Args:
            text_batch (list): 一批次的文本字符串，例如 ['hello', 'world']

        Returns:
            dict: 一个包含所有编码后信息的字典。
        """
        # --- CTC 编码 ---
        ctc_targets = []
        for text in text_batch:
            # CTC 目标只包含普通字符的ID
            text_ids = [self.char2id.get(char, self.unk_id) for char in text]
            ctc_targets.append(torch.LongTensor(text_ids))

        # 将CTC目标列表合并成一个tensor，并用pad_id填充
        ctc_padded_targets = torch.nn.utils.rnn.pad_sequence(
            ctc_targets, batch_first=True, padding_value=self.pad_id
        )
        # 计算每个CTC目标的真实长度
        ctc_target_lengths = torch.LongTensor([len(t) for t in ctc_targets])


        # --- Attention 编码 ---
        att_targets_sos = [] # 用于模型输入的序列 (<sos>...<eos>)
        att_targets_eos = [] # 用于计算损失的目标序列 (...<eos><pad>)

        for text in text_batch:
            # 为每个文本添加 <sos> 和 <eos>
            text_ids_sos = [self.sos_id] + [self.char2id.get(char, self.unk_id) for char in text] + [self.eos_id]
            text_ids_eos = [self.char2id.get(char, self.unk_id) for char in text] + [self.eos_id]
            
            att_targets_sos.append(torch.LongTensor(text_ids_sos))
            att_targets_eos.append(torch.LongTensor(text_ids_eos))
            
        # 填充Attention序列
        att_padded_sos = torch.nn.utils.rnn.pad_sequence(
            att_targets_sos, batch_first=True, padding_value=self.pad_id
        )
        att_padded_eos = torch.nn.utils.rnn.pad_sequence(
            att_targets_eos, batch_first=True, padding_value=self.pad_id
        )
        
        # 创建Attention的padding mask，在padding的位置为True
        att_padding_mask = (att_padded_sos == self.pad_id)

        return {
            'ctc_targets': ctc_padded_targets,
            'target_lengths': ctc_target_lengths,
            'att_sos_targets': att_padded_sos,
            'att_eos_targets': att_padded_eos,
            'att_padding_mask': att_padding_mask,
        }

    def ctc_decode(self, ctc_preds):
        """
        使用CTC规则解码。
        Args:
            ctc_preds (torch.Tensor): CTC模型的输出 (B, T)
        """
        decoded_texts = []
        for pred in ctc_preds:
            char_list = []
            for i, char_id in enumerate(pred):
                char_id = char_id.item()
                # 规则1: 忽略 blank
                # 规则2: 忽略连续重复的字符
                if char_id != self.blank_id and (i == 0 or char_id != pred[i - 1].item()):
                    char_list.append(self.id2char.get(char_id, ''))
            decoded_texts.append("".join(char_list))
        return decoded_texts

    def att_decode(self, att_preds):
        decoded_texts = []
        for pred in att_preds: # pred 是一個ID列表, e.g., [10, 25, 4]
            char_list = []
            for char_id in pred:
                # 核心修正：在解碼時，不僅要忽略<eos>和<pad>，也要忽略<sos>
                if char_id in [self.sos_id, self.eos_id, self.pad_id]: # <--- 在這裡加上 self.sos_id
                    # 如果遇到<eos>或<pad>，就停止
                    if char_id != self.sos_id:
                        break
                else:
                    char_list.append(self.id2char.get(char_id, ''))
            decoded_texts.append("".join(char_list))
        return decoded_texts



class Averager(object):
    def __init__(self):
        self.reset()

    def add(self, v):
        count = v.data.numel()
        v = v.data.sum()
        self.n_count += count
        self.sum += v

    def reset(self):
        self.n_count = 0
        self.sum = 0

    def val(self):
        res = 0
        if self.n_count != 0:
            res = self.sum / float(self.n_count)
        return res


class Metric(object):
    def __init__(self, name=''):
        self.name = name
        self.sum = torch.tensor(0.).double()
        self.n = torch.tensor(0.)

    def update(self, val):
        rt = val.clone()
        dist.all_reduce(rt, op=dist.ReduceOp.SUM)
        rt /= dist.get_world_size()
        self.sum += rt.detach().cpu().double()
        self.n += 1

    @property
    def avg(self):
        return self.sum / self.n.double()


class ModelEma:
    def __init__(self, model, decay=0.9999, device='', resume=''):
        self.ema = deepcopy(model)
        self.ema.eval()
        self.decay = decay
        self.device = device
        if device:
            self.ema.to(device=device)
        self.ema_has_module = hasattr(self.ema, 'module')
        if resume:
            self._load_checkpoint(resume)
        for p in self.ema.parameters():
            p.requires_grad_(False)

    def _load_checkpoint(self, checkpoint_path, mapl=None):
        checkpoint = torch.load(checkpoint_path,map_location=mapl)
        assert isinstance(checkpoint, dict)
        if 'state_dict_ema' in checkpoint:
            new_state_dict = OrderedDict()
            for k, v in checkpoint['state_dict_ema'].items():
                if self.ema_has_module:
                    name = 'module.' + k if not k.startswith('module') else k
                else:
                    name = k
                new_state_dict[name] = v
            self.ema.load_state_dict(new_state_dict)
            print("=> Loaded state_dict_ema")
        else:
            print("=> Failed to find state_dict_ema, starting from loaded model weights")

    def update(self, model, num_updates=-1):
        needs_module = hasattr(model, 'module') and not self.ema_has_module
        if num_updates >= 0:
            _cdecay = min(self.decay, (1 + num_updates) / (10 + num_updates))
        else:
            _cdecay = self.decay

        with torch.no_grad():
            msd = model.state_dict()
            for k, ema_v in self.ema.state_dict().items():
                if needs_module:
                    k = 'module.' + k
                model_v = msd[k].detach()
                if self.device:
                    model_v = model_v.to(device=self.device)
                ema_v.copy_(ema_v * _cdecay + (1. - _cdecay) * model_v)


def format_string_for_wer(str):
    str = re.sub('([\[\]{}/\\()\"\'&+*=<>?.;:,!\-—_€#%°])', r' \1 ', str)
    str = re.sub('([ \n])+', " ", str).strip()
    return str