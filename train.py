import torch
import torch.nn as nn
import torch.utils.data
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

import subprocess
import os
import json
import valid
from utils import utils
from utils import sam
from utils import option
from data import dataset
from model import HTR_VT
from functools import partial
from valid import validation_hybrid


def compute_loss(args, model, image, batch_size, criterion, text, length):
    preds = model(image, args.mask_ratio, args.max_span_length, use_masking=True)
    preds = preds.float()
    preds_size = torch.IntTensor([preds.size(1)] * batch_size).cuda()
    preds = preds.permute(1, 0, 2).log_softmax(2)

    torch.backends.cudnn.enabled = False
    loss = criterion(preds, text.cuda(), preds_size, length.cuda()).mean()
    torch.backends.cudnn.enabled = True
    return loss

#联合CTC和Attention解码器训练的loss
class HybridLoss(nn.Module):
    """
    一个混合损失函数，结合了CTC损失和Attention的交叉熵损失。
    """
    def __init__(self, ctc_weight=0.3, blank_id=0, ignore_index=-100):
        """
        Args:
            ctc_weight (float): CTC损失在总损失中的权重 (λ).
            blank_id (int): CTC中的blank字符的ID.
            ignore_index (int): 在计算Attention损失时需要忽略的token ID (通常是padding).
        """
        super().__init__()
        if not 0 < ctc_weight < 1:
            raise ValueError("ctc_weight must be between 0 and 1.")
            
        self.ctc_weight = ctc_weight
        
        # 1. 实例化CTC损失函数
        # zero_infinity=True 是一个好习惯，可以防止因为输入序列过短而导致的无限大损失
        self.ctc_loss = nn.CTCLoss(blank=blank_id, reduction='mean', zero_infinity=True)

        # 2. 实例化Attention的交叉熵损失函数
        self.attention_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, model_outputs, targets):
        """
        Args:
            model_outputs (tuple): 来自混合模型的输出 (ctc_log_probs, attention_logits).
            targets (dict): 包含所有真实标签的字典.
        """
        ctc_log_probs, attention_logits = model_outputs
        
        # --- 计算CTC损失 ---
        # `nn.CTCLoss` 要求 log_probs 的形状为 (T, B, C)，T是时间步/序列长度
        # 我们的模型输出通常是 (B, T, C)，所以需要调换一下维度
        ctc_log_probs_permuted = ctc_log_probs.permute(1, 0, 2)
        
        # 从targets字典中获取CTC所需的所有信息
        ctc_targets = targets['ctc_targets']
        input_lengths = targets['input_lengths']
        target_lengths = targets['target_lengths']
        
        loss_ctc = self.ctc_loss(ctc_log_probs_permuted, ctc_targets, input_lengths, target_lengths)

        # --- 计算Attention损失 ---
        # 真实标签 (目标序列)
        att_targets = targets['att_eos_targets']
        
        # 关键修正：将模型预测的logits与目标对齐
        # 我们去掉模型预测的最后一个时间步，因为它对应输入<eos>之后的结果，无需计算损失
        attention_logits_aligned = attention_logits[:, :-1, :]
        
        # 获取对齐后的尺寸
        b, l, c = attention_logits_aligned.shape
        
        # 现在，两个张量的元素总数应该是匹配的了
        loss_att = self.attention_loss(
            attention_logits_aligned.reshape(b * l, c), 
            att_targets.reshape(b * l)
        )
        
        # --- 结合两种损失 ---
        total_loss = self.ctc_weight * loss_ctc + (1 - self.ctc_weight) * loss_att
        
        return total_loss

def main():
    args = option.get_args_parser()
    torch.manual_seed(args.seed)

    # 【改动点】1. 定义device，使代码更灵活
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    args.save_dir = os.path.join(args.out_dir, args.exp_name)
    os.makedirs(args.save_dir, exist_ok=True)

    logger = utils.get_logger(args.save_dir)
    logger.info("="*20 + "  STARTING TRAINING  " + "="*20)
    logger.info(json.dumps(vars(args), indent=4, sort_keys=True))
    
    config_path = os.path.join(args.save_dir, 'args.json')
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=4)
    logger.info(f"Configuration saved to {config_path}")

    try:
        commit_hash = subprocess.check_output(['git', 'rev-parse', 'HEAD']).strip().decode('utf-8')
        git_info = {'commit_hash': commit_hash}
        git_info_path = os.path.join(args.save_dir, 'git_info.json')
        with open(git_info_path, 'w') as f:
            json.dump(git_info, f, indent=4)
        logger.info(f"Git commit hash {commit_hash} saved to {git_info_path}")
    except Exception as e:
        logger.warning(f"Could not save git info: {e}")


    writer = SummaryWriter(args.save_dir)

    logger.info('Loading train dataset to build vocabulary...')
    train_dataset = dataset.myLoadDS(args.train_data_list, args.data_path, args.img_size)
    
    # 从您的代码库导入，确保路径正确
    from utils.utils import HybridLabelConverter
    converter = HybridLabelConverter(character=train_dataset.ralph.values(), pad_id=0)
    
    actual_vocab_size = len(converter.char_list)
    logger.info(f'Dynamically set vocabulary size to: {actual_vocab_size}')
    
    from model.HTR_VT import HTRHybridModel # 确保路径正确
    model = HTRHybridModel(
        vocab_size=actual_vocab_size,
        img_size=args.img_size[::-1],
        embed_dim=768, 
        depth=4, 
        num_heads=6
    )

    total_param = sum(p.numel() for p in model.parameters())
    logger.info('total_param is {}'.format(total_param))
    
    model.train()
    model = model.to(device) # 【改动点】使用device变量
    model_ema = utils.ModelEma(model, args.ema_decay)
    
    logger.info('Creating data loaders...')
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.train_bs, shuffle=True,
                                               pin_memory=True, num_workers=args.num_workers,
                                               collate_fn=partial(dataset.SameTrCollate, args=args,is_training=True))
    train_iter = dataset.cycle_data(train_loader)

    val_dataset = dataset.myLoadDS(args.val_data_list, args.data_path, args.img_size, ralph=train_dataset.ralph)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=args.val_bs, shuffle=False,
                                             pin_memory=True, num_workers=args.num_workers)

    optimizer = sam.SAM(model.parameters(), sam.CautiousAdamW, lr=1e-7, betas=(0.9, 0.99), weight_decay=args.weight_decay)
    #optimizer = sam.SAM(model.parameters(), torch.optim.AdamW, lr=1e-7, betas=(0.9, 0.99), weight_decay=args.weight_decay)
    criterion = HybridLoss(ctc_weight=0.3, blank_id=converter.blank_id, ignore_index=converter.pad_id)

    best_ar, best_cr = 0.0, 0.0
    train_loss = 0.0

    # --- 【改动点】2. 初始化早停策略所需变量 ---
    early_stopping_patience = 20  # 设置耐心上限
    patience_counter = 0          # 初始化耐心计数器

    #### ---- train & eval ---- ####
    for nb_iter in range(1, args.total_iter + 1):
        model.train()
        optimizer, current_lr = utils.update_lr_cos(nb_iter, args.warm_up_iter, args.total_iter, args.max_lr, optimizer)
        optimizer.zero_grad()
        
        batch = next(train_iter)
        images = batch[0].to(device) # 【改动点】使用device变量
        raw_texts = batch[1]
        batch_size = images.size(0)

        targets_dict = converter.encode(raw_texts)
        for key, value in targets_dict.items():
            if isinstance(value, torch.Tensor):
                targets_dict[key] = value.to(device) # 【改动点】使用device变量
        att_input_tokens = targets_dict['att_sos_targets']
        
        def closure():
            ctc_log_probs, attention_logits = model(images, tgt_tokens=att_input_tokens)
            model_outputs = (ctc_log_probs, attention_logits)
            
            T = ctc_log_probs.size(1) 
            targets_dict['input_lengths'] = torch.full(size=(batch_size,), fill_value=T, dtype=torch.long, device=device) # 【改动点】
            
            loss = criterion(model_outputs, targets_dict)
            loss.backward()
            return loss

        loss = closure()
        optimizer.first_step(zero_grad=True)
        closure()
        optimizer.second_step(zero_grad=True)
        
        model_ema.update(model, num_updates=nb_iter / 2)
        train_loss += loss.item()

        if nb_iter % args.print_iter == 0:
            train_loss_avg = train_loss / args.print_iter
            logger.info(f'Iter : {nb_iter} \t LR : {current_lr:0.5f} \t training loss : {train_loss_avg:0.5f} \t ')
            writer.add_scalar('./Train/lr', current_lr, nb_iter)
            writer.add_scalar('./Train/train_loss', train_loss_avg, nb_iter)
            train_loss = 0.0

        if nb_iter % args.eval_iter == 0:
            # 确保使用我们之前修正过的 validation_hybrid 函数
            val_loss, val_ar, val_cr, _, _ = validation_hybrid(
                model_ema.ema,
                criterion,
                val_loader,
                converter,
                args,
                device # 【改动点】传入device
            )

            writer.add_scalar('./VAL/AR', val_ar, nb_iter)
            writer.add_scalar('./VAL/CR', val_cr, nb_iter)
            writer.add_scalar('./VAL/val_loss', val_loss, nb_iter)

            logger.info(f'Val. loss : {val_loss:0.3f} \t AR : {val_ar:0.4f} \t CR : {val_cr:0.4f} \t ')
            
            # --- 【改动点】3. 核心早停逻辑 ---
            if val_ar > best_ar:
                logger.info(f'AR improved from {best_ar:.4f} to {val_ar:.4f}!!! Saving best model.')
                best_ar = val_ar
                # 当性能提升时，重置耐心计数器
                patience_counter = 0
                
                checkpoint = {
                    'model': model.state_dict(), 'state_dict_ema': model_ema.ema.state_dict(),
                    'optimizer': optimizer.state_dict(),
                }
                torch.save(checkpoint, os.path.join(args.save_dir, 'best_AR.pth'))
            else:
                # 当性能没有提升时，增加耐心计数器
                if nb_iter >20000:
                    patience_counter += 1
                    logger.info(f"AR did not improve. Patience: {patience_counter}/{early_stopping_patience}")

            # 如果需要，可以保留对best_cr的保存逻辑，但它不影响早停
            if val_cr > best_cr:
                best_cr = val_cr
                torch.save(checkpoint, os.path.join(args.save_dir, 'best_CR.pth'))

            writer.add_scalar('./VAL/bestAR', best_ar, nb_iter)

            # 检查是否达到早停条件
            if nb_iter > 20000 and patience_counter >= early_stopping_patience:
                logger.info(f"Early stopping triggered after {early_stopping_patience} evaluations without improvement.")
                break # 退出训练循环

    logger.info(f'Training finished. Best Validation AR: {best_ar:.4f}')
    writer.close()



"""这个是CTC和Attention联合解码，但是没加早停
def main():
    args = option.get_args_parser()
    torch.manual_seed(args.seed)

    args.save_dir = os.path.join(args.out_dir, args.exp_name)
    os.makedirs(args.save_dir, exist_ok=True)

    logger = utils.get_logger(args.save_dir)
    logger.info("="*20 + "  STARTING TRAINING  " + "="*20)
    logger.info(json.dumps(vars(args), indent=4, sort_keys=True))
    # === 添加下面这几行代码 ===
    # 将本次运行的所有配置参数保存到json文件中，方便测试脚本调用
    config_path = os.path.join(args.save_dir, 'args.json')
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=4)
    logger.info(f"Configuration saved to {config_path}")

    writer = SummaryWriter(args.save_dir)

    # === 1. 初始化顺序调整：先创建数据和Converter，再创建模型 ===
    logger.info('Loading train dataset to build vocabulary...')
    train_dataset = dataset.myLoadDS(args.train_data_list, args.data_path, args.img_size)

    # 导入并创建新的HybridLabelConverter
    from utils.utils import HybridLabelConverter
    converter = HybridLabelConverter(character=train_dataset.ralph.values(), pad_id=0)

    # 从Converter动态获取真实的词汇表大小
    actual_vocab_size = len(converter.char_list)
    logger.info(f'Dynamically set vocabulary size to: {actual_vocab_size}')

    # 使用正确的词汇表大小创建新的混合模型
    from model.HTR_VT import HTRHybridModel # 请确保路径正确
    model = HTRHybridModel(
        vocab_size=actual_vocab_size,
        img_size=args.img_size[::-1],
        # 在这里填入您模型需要的其他参数，例如：
        embed_dim=768, 
        depth=4, 
        num_heads=6
    )

    total_param = sum(p.numel() for p in model.parameters())
    logger.info('total_param is {}'.format(total_param))

    model.train()
    model = model.cuda()
    model_ema = utils.ModelEma(model, args.ema_decay)
    
    # === 2. 创建DataLoader和损失/优化器 ===
    logger.info('Creating data loaders...')
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.train_bs, shuffle=True,
                                               pin_memory=True, num_workers=args.num_workers,
                                               collate_fn=partial(dataset.SameTrCollate, args=args,is_training=True))
    train_iter = dataset.cycle_data(train_loader)

    val_dataset = dataset.myLoadDS(args.val_data_list, args.data_path, args.img_size, ralph=train_dataset.ralph)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=args.val_bs, shuffle=False,
                                             pin_memory=True, num_workers=args.num_workers)

    optimizer = sam.SAM(model.parameters(), torch.optim.AdamW, lr=1e-7, betas=(0.9, 0.99), weight_decay=args.weight_decay)
    criterion = HybridLoss(ctc_weight=0.3, blank_id=converter.blank_id, ignore_index=converter.pad_id)

    best_ar, best_cr = 0.0, 0.0
    train_loss = 0.0

    #### ---- train & eval ---- ####
    for nb_iter in range(1, args.total_iter):
        model.train() # 确保在每次迭代开始时是训练模式
        optimizer, current_lr = utils.update_lr_cos(nb_iter, args.warm_up_iter, args.total_iter, args.max_lr, optimizer)
        optimizer.zero_grad()
        
        # 1. 准备数据
        batch = next(train_iter)
        images = batch[0].cuda()
        raw_texts = batch[1]
        batch_size = images.size(0)

        targets_dict = converter.encode(raw_texts)
        for key, value in targets_dict.items():
            if isinstance(value, torch.Tensor):
                targets_dict[key] = value.to('cuda')
        att_input_tokens = targets_dict['att_sos_targets']
        
        # 2. 为 SAM 优化器定义闭包
        def closure():
            ctc_log_probs, attention_logits = model(images, tgt_tokens=att_input_tokens)
            model_outputs = (ctc_log_probs, attention_logits)
            
            T = ctc_log_probs.size(1) 
            targets_dict['input_lengths'] = torch.full(size=(batch_size,), fill_value=T, dtype=torch.long, device='cuda')
            
            loss = criterion(model_outputs, targets_dict)
            loss.backward()
            return loss

        # 3. 执行 SAM 优化器步骤
        loss = closure()
        optimizer.first_step(zero_grad=True)
        closure()
        optimizer.second_step(zero_grad=True)
        
        # 4. 更新和记录
        model_ema.update(model, num_updates=nb_iter / 2)
        train_loss += loss.item()

        if nb_iter % args.print_iter == 0:
            train_loss_avg = train_loss / args.print_iter
            logger.info(f'Iter : {nb_iter} \t LR : {current_lr:0.5f} \t training loss : {train_loss_avg:0.5f} \t ')
            writer.add_scalar('./Train/lr', current_lr, nb_iter)
            writer.add_scalar('./Train/train_loss', train_loss_avg, nb_iter)
            train_loss = 0.0

        if nb_iter % args.eval_iter == 0:
            # 确保验证模块已导入
            from valid import validation_hybrid 

            val_loss, val_ar, val_cr, preds, labels = validation_hybrid(
                model_ema.ema,
                criterion,
                val_loader,
                converter,
                args
            )

            if val_ar > best_ar:
                logger.info(f'AR improved from {best_ar:.4f} to {val_ar:.4f}!!!')
                best_ar = val_ar
                checkpoint = {
                    'model': model.state_dict(), 'state_dict_ema': model_ema.ema.state_dict(),
                    'optimizer': optimizer.state_dict(),
                }
                torch.save(checkpoint, os.path.join(args.save_dir, 'best_AR.pth'))

            if val_cr > best_cr:
                logger.info(f'CR improved from {best_cr:.4f} to {val_cr:.4f}!!!')
                best_cr = val_cr
                # 如果需要，也可以为CR单独保存一个检查点
                checkpoint = {
                    'model': model.state_dict(), 'state_dict_ema': model_ema.ema.state_dict(),
                    'optimizer': optimizer.state_dict(),
                }
                torch.save(checkpoint, os.path.join(args.save_dir, 'best_CR.pth'))

            logger.info(f'Val. loss : {val_loss:0.3f} \t AR : {val_ar:0.4f} \t CR : {val_cr:0.4f} \t ')
            writer.add_scalar('./VAL/AR', val_ar, nb_iter)
            writer.add_scalar('./VAL/CR', val_cr, nb_iter)
            writer.add_scalar('./VAL/bestAR', best_ar, nb_iter)
            writer.add_scalar('./VAL/bestCR', best_cr, nb_iter)
            writer.add_scalar('./VAL/val_loss', val_loss, nb_iter)
"""



"""旧的main函数
def main():
    
    args = option.get_args_parser()
    torch.manual_seed(args.seed)

    args.save_dir = os.path.join(args.out_dir, args.exp_name)
    os.makedirs(args.save_dir, exist_ok=True)

    logger = utils.get_logger(args.save_dir)
    logger.info(json.dumps(vars(args), indent=4, sort_keys=True))
    writer = SummaryWriter(args.save_dir)

    model = HTR_VT.create_model(nb_cls=args.nb_cls, img_size=args.img_size[::-1])

    total_param = sum(p.numel() for p in model.parameters())
    logger.info('total_param is {}'.format(total_param))

    model.train()
    model = model.cuda()
    model_ema = utils.ModelEma(model, args.ema_decay)
    model.zero_grad()

    logger.info('Loading train loader...')
    train_dataset = dataset.myLoadDS(args.train_data_list, args.data_path, args.img_size)
    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=args.train_bs,
                                               shuffle=True,
                                               pin_memory=True,
                                               num_workers=args.num_workers,
                                               collate_fn=partial(dataset.SameTrCollate, args=args))
    train_iter = dataset.cycle_data(train_loader)

    logger.info('Loading val loader...')
    val_dataset = dataset.myLoadDS(args.val_data_list, args.data_path, args.img_size, ralph=train_dataset.ralph)
    val_loader = torch.utils.data.DataLoader(val_dataset,
                                             batch_size=args.val_bs,
                                             shuffle=False,
                                             pin_memory=True,
                                             num_workers=args.num_workers)

    optimizer = sam.SAM(model.parameters(), torch.optim.AdamW, lr=1e-7, betas=(0.9, 0.99), weight_decay=args.weight_decay)
   #旧的计算损失函数
   # criterion = torch.nn.CTCLoss(reduction='none', zero_infinity=True)
    criterion = HybridLoss(ctc_weight=0.3, blank_id=0, ignore_index=0)
    #旧的converter
    #converter = utils.CTCLabelConverter(train_dataset.ralph.values())
    converter = utils.HybridLabelConverter(train_dataset.ralph.values(), pad_id=0)



    #best_cer, best_wer = 1e+6, 1e+6
    #初始化 best metrics，因为AR/CR是准确率，所以初始为0，越高越好
    best_ar, best_cr = 0.0, 0.0
    train_loss = 0.0

   


#旧的训练循环

    #### ---- train & eval ---- ####

    for nb_iter in range(1, args.total_iter):

        optimizer, current_lr = utils.update_lr_cos(nb_iter, args.warm_up_iter, args.total_iter, args.max_lr, optimizer)

        optimizer.zero_grad()
        batch = next(train_iter)
        image = batch[0].cuda()
        text, length = converter.encode(batch[1])
        batch_size = image.size(0)
        loss = compute_loss(args, model, image, batch_size, criterion, text, length)
        loss.backward()
        optimizer.first_step(zero_grad=True)
        compute_loss(args, model, image, batch_size, criterion, text, length).backward()
        optimizer.second_step(zero_grad=True)
        model.zero_grad()
        model_ema.update(model, num_updates=nb_iter / 2)
        train_loss += loss.item()

        if nb_iter % args.print_iter == 0:
            train_loss_avg = train_loss / args.print_iter

            logger.info(f'Iter : {nb_iter} \t LR : {current_lr:0.5f} \t training loss : {train_loss_avg:0.5f} \t ' )

            writer.add_scalar('./Train/lr', current_lr, nb_iter)
            writer.add_scalar('./Train/train_loss', train_loss_avg, nb_iter)
            train_loss = 0.0

        if nb_iter % args.eval_iter == 0:
            model.eval()
            with torch.no_grad():
                val_loss, val_ar, val_cr, preds, labels = valid.validation(model_ema.ema,
                                                                             criterion,
                                                                             val_loader,
                                                                             converter
                                                                             )

                if val_ar > best_ar:
                    logger.info(f'AR improved from {best_ar:.4f} to {val_ar:.4f}!!!')
                    best_ar = val_ar
                    checkpoint = {
                        'model': model.state_dict(),
                        'state_dict_ema': model_ema.ema.state_dict(),
                        'optimizer': optimizer.state_dict(),
                    }
                    torch.save(checkpoint, os.path.join(args.save_dir, 'best_AR.pth'))

                if val_cr > best_cr:
                    logger.info(f'CR improved from {best_cr:.4f} to {val_cr:.4f}!!!')
                    best_cr = val_cr
                    checkpoint = {
                        'model': model.state_dict(),
                        'state_dict_ema': model_ema.ema.state_dict(),
                        'optimizer': optimizer.state_dict(),
                    }
                    torch.save(checkpoint, os.path.join(args.save_dir, 'best_CR.pth'))

                logger.info(
                    f'Val. loss : {val_loss:0.3f} \t AR : {val_ar:0.4f} \t CR : {val_cr:0.4f} \t ')

                writer.add_scalar('./VAL/AR', val_ar, nb_iter)
                writer.add_scalar('./VAL/CR', val_cr, nb_iter)
                writer.add_scalar('./VAL/bestAR', best_ar, nb_iter)
                writer.add_scalar('./VAL/bestCR', best_cr, nb_iter)
                writer.add_scalar('./VAL/val_loss', val_loss, nb_iter)
                model.train()
"""
    
if __name__ == '__main__':
    main()