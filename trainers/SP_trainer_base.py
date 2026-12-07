import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from utils import Config
import utils.comm as comm

def cosine_annealing(step, total_steps, lr_max, lr_min):
    return lr_min + (lr_max - lr_min) * 0.5 * (1 + np.cos(step / total_steps * np.pi))


# SPTrainerBase 的主要功能是：
# 负责单轮或多轮训练（epoch）
# 管理优化器、学习率调度器
# 在训练过程中周期性计算验证集性能（通过 evaluator）
class SPTrainerBase: # vos only on real
    def __init__(self, net, train_loader, config: Config):
        self.train_loader = train_loader
        self.config = config
        self.net = net

        self.weight_energy = torch.nn.Linear(config.num_classes, 1).cuda() # 从类别维度（num_classes）提取到能量标量，可能用于能量模型（energy-based model）或 OOD 检测
        torch.nn.init.uniform_(self.weight_energy.weight)                  
        self.logistic_regression = torch.nn.Linear(1, 2).cuda()            # 将能量值映射到两类（通常为 in/out 或 real/fake

        # self.optimizer = torch.optim.SGD(
        #     list(net.parameters()) + list(self.weight_energy.parameters()) + list(self.logistic_regression.parameters()),
        #     config.optimizer['learning_rate'],
        #     momentum=config.optimizer['momentum'],
        #     weight_decay=config.optimizer['weight_decay'], nesterov=True)
        
        # Adam优化器【将主干网络、能量头、逻辑回归层全部放入一个优化器，意味着它们被联合训练】
        self.optimizer = torch.optim.Adam(list(net.parameters()) + list(self.weight_energy.parameters()) + list(self.logistic_regression.parameters()),
            lr=config.optimizer['learning_rate'], 
            betas=(0.9, 0.999),
            weight_decay=config.optimizer['weight_decay'])
        
        # 学习率调度器 【采用 余弦退火 (Cosine Annealing) 策略】
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda step: cosine_annealing(step, config.optimizer['num_epochs'] * len(train_loader), 1, 1e-6 / config.optimizer['learning_rate']))

        # 网络字典 这种写法方便统一管理多个子网络
        self.nets = dict()
        self.nets['net'] = self.net

    # epoch_idx：当前 epoch 的索引（通常从 1 开始）；
    # batch_idx：全局的 batch 计数器（跨 epoch 累积，用于记录/logging）；
    # evaluator：评估器对象，用于在验证集上评估性能
    # val_loader：验证集的 DataLoader；
    # postprocessor：后处理模块
    # recorder：记录器（保存模型、写日志、可视化等）
    def train_epoch(self, epoch_idx, batch_idx, evaluator, val_loader, postprocessor, recorder):
        
        # 训练准备
        self.net.train() # 将模型切换到训练模式
        loss_avg = 0.0
        train_dataiter = iter(self.train_loader) # 将 train_loader 转成迭代器（每次用 next() 取一个 batch）【可以控制迭代步数（len(train_dataiter)）且在 loop 中直接 next()】
        criterion = torch.nn.CrossEntropyLoss() # 定义损失函数【交叉熵】
 
        # 逐 batch 训练 （使用 tqdm 显示训练进度）
        for train_step in tqdm(range(1, len(train_dataiter) + 1),
                               desc='Epoch {:03d}'.format(epoch_idx),
                               position=0,
                               leave=True):
            batch = next(train_dataiter) # 从迭代器取下一批数据
            # 数据取出并移动到 GPU 假设每个 batch 是字典格式，包含 data 和 label。.cuda() 将张量移到当前默认 GPU。
            images = batch['data'].cuda()
            labels = batch['label'].cuda()

            # 前向传播 调用了模型的 forward。return_feature=False 表明只返回 logits（不返回中间特征）。
            # x, output = self.net.forward(images, return_feature=True) # x == logits, output == feature?
            logit = self.net.forward(images, return_feature=False) # x == logits, output == feature? 
            # loss = F.cross_entropy(logit, labels)
            loss = criterion(logit, labels) # 计算交叉熵损失
            
            # 反向传播与参数更新: 标准三步：清梯度 → 反向传播计算梯度 → 优化器更新参数。
            self.optimizer.zero_grad() # zero_grad() 在每个 batch 都调用，防止梯度累积
            loss.backward()
            self.optimizer.step()
            # if self.config.optimizer['lr_scheduler']:
            self.scheduler.step()
            # 这里在每个 batch 后调用调度器
            with torch.no_grad():
                loss_avg = loss_avg * 0.8 + float(loss) * 0.2 # 通过 EMA（指数移动平均）平滑每个 batch 的 loss，使日志更加稳定

            batch_idx += 1 # 更新全局 batch 索引

            # 周期性评估[每 logbatch 个 batch 做一次验证评估]
            if batch_idx % self.config.optimizer.logbatch == 0:
                metrics = {}
                metrics['loss'] = loss_avg
                metrics['epoch_idx'] = epoch_idx
                metrics['batch_idx'] = batch_idx
                val_metrics = evaluator.eval_acc_SP(self.nets, val_loader, postprocessor, epoch_idx, batch_idx) # 在验证集上计算 val_metrics
                comm.synchronize() # 分布式训练时不同进程同步，确保评估/日志在正确时刻进行。
                if comm.is_main_process():
                    recorder.report(metrics, val_metrics) # 只有主进程（is_main_process()）负责 recorder.report()，避免多进程重复写日志或保存模型
                
                for net_name in self.nets:
                        self.nets[net_name].train() # 循环结束后把所有子网切回训练模式（train()），因为 eval_acc_SP 很可能在评估时把模型设置为 .eval()

                # evaluator.eval_acc_SP 内部如果使用 GPU，也要注意 .no_grad() 和 .eval() 包裹，评估后恢复 .train()（你这儿已恢复）。
                # recorder.report(metrics, val_metrics)：确保 report 接口期望两个参数（你之前的报错就是由于某处调用只传了一个）。
                # comm.synchronize() 的位置：一般在所有进程完成评估后同步；放在这里是合理的。
        
        # 构建最终返回的训练指标字典，包含平滑 loss 与索引信息
        metrics = {}
        metrics['loss'] = loss_avg
        metrics['epoch_idx'] = epoch_idx
        metrics['batch_idx'] = batch_idx

        # 2) 验证指标（关键）
        val_metrics = evaluator.eval_acc_SP(
            self.nets, val_loader, postprocessor,
            epoch_idx, batch_idx
        )
        metrics.update(val_metrics)      # 把 auc/accuracy 等合并进来


        # return self.net, metrics
        return self.nets, metrics, batch_idx, val_metrics

