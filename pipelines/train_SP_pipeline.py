import utils.comm as comm
from datasets import get_dataloader_SP
from evaluators.utils import get_evaluator
from networks.utils import get_network
from recorders.utils import get_recorder
from trainers.utils import get_trainer
from utils.logger import setup_logger

from postprocessors import get_postprocessor


class Train_SP_Pipeline:
    def __init__(self, config) -> None:
        self.config = config

    def run(self):
        # generate output directory and save the full config file
        setup_logger(self.config) # 创建输出目录

        # get dataloader
        loader_dict = get_dataloader_SP(self.config) # 加载数据集（训练集 & 验证集）
        train_loader = loader_dict['train'] # 训练数据（用于梯度更新）
        val_loader = loader_dict['test'] # 验证数据（用于性能评估）

        # init network
        net = get_network(self.config.network) # 初始化神经网络模型

        # init trainer and evaluator
        trainer = get_trainer(net, train_loader, self.config) # 创建训练器（执行单个 epoch 的训练）

        evaluator = get_evaluator(self.config) # 创建评估器（计算准确率等指标）

        postprocessor = get_postprocessor(self.config) # 后处理模块（如特征归一化、聚类后处理）

        if comm.is_main_process():# 分布式训练通信控制（只让主进程打印和保存）
            # init recorder
            recorder = get_recorder(self.config) # 日志与模型保存管理器

            print('Start training...', flush=True)
        
        batch_idx = 0
        for epoch_idx in range(1, self.config.optimizer.num_epochs + 1):
            # Hanson修改 删除recorder参数
            # 每次循环训练一个 epoch 【前向传播 + 反向传播； 每隔若干 batch 在验证集上评估】
            nets, train_metrics, batch_idx, val_metrics= trainer.train_epoch(epoch_idx, batch_idx, evaluator, val_loader, postprocessor, recorder)
            # nets, train_metrics, batch_idx = trainer.train_epoch(epoch_idx, batch_idx, evaluator, postprocessor, recorder)
            comm.synchronize() # 让所有 GPU 同步到这一时刻
            if comm.is_main_process():
                # save model and report the result
                print(train_metrics)  
                recorder.save_model(nets, train_metrics) # 保存 checkpoint
                recorder.report(train_metrics, val_metrics) # 记录日志与可视化指标。
        
        # 打印训练总结，输出 “Completed!”。
        if comm.is_main_process():
            recorder.summary()
            print(u'\u2500' * 70, flush=True)

        if comm.is_main_process():
            print('Completed!', flush=True)
