from pipelines import get_pipeline
from utils import launch, setup_config
import torch
import random
import numpy as np

def main(config):
    # 调用训练流程（pipeline.run()）
    pipeline = get_pipeline(config)
    pipeline.run()# 真正的训练逻辑

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) 
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

if __name__ == '__main__':
    
    config = setup_config() # 加载配置文件
    
    setup_seed(config.seed) # 设置随机种子，保证可复现

    launch(
        main,
        config.num_gpus,
        num_machines=config.num_machines,
        machine_rank=config.machine_rank,
        dist_url='auto',
        args=(config, ),
    ) # 通过 launch() 启动分布式训练环境【启动多 GPU 训练】
