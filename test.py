import torch
from options import train_opts, run_model_opts
from utils import logger, recorders
from datasets import custom_data_loader
from models import custom_model, solver_utils, model_utils

import train_utils
import test_utils
import time


# args = train_opts.TrainOpts().parse()  # 7.14   
args = run_model_opts.RunModelOpts().parse()  # 8.14
# 初始化和配置一个日志记录器，以便在后续的代码中可以使用该日志记录器来记录日志消息。
log = logger.Logger(args)


# ！！！   模糊点：recoder   logger  timer     ！！！
def main(args):
    # train_loader, val_loader = custom_data_loader.customDataloader(args)
    val_loader = custom_data_loader.benchmarkLoader(args)
    model = custom_model.buildModel(args)
    # optimizer, scheduler, records = solver_utils.configOptimizer(args, model)
    # criterion = solver_utils.Criterion(args)
    recorder = recorders.Records(args.log_dir, None)
    test_utils.test(args, "val", val_loader, model, log, 32, recorder)
    

if __name__ == "__main__":
    print(torch.cuda.is_available())
    torch.manual_seed(args.seed)
    main(args)
