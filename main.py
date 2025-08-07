from meta_config import args
from utls.model_config import *
from utls.trainer import *
from utls.baslines_trainer import *
from utls.utilize import init_run, restore_stdout_stderr

def main(seed=2025, main_file=""):
    args.seed = seed
    if args.method == "None": denoise_method = ""
    else: denoise_method = f"_{args.method}"
    path = f"./log/{args.dataset}/{args.model}{denoise_method}/{main_file}/"
    init_run(log_path=path, args=args, seed=args.seed)

    glo = globals()
    global_config = vars(args)
    global_config["main_file"] = main_file
    print(global_config)
    
    global_config["model_config"] = glo[f"get_{global_config['model']}_config"](global_config)
    global_config["model_config"]["denoise_config"] = glo[f"get_{global_config['method']}_config"](global_config)
    print(global_config["model"])
    print(global_config["model_config"])
    global_config['checkpoints'] = 'checkpoints'

    trainer_name = f"{global_config['model']}Trainer" if global_config["method"] == "None" else f"{global_config['method']}4{global_config['model']}Trainer"
    trainer =  glo[trainer_name](global_config)
    trainer.train()

    restore_stdout_stderr()


if __name__ == '__main__':
    times = 5
    
    main_file = datetime.now().strftime('%Y%m%d%H')
    for noise in noise_list:
        args.noise = noise
        for t in range(times):
            main(seed=2024+t, main_file=main_file)
