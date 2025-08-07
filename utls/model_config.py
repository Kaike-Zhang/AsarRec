def get_SASrec_config(org_config):
    config = {
        "device": org_config["device"],
        "hidden_units": int(org_config["out_dim"]), 
        "maxlen": 55,
        "dropout_rate": 0.1,
        "num_heads": 2,
        "num_blocks": 2,
        "dnn_layer": 0
        }
    return config

# denoiese:
def get_None_config(org_config):
    config = {
        "device": org_config["device"],
        }
    return config

def get_AdaptiveSSL_config(org_config):
    config = {
        "device": org_config["device"],
        "lambda": 0.1,
        "lambda_reg": org_config["lambda_reg"],
        "lambda_rank": org_config["lambda_rank"],
        "lambda_tra": org_config["lambda_tra"],
        "max_rank": org_config["max_rank"],
        'begin': 20,
        "hidden_units": int(org_config["out_dim"]), 
        "heads": 4,
        "ffd_hidden": 128,
        "dropout_rate": 0.1,
        "block_num": 2,
        "max_len": 55,
        "candidate_num": org_config["candidate_num"],
        "interval": 10,
        "times": 5,
        "perturbation": 0.1,
        }
    return config