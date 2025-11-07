
def getTrainingParams(version=0):
    if version == 0:
        params = {
            'batch_size'    :32,
            'optimizer'     :"SGD",
            'learning_rate' :0.1,
            'momentum'      :0.9,
            'nesterov'      :True,
            'reduce_lr'     :False,
        }
    elif version == 1:
        params = {
            'batch_size'    :32,
            'optimizer'     :"SGD",
            'learning_rate' :0.01,
            'momentum'      :0.9,
            'nesterov'      :True,
            'reduce_lr'     :False,
        }
    elif version == 2:
        params = {
            'batch_size'    :32,
            'optimizer'     :"SGD",
            'learning_rate' :0.001,
            'momentum'      :0.9,
            'nesterov'      :True,
            'reduce_lr'     :False,
        }
    elif version == 3:
        params = {
            'batch_size'    :32,
            'optimizer'     :"SGD",
            'learning_rate' :0.0001,
            'momentum'      :0.9,
            'nesterov'      :True,
            'reduce_lr'     :False,
        } 
    elif version == 4:
        params = {
            'batch_size'    :32,
            'optimizer'     :"SGD",
            'learning_rate' :0.0,
            'momentum'      :0.9,
            'nesterov'      :True,
            'reduce_lr'     :False,
        } 
    elif version == 5:
        params = {
            'batch_size'    :32,
            'optimizer'     :"SGD",
            'learning_rate' :0.0075,
            'momentum'      :0.9,
            'nesterov'      :True,
            'reduce_lr'     :False,
        } 
    elif version == 6:
        params = {
            'batch_size'    :32,
            'optimizer'     :"SGD",
            'learning_rate' :0.005,
            'momentum'      :0.9,
            'nesterov'      :True,
            'reduce_lr'     :False,
        } 
    elif version == 7:
        params = {
            'batch_size'    :32,
            'optimizer'     :"SGD",
            'learning_rate' :0.0025,
            'momentum'      :0.9,
            'nesterov'      :True,
            'reduce_lr'     :False,
        } 
    elif version == 11:
        params = {
            'batch_size'    :32,
            'optimizer'     :"SGD",
            'learning_rate' :0.01,
            'momentum'      :0.9,
            'nesterov'      :True,
            'reduce_lr'     :True,
            'rlr_monitor'   :'val_loss',
            'rlr_factor'    :0.5,
            'rlr_patience'  :5,
            'rlr_mode'      :'auto',
            'rlr_min_delta' :0,
            'rlr_cooldown'  :0,
            'rlr_min_lr'    :0.0
        } 
    else:
        raise ValueError("param version " + str(version) + " does not exist.")
    
    return params