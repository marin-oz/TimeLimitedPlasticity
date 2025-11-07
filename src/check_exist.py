import os

def check_exist(model_name="alexnet", list_models=[], model_path=""):
    # Check if the model files exist
    model_path = os.path.join(model_path, model_name)
    if not os.path.exists(model_path):
        raise ValueError("The model path does not exist.")
    flag = True
    for model_file in list_models:
        model_file_path = os.path.join(model_path, model_file + ".index")
        if not os.path.exists(model_file_path):
            print(model_file_path + " does not exist.")
            flag = False
    
    if flag:
        print("All model files exist.")
    else:
        raise ValueError("Some model files do not exist.")

if __name__ == "__main__":
  check_exist()