import os, pathlib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.optimizers import SGD

from models import ModelConstructor
from utils import read_tfrecord, gaussianBlur, saveDataFrame

DEBUG = False

# Constants
IMG_SIZE = (256, 256, 3)
NUM_CLASSES = 1000

# Used for parallel data loading
AUTO = tf.data.experimental.AUTOTUNE

# path settings
PROJECT_PATH = pathlib.Path(__file__).resolve().parent.parent
if DEBUG:
    MAX_GAUSS_STD = 2
    BATCH_SIZE = 64
    DATA_PATH = os.path.join(PROJECT_PATH, "data", "small_dataset", "test_tfrec")
    MODEL_PATH = os.path.join(PROJECT_PATH, "trained_models")
    RESULT_PATH = os.path.join(PROJECT_PATH, "result")
else:
    MAX_GAUSS_STD = 4
    BATCH_SIZE = 256
    DATA_PATH = "/nobackup/users/ozaki/ImageNet/data/processed/test_tfrec"
    MODEL_PATH = os.path.join(PROJECT_PATH, "trained_models")
    RESULT_PATH = os.path.join(PROJECT_PATH, "result")

def test_blur(model_name="alexnet", list_models=[], colors = ["col", "gra"], overwrite=False, version="v0"):
    # Setup paths for trained models and results
    model_path = os.path.join(MODEL_PATH, version, model_name)
    result_path =  os.path.join(RESULT_PATH, version, model_name)
    if not os.path.exists(result_path):
        os.makedirs(result_path)

    # Blur conditions
    blurs = np.arange(0, MAX_GAUSS_STD + 0.5, 0.5)

    # Model setup
    model = ModelConstructor(model_name=model_name, 
                             input_shape=IMG_SIZE, 
                             num_classes=NUM_CLASSES).getModel()

    model.compile(optimizer=SGD(learning_rate=0.0001),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(),
                  metrics=['acc'])
    
    # Load test tfrec files
    tfrec_list = tf.io.gfile.glob(os.path.join(DATA_PATH, "*.tfrec"))
    dataset = tf.data.TFRecordDataset(tfrec_list, num_parallel_reads=AUTO)

    # Test different color conditions
    for test_color in colors:
        top1_pd = pd.DataFrame(index=blurs)

        if test_color == "col":
            color = True
        else:
            color = False
        
        # Load test dataset
        test_dataset = dataset.map(lambda x: read_tfrecord(x, IMG_SIZE, color), num_parallel_calls=AUTO)
        test_dataset = test_dataset.batch(BATCH_SIZE).cache().prefetch(1)
        
        # Test different blur conditions
        for blur in blurs:
            print("Currently working on blur " + str(blur))
            if blur > 0:
                # Create a new dataset with blur applied and cache it for this iteration
                test_dataset_blur = test_dataset.map(
                    lambda x, y: (gaussianBlur(x, float(blur)), y),
                    num_parallel_calls=AUTO
                ).cache()
            else:
                test_dataset_blur = test_dataset

            for model_file in list_models:
                print(model_file)
                tf.keras.backend.clear_session()
                model.load_weights(os.path.join(model_path, model_file)).expect_partial()
                [loss, top1acc] = model.evaluate(x=test_dataset_blur, verbose=0)
                top1_pd.at[blur, model_file] = top1acc
            
            # Explicitly delete the blurred dataset to free memory
            del test_dataset_blur

        # Save results
        top1_path = os.path.join(result_path, "blur_" + test_color + "_top1_performance.csv")
        saveDataFrame(top1_pd, top1_path, overwrite=overwrite)

    
if __name__ == "__main__":
  test_blur()
