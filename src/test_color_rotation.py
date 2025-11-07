import os, pathlib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.optimizers import SGD

from models import ModelConstructor
from utils import read_tfrecord, saveDataFrame

DEBUG = False

# Constants
IMG_SIZE = (256, 256, 3)
NUM_CLASSES = 1000

# Used for parallel data loading
AUTO = tf.data.experimental.AUTOTUNE

# Path settings
PROJECT_PATH = pathlib.Path(__file__).resolve().parent.parent
if DEBUG:
    NUM_ROTATION = 5 # number of steps
    BATCH_SIZE = 64
    DATA_PATH = os.path.join(PROJECT_PATH, "data", "small_dataset", "test_tfrec")
    MODEL_PATH = os.path.join(PROJECT_PATH, "trained_models")
    RESULT_PATH = os.path.join(PROJECT_PATH, "result")
else:
    NUM_ROTATION = 21 # number of steps
    BATCH_SIZE = 256
    DATA_PATH = "/nobackup/users/ozaki/ImageNet/data/processed/test_tfrec"
    MODEL_PATH = os.path.join(PROJECT_PATH, "trained_models")
    RESULT_PATH = os.path.join(PROJECT_PATH, "result")

def test_color_rotation(model_name="alexnet", list_models=[], overwrite=False, version="v0"):
    # Setup paths for trained models and results
    model_path = os.path.join(MODEL_PATH, version, model_name)
    result_path =  os.path.join(RESULT_PATH, version, model_name)
    if not os.path.exists(result_path):
        os.makedirs(result_path)

    # Testing conditions
    deltas = np.around(np.linspace(-0.5, 0.5, NUM_ROTATION)*100).astype(int)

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
    dataset = dataset.map(lambda x: read_tfrecord(x, IMG_SIZE, color=True), num_parallel_calls=AUTO)
    dataset = dataset.batch(BATCH_SIZE).cache().prefetch(1)

    # Data frame setup
    top1_pd = pd.DataFrame(index=deltas, columns=list_models)

    # Test different color rotation
    for delta in deltas:
        test_dataset_rotation = dataset.map(
            lambda x, y: (tf.image.adjust_hue(x, delta/100.0), y),
            num_parallel_calls=AUTO
        ).cache()
        
        print("Currently working on delta " + str(delta))
        for model_file in list_models:
            print(model_file)
            tf.keras.backend.clear_session()
            model.load_weights(os.path.join(model_path, model_file)).expect_partial()
            [loss, top1acc] = model.evaluate(x=test_dataset_rotation, verbose=0)
            top1_pd.at[delta, model_file] = top1acc
            
        # Explicitly delete the rotation dataset to free memory
        del test_dataset_rotation

    # Save results
    top1_path = os.path.join(result_path, "hue_rotation_top1_performance.csv")
    saveDataFrame(top1_pd, top1_path, overwrite=overwrite)


if __name__ == "__main__":
  test_color_rotation()

