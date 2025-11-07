from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Conv2D, MaxPool2D, Flatten
from tensorflow.keras.layers import BatchNormalization, Dropout, Dense
from tensorflow.keras.layers.experimental.preprocessing import Rescaling, RandomFlip, RandomCrop
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications import VGG19
from tensorflow.keras.applications import InceptionV3

class ModelConstructor:
    def __init__(self, model_name, input_shape, num_classes):
        self.model_name = model_name

        # Check if model_name is valid
        if self.model_name not in ["alexnet", "resnet50"]:
            exit('model '+self.model_name+' was not found. Choose from alexnet, resnet50')
        self.input_shape = input_shape
        self.num_classes = num_classes

        # Create input layer
        inputs = Input(shape=self.input_shape)

        # Add normalization and preprocessing layers
        x = Rescaling(scale=1./127.5, offset=-1)(inputs)
        x = RandomFlip("horizontal")(x)

        # Add specific model architecture based on model_name
        if self.model_name == "alexnet":
            x = RandomCrop(227, 227)(x)
            outputs = self.__alexnet(x)

        elif self.model_name == "resnet50":
            x = RandomCrop(224, 224)(x)
            outputs = ResNet50(include_top=True, weights=None, 
                               classes=self.num_classes,
                               classifier_activation='softmax')(x)

        # Create the final model
        self.model = Model(inputs, outputs)

    def getModel(self):
        return self.model

    # Print model summary
    def printSummary(self):
        if self.model_name in ["resnet50"]:
            print(self.model.summary())
            print(self.model.layers[-1].summary())
        else:
            print(self.model.summary())

    # Define AlexNet model architecture
    def __alexnet(self, x):
        x = Conv2D(96, kernel_size=(11,11), strides=4,
                   padding='valid', activation='relu',
                   input_shape=(227, 227, 3))(x)
        x = BatchNormalization()(x)
        x = MaxPool2D(pool_size=(3,3), strides=(2,2))(x)
        x = Conv2D(256, kernel_size=(5,5), strides=1,
                   padding='same', activation='relu')(x)
        x = BatchNormalization()(x)
        x = MaxPool2D(pool_size=(3,3), strides=(2,2))(x)
        x = Conv2D(384, kernel_size=(3,3), strides=1,
                   padding='same', activation='relu')(x)
        x = Conv2D(384, kernel_size=(3,3), strides=1,
                   padding='same', activation='relu')(x)
        x = Conv2D(256, kernel_size=(3,3), strides= 1,
                   padding='same', activation='relu')(x)
        x = BatchNormalization()(x)
        x = MaxPool2D(pool_size=(3,3), strides= (2,2))(x)
        x = Flatten()(x)
        x = Dense(4096, activation='relu')(x)
        x = Dropout(0.5)(x)
        x = Dense(4096, activation='relu')(x)
        x = Dropout(0.5)(x)
        x = Dense(self.num_classes, activation='softmax')(x)
       
        return x

    
    