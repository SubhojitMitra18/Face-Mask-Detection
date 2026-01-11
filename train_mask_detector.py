import matplotlib.pyplot as plt
from tensorflow.keras.applications import MobileNetV2   # pre-trained model use here
from tensorflow.keras.layers import Dense, Flatten, Dropout  # fully connected
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam

'''
We trained a CNN(Convolutional Neural Network) using MobileNetV2 with data augmentation
and transfer learning, validated its performance, and saved the trained model for
real time face mask detection.

We have trained a CNN to automatically identify a person is wearing mask or not.

Image have a grid like structure of pizels.
CNN learns spatial patterns, image info is preserved, 

Image given as input-----> each pixel in the image has a value(0-255)---->so it's a matrix

-----> CNN uses small matrices(filter)-----> the image is slided through the filters
-------> detect edges, shapes, patterns(feature)----> feature map

-----> activation function is used(ReLU)----> it helps the CNN to draw/make a conclusion
-----> converts the 2d image to 1d vector-----> make a fully connected layer using the feature
------> highest probability class is the predicted class(wm/wom) 

CNN works by extracting features from images using convolutional layers, reducing size using pooling
and finally classify the image using FCL.

'''

DATASET_DIR = "dataset"
IMG_SIZE = 224
BATCH_SIZE = 16     
EPOCHS = 10
INIT_LR = 1e-4

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    horizontal_flip=True,
    validation_split=0.2
)

trainGen = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

valGen = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)

baseModel = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

for layer in baseModel.layers:
    layer.trainable = False

headModel = baseModel.output
headModel = Flatten()(headModel)
headModel = Dense(128, activation="relu")(headModel)
headModel = Dropout(0.5)(headModel)
headModel = Dense(2, activation="softmax")(headModel)

model = Model(inputs=baseModel.input, outputs=headModel)


model.compile(
    loss="categorical_crossentropy",
    optimizer=Adam(learning_rate=INIT_LR),
    metrics=["accuracy"]
)

history = model.fit(
    trainGen,
    steps_per_epoch=trainGen.samples // BATCH_SIZE,
    validation_data=valGen,
    validation_steps=valGen.samples // BATCH_SIZE,
    epochs=EPOCHS
)


model.save("mask_detector.keras")
print("✅ Model saved as mask_detector.keras")


plt.figure()
plt.plot(history.history["loss"], label="train_loss")
plt.plot(history.history["val_loss"], label="val_loss")
plt.plot(history.history["accuracy"], label="train_acc")
plt.plot(history.history["val_accuracy"], label="val_acc")
plt.title("Training Loss & Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Loss / Accuracy")
plt.legend()
plt.show()