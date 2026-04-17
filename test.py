import pandas as pd
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from keras.utils import to_categorical
from keras.callbacks import ModelCheckpoint
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os
import pickle

labels = ['beach', 'classroom1', 'forest', 'jungle', 'london']

images = []
audio = []
Y = []
dataset = pd.read_csv("Dataset/dataset.csv")
dataset = dataset.values

def getLabel(name):
    arr = name.split("/")
    index = -1
    for i in range(len(labels)):
        if labels[i] == arr[1]:
            index = i
            break        
    return index
'''
for i in range(len(dataset)):
    mfcc = dataset[i].ravel()
    label = getLabel(mfcc[0])
    img = cv2.imread("Dataset/"+mfcc[0])
    img = cv2.resize(img, (32, 32))
    images.append(img)
    mfcc = mfcc[1:len(mfcc)-2]
    mfcc = np.asarray(mfcc)
    mfcc = mfcc.astype(float)
    audio.append(mfcc)
    Y.append(label)
    print(str(label)+" "+str(mfcc.shape))

images = np.asarray(images)
audio = np.asarray(audio)
Y = np.asarray(Y)

np.save('model/images',images)
np.save('model/Y',Y)
np.save("model/audio", audio)
'''
images = np.load('model/images.npy')
Y = np.load('model/Y.npy')
audio = np.load("model/audio.npy")

print(Y)
print(Y.shape)
print(np.unique(Y, return_counts=True))
print(audio)
print(audio.shape)
print(images.shape)

images = images.astype('float32')
images = images/255
sc = StandardScaler()
audio = sc.fit_transform(audio)

indices = np.arange(images.shape[0])
np.random.shuffle(indices)
images = images[indices]
Y = Y[indices]
audio = audio[indices]
Y = to_categorical(Y)
images = np.reshape(images, (images.shape[0], (images.shape[1] * images.shape[2] * images.shape[3])))
images_train, images_test, audio_train, audio_test, Y_train, Y_test = train_test_split(images, audio, Y, test_size=0.2, random_state=42)

def transformerLayer(query, value):
    transformer = layers.Dot(axes=(2, 2))([query, value])
    transformer = layers.Activation('softmax')(transformer)
    context = layers.Dot(axes=(2, 1))([transformer, value])
    return context

def build_encoder(audio_embedding_dim, image_feature_dim):
    audio_input = layers.Input(shape=(audio_embedding_dim,))
    image_features_input = layers.Input(shape=(image_feature_dim,))
    audio_processed = layers.Dense(128, activation='relu')(audio_input)
    audio_processed = layers.Reshape((1, 128))(audio_processed) #reshape to perform dot product.
    image_features_processed = layers.Dense(128, activation='relu')(image_features_input)
    image_features_processed = layers.Reshape((1, 128))(image_features_processed) #reshape to perform dot product.
    # applying transformer
    transformer_features = transformerLayer(audio_processed, image_features_processed)
    transformer_features = layers.Reshape((128,)) (transformer_features)
    # Combine transformer features with other encoder layers
    combined_features = layers.Concatenate()([transformer_features, image_features_input])
    # defining decoder layer
    x = layers.Dense(256, activation='relu')(combined_features)
    x = layers.Dense(5, activation='softmax')(x)  # Example: Flattened image output
    output_image = (x) #reshape to image dimensions.
    model = keras.Model(inputs=[audio_input, image_features_input], outputs=output_image)
    return model

# Example Usage
text_embedding_dim = 104
image_feature_dim = 3072

generator = build_encoder(text_embedding_dim, image_feature_dim)
generator.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

if os.path.exists("model/transformer_weights.hdf5") == False:
    model_check_point = ModelCheckpoint(filepath='model/transformer_weights.hdf5', verbose = 1, save_best_only = True)
    hist = generator.fit([audio_train, images_train], Y_train, batch_size = 32, epochs = 30, validation_data=([audio_test, images_test], Y_test), callbacks=[model_check_point], verbose=1)
    f = open('model/transformer_history.pckl', 'wb')
    pickle.dump(hist.history, f)
    f.close()    
else:
    generator.load_weights("model/transformer_weights.hdf5")


img = cv2.imread("Dataset/images/forest/forest3.png")
img = cv2.resize(img, (32, 32))
img = img.reshape(1,32,32,3)
img = img.astype('float32')
img = img/255
mfcc = dataset[4]
mfcc = mfcc[1:len(mfcc)-2]
mfcc = np.asarray(mfcc)
mfcc = mfcc.astype(float)
test = []
test.append(mfcc)
mfcc = sc.transform(test)
img = np.reshape(img, (img.shape[0], (img.shape[1] * img.shape[2] * img.shape[3])))
predict = generator.predict([mfcc, img])
predict = np.argmax(predict)
print(predict)






