#the study is developed in python language
#tensorflow keras used

#The following codes make the data set ready for study

import numpy as np
import pandas as pd
import cv2 as cv
# ... is your path to data
train_list = pd.read_csv(".../nuts/nuts.csv")
print(train_list.head())

train_list_image = []
#reading images in storage
for i in tqdm(range(train_list.shape[0])):
    img = cv.imread('.../'+train_list['path_'][i]+"/"+train_list['nut_image_name'][i])
    train_list_image.append(img)

#converting image to numerical data
X= np.array(train_list_image)

y=train_list["nut_class_id"].values
y= to_categorical(y-1,num_classes=3)