import cv2
import os
import numpy as np
import random

from utils import Modifier


class Image_Random_Flip_Modifier(Modifier):

    def __init__(
        self,
        flip_horizontal_prob=0.3, # Horizontal flipping probability
        flip_vertical_prob=0.3, # Vertical flipping probability
        rotation_prob=0.3, # Rotation probability
        num_crops=3, # Number of subimages cropped from each image
        operator_name="image_random_flip_modifier",
        accelerator="cpu",
        image_key="image_path",
        output_folder="./output/",
        *args,
        **kwargs,
    ):

        super(Modifier, self).__init__(operator_name, accelerator, *args, **kwargs)

        self.image_key = image_key
        self.output_folder = output_folder

        self.flip_horizontal_prob = flip_horizontal_prob
        self.flip_vertical_prob = flip_vertical_prob
        self.rotation_prob = rotation_prob
        self.num_crops = num_crops
        

    def process(self, instance):

        if not self.accelerator == "cpu":
            raise ValueError(f"Only need cpu for {self.operator_name}.")

        image = cv2.imread(instance[self.image_key])

        os.makedirs(self.output_folder, exist_ok=True)
        temp_output_file_list = []

        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=-1)
        
        for flip_id in range(self.num_crops):

            augmented_image = image.copy()

            if random.random() < self.flip_horizontal_prob:
                augmented_image = cv2.flip(image, 1)

            if random.random() < self.flip_vertical_prob:
                augmented_image = cv2.flip(image, 0)

            if random.random() < self.rotation_prob:
                h, w = image.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, random.randint(1, 359), 1.0)
                augmented_image = cv2.warpAffine(image, M, (w, h))

            image_file_type = instance[self.image_key].split(".")[-1]
            temp_image_name = instance[self.image_key].split("/")[-1].replace(f".{image_file_type}", "")
            output_flip_name = os.path.join(self.output_folder, temp_image_name + f"_flip_{str(flip_id)}." + image_file_type)
            cv2.imwrite(output_flip_name, augmented_image)

            temp_output_file_list.append(output_flip_name)

        instance["output_flip_images_list"] = temp_output_file_list

        return instance