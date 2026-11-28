import cv2
import os
import numpy as np
import random

from utils import Modifier


class Image_Random_Crop_Modifier(Modifier):

    def __init__(
        self,
        min_scale=0.3, # Minimum scaling ratio
        max_scale=0.6, # Maximum scaling ratio
        aspect_ratio_range=[0.75, 1.33], # The aspect ratio range of the cropped image
        num_crops=3, # Number of subimages cropped from each image
        operator_name="image_random_crop_modifier",
        accelerator="cpu",
        image_key="image_path",
        output_folder="./output/",
        *args,
        **kwargs,
    ):

        super(Modifier, self).__init__(operator_name, accelerator, *args, **kwargs)

        self.image_key = image_key
        self.output_folder = output_folder

        self.min_scale = min_scale
        self.max_scale = max_scale
        self.aspect_ratio_range = aspect_ratio_range
        self.num_crops = num_crops
        

    def process(self, instance):

        if not self.accelerator == "cpu":
            raise ValueError(f"Only need cpu for {self.operator_name}.")

        image = cv2.imread(instance[self.image_key])

        os.makedirs(self.output_folder, exist_ok=True)
        temp_output_file_list = []

        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=-1)
        
        img_height, img_width = image.shape[:2]
        
        for crop_id in range(self.num_crops):

            scale_h = random.uniform(self.min_scale, self.max_scale)
            scale_w = random.uniform(self.min_scale, self.max_scale)
            aspect_ratio = scale_w / scale_h
            
            min_ratio = self.aspect_ratio_range[0]
            max_ratio = self.aspect_ratio_range[1]
            if aspect_ratio < min_ratio:
                scale_w = scale_h * min_ratio
            elif aspect_ratio > max_ratio:
                scale_w = scale_h * max_ratio
                
            crop_height = int(img_height * scale_h)
            crop_width = int(img_width * scale_w)

            y = random.randint(0, img_height - crop_height) if img_height > crop_height else 0
            x = random.randint(0, img_width - crop_width) if img_width > crop_width else 0

            crop = image[y:y + crop_height, x:x + crop_width]

            image_file_type = instance[self.image_key].split(".")[-1]
            temp_image_name = instance[self.image_key].split("/")[-1].replace(f".{image_file_type}", "")
            output_crop_name = os.path.join(self.output_folder, temp_image_name + f"_crop_{str(crop_id)}." + image_file_type)
            cv2.imwrite(output_crop_name, crop)

            temp_output_file_list.append(output_crop_name)

        instance["output_crop_images_list"] = temp_output_file_list

        return instance