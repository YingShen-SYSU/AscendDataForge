import cv2
import os
import numpy as np

from utils import Modifier


class Image_Canny_Modifier(Modifier):

    def __init__(
        self,
        low_threshold=30,
        high_threshold=100,
        operator_name="image_canny_modifier",
        accelerator="cpu",
        image_key="image_path",
        output_folder="./output/",
        *args,
        **kwargs,
    ):

        super(Modifier, self).__init__(operator_name, accelerator, *args, **kwargs)

        self.image_key = image_key
        self.output_folder = output_folder
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold


    def process(self, instance):

        if not self.accelerator == "cpu":
            raise ValueError(f"Only need cpu for {self.operator_name}.")

        image = cv2.imread(instance[self.image_key], cv2.IMREAD_GRAYSCALE)

        canny_edges = cv2.Canny(image, self.low_threshold, self.high_threshold)

        os.makedirs(self.output_folder, exist_ok=True)
        original_image_name = instance[self.image_key].split("/")[-1]
        output_image_path = os.path.join(self.output_folder, "canny_" + original_image_name)

        cv2.imwrite(output_image_path, canny_edges)

        instance["output_image_path"] = output_image_path

        return instance