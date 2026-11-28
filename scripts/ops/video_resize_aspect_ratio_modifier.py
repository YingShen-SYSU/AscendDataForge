import cv2
import os
import shutil

from utils import Modifier


class Video_Resize_Aspect_Ratio_Modifier(Modifier):

    def __init__(
        self,
        operator_name="video_resize_aspect_ratio_modifier",
        accelerator="cpu",
        target_aspect_ratio_range=[1.7, 1.9], # width / height
        video_key="video_path",
        output_folder="./output/",
        *args,
        **kwargs,
    ):

        super(Modifier, self).__init__(operator_name, accelerator, *args, **kwargs)

        self.video_key = video_key
        self.output_folder = output_folder
        self.target_aspect_ratio_range = target_aspect_ratio_range


    def process(self, instance):

        if not self.accelerator == "cpu":
            raise ValueError(f"Only need cpu for {self.operator_name}.")

        # Open video file
        input_path = instance[self.video_key]
        output_video_path = os.path.join(self.output_folder, "output_" + input_path.split("/")[-1])
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Unable to open the video file: {input_path}")
        os.makedirs(self.output_folder, exist_ok=True)

        # Calculate the original aspect ratio
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        original_aspect_ratio = width / height

        # The current aspect ratio is within the target range and does not need to be adjusted
        if self.target_aspect_ratio_range[0] <= original_aspect_ratio <= self.target_aspect_ratio_range[1]:
            shutil.copy(input_path, output_video_path)
            instance["output_video_path"] = output_video_path

            return instance

        
        if abs(original_aspect_ratio - self.target_aspect_ratio_range[0] < original_aspect_ratio - self.target_aspect_ratio_range[1]):
            target_aspect_ratio = self.target_aspect_ratio_range[0]
        else:
            target_aspect_ratio = self.target_aspect_ratio_range[1]

        if original_aspect_ratio > target_aspect_ratio:
            # Too wide, add black borders on top and bottom
            new_height = int(width / target_aspect_ratio)
            padding_top = (new_height - height) // 2
            padding_bottom = new_height - height - padding_top
            padding_left = 0
            padding_right = 0
            out_width = width
            out_height = new_height
        else:
            # Too high, add left and right black borders
            new_width = int(height * target_aspect_ratio)
            padding_left = (new_width - width) // 2
            padding_right = new_width - width - padding_left
            padding_top = 0
            padding_bottom = 0
            out_width = new_width
            out_height = height
        
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (out_width, out_height))
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            if padding_top > 0 or padding_bottom > 0 or padding_left > 0 or padding_right > 0:
                padded_frame = cv2.copyMakeBorder(
                    frame, 
                    padding_top, padding_bottom, 
                    padding_left, padding_right, 
                    cv2.BORDER_CONSTANT, 
                    value=[0, 0, 0]  # black
                )
            else:
                padded_frame = frame
            
            if (out_width, out_height) != (padded_frame.shape[1], padded_frame.shape[0]):
                padded_frame = cv2.resize(padded_frame, (out_width, out_height))
                
            out.write(padded_frame)
            frame_count += 1

        cap.release()
        out.release()

        instance["output_video_path"] = output_video_path

        return instance