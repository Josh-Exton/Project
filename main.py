from DrowsinessWebcam import DrowsinessWebcam
from DrowsinessModel import DrowsinessModel
from DatasetCreator import DatasetCreator
from DrowsinessImage import DrowsinessImage
import numpy as np

if __name__ == "__main__":
    print("Starting program")
    random_seed = 42
    np.random.seed(random_seed)
    
    dataset_creation = False
    if dataset_creation:
        print("dataset creation started")
        creator = DatasetCreator()
        creator.build_dataset()
        print("dataset creation ended")

    retune = True
    if retune:
        print("retune started")
        csv_path = "drowsiness_dataset.csv"
        model = DrowsinessModel(retune_model=True)
        model.run()
        print("retune ended")

    model = False
    if model:
        print("model started")
        csv_path = "drowsiness_dataset.csv"
        model = DrowsinessModel(retune_model=False)
        model.run()
        print("model ended")

    real_time = False
    if real_time:
        print("real time started")
        realtime_detector = DrowsinessWebcam()
        realtime_detector.run()
        print("real time ended")
        
    image = False
    if image:
        print("image started")
        image_detector = DrowsinessImage()
        print("image ended")

    print("program finished")