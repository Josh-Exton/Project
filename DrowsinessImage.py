import pandas as pd
import cv2
from FaceFeatureExtractor import FaceFeatureExtractor
from DrowsinessModel import DrowsinessModel
from collections import deque
import numpy as np

class DrowsinessImage:
    def __init__(self):
        print("hello")