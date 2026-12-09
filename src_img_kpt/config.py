
class Config:
    def __init__(self):
        self.img_height = 320
        self.img_width = 640

        self.seed = 2026
        self.lr = 1e-4

        '''
        self.train_data_dir = "data/short_train"
        self.val_data_dir = "data/short_val"

        '''
        self.train_data_dir = "data/ue/train"
        self.val_data_dir = "data/ue/val"

        # self.test_data_dir = "data/ue/test"
        self.test_data_dir = "data/short_test"
