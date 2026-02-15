import os
import numpy as np

DATA_PATH = './Criteo/'

def scale_all():
    for i in range(1, 11):
        print(f'Scaling Item [{i}]')

        part_path = os.path.join(DATA_PATH, f'part{i}', 'train_x.npy')
        save_path = os.path.join(DATA_PATH, f'part{i}', 'train_x2.npy')

        data = np.load(part_path)

        # First 13 columns are numerical
        part = data[:, :13]

        # Vectorized scaling
        mask = part > 2
        part[mask] = np.square(np.log(part[mask])).astype(np.int32)

        # Save modified data
        np.save(save_path, data)

    print("Scaling Complete")


if __name__ == '__main__':
    scale_all()
