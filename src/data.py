import os
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

def load_batch(file_path:str) -> tuple[np.ndarray, np.ndarray]:
    '''Lit un fichier de CIFAR10 au format pickle et :
    1) L'ouvre en binaire
    2) Récupérer les clés b'data' et b'labels' (car c'est du binaire sous python2)
    3) Reformer les images de (N, 3072) vers (N, 3, 32, 32)

    :param file_path: chemin vers le fichier de données (ici c'est un batch et il y en a 5 + test)
    :return: tuple(ndarray: images, ndarray: labels)
    '''

    with open(file_path, "rb") as f:
        batch = pickle.load(f, encoding="bytes")
    images = batch[b'data'].reshape(-1, 3,32, 32)
    labels = np.array(batch[b'labels'], dtype=np.int64)

    return images, labels

def load_cifar10_numpy(data_dir: str = "data/cifar-10-batches-py") -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    '''Charge et assemble tout le dataset en tableaux NumPy.
    1) Charger data_batch_1 à data_batch_5 et les concaténer (50 000 images).
    2) Charger test_batch (10 000 images).
    3) Renvoyer (X_train, y_train, X_test, y_test).

    :param data_dir: path vers le dossier contenant tous les batch
    :return: tuple(ndarray: X_train, ndarray: y_train, ndarray: X_test, ndarray: y_test)
    '''

    X_train = []
    y_train = []

    for i in range (1, 6):
        data_path = os.path.join(data_dir, f'data_batch_{i}')
        batch_images, y = load_batch(data_path)
        X_train.append(batch_images)
        y_train.append(y)
    X_train = np.concatenate(X_train, axis = 0)
    y_train = np.concatenate(y_train, axis = 0)

    test_path = os.path.join(data_dir, "test_batch")
    X_test, y_test = load_batch(test_path)

    return X_train, y_train, X_test, y_test

def compute_mean_std(images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    '''Calcule la moyenne et l'écart-type par canal RGB sur le jeu d'entraînement.
    1)Calculer la moyenne par canal RGB
    2)Caluler l'écart-type par canal RGB

    :param images: Tableau ndarray de forme (N, 3, 32, 32) en unit8 [0, 255]
    :return: tuple(ndarray: moyenne, ndarray: écart-type)
    '''

    images = images.astype(np.float32) / 255.0
    mean = np.mean(images, axis=(0, 2, 3)) #shape = (3,)
    std = np.std(images, axis=(0, 2, 3)) #shape = (3,)

    return mean, std

class CIFAR10Dataset(Dataset):
    '''Dataset PyTorch qui encapsule les tableaux NumPy et les normalise.'''

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
    ):
        '''stocke les données (converties en tenseurs float32/long) et les stats de normalisation.'''
        images = torch.tensor(images, dtype=torch.float32) / 255.0
        labels = torch.tensor(labels, dtype=torch.int64)
        mean = torch.tensor(mean, dtype=torch.float32)
        std = torch.tensor(std, dtype=torch.float32)
        self.images = images
        self.labels = labels
        self.mean = mean.reshape(3, 1, 1)
        self.std = std.reshape(3, 1, 1)

    def __len__(self) -> int:
        '''Renvoie le nombre total d'images.'''

        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        '''Renvoie le couple (image_normalisée, label) à l'indice idx.'''

        image = (self.images[idx] - self.mean) / self.std

        return image, self.labels[idx]

def get_dataloaders(
        data_dir: str = "data/cifar-10-batches-py",
        batch_size: int = 64,
) -> tuple[DataLoader, DataLoader]:
    '''Assemble le pipeline complet
    1) Charge les données brutes avec load_cifar10_numpy.
    2) Calcule mean et std sur X_train uniquement (pas sur X_test).
    3) Instancie CIFAR10Dataset pour train et test -> tenseur.
    4) Renvoie (train_loader, test_loader) avec shuffle=True pour train et False pour test.
    '''

    X_train, y_train, X_test, y_test = load_cifar10_numpy(data_dir)
    mean, std = compute_mean_std(X_train)

    train_dataset = CIFAR10Dataset(X_train, y_train, mean, std)
    test_dataset = CIFAR10Dataset(X_test, y_test, mean, std)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader

if __name__ == "__main__":
    train_loader, test_loader = get_dataloaders()
    images, labels = next(iter(train_loader))

    print(f"Forme des images : {images.shape}")
    print(f"Forme des labels : {labels.shape}")
    print(f"Moyenne du batch : {images.mean(dim=(0, 2, 3))}")
    print(f"Écart-type du batch : {images.std(dim=(0, 2, 3))}")

    mean = train_loader.dataset.mean
    std = train_loader.dataset.std

    fig, axes = plt.subplots(1, 11, figsize=(10, 3))
    for i, ax in enumerate(axes):
        img = (images[i] * std + mean).clamp(0, 1).permute(1, 2, 0)
        ax.imshow(img)
        ax.set_title(f"Label : {labels[i].item()}")
        ax.axis("off")
    plt.show()