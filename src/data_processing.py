import tensorflow as tf
from typing import Tuple


def load_dataset(
    data_dir: str,
    img_size: Tuple[int, int] = (64, 64),
    batch_size: int = 32
) -> tf.data.Dataset:
    """
    Load dataset using tf.data from directory.

    Args:
        data_dir (str): path to dataset
        img_size (Tuple[int, int]): image size
        batch_size (int): batch size

    Returns:
        tf.data.Dataset: loaded dataset
    """

    dataset = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        image_size=img_size,
        batch_size=batch_size,
        label_mode="int",
        shuffle=True
    )

    # Normalize images to [0,1]
    dataset = dataset.map(lambda x, y: (x / 255.0, y))

    return dataset


def filter_by_label(dataset: tf.data.Dataset, target_label: int) -> tf.data.Dataset:
    """
    Filter dataset to keep only one class.
    """

    dataset = dataset.unbatch()

    dataset = dataset.filter(
        lambda x, y: tf.equal(y, tf.cast(target_label, tf.int32))
    )

    dataset = dataset.batch(32)

    return dataset

def get_class_names(data_dir: str):
    """
    Get class names from dataset directory.

    Args:
        data_dir (str): dataset path

    Returns:
        list: class names
    """

    dataset = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir
    )

    return dataset.class_names