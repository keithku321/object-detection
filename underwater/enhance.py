# Classical underwater image enhancement for experiment U1: grey-world white balance followed by CLAHE.
# The thesis check compares "classical enhancement + plain YOLO26" with "attention model, no enhancement".
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from common.datasets import listImages, readImageBgr, writeDatasetYaml, writeImageBgr

# CLAHE contrast limit; higher values give stronger local contrast and more noise
claheClipLimit = 2.0
# CLAHE tile grid; the image is split into this many tiles per side and each tile is equalised separately
claheTileGridSize = (8, 8)


# Grey-world white balance: scale each colour channel so that all three channel means become equal
# Underwater images lose red first, so this lifts the red channel and removes the blue-green cast
def greyWorldWhiteBalance(imageBgr):
    image = imageBgr.astype(np.float32)
    channelMeans = image.reshape(-1, 3).mean(axis=0)
    gains = channelMeans.mean() / np.maximum(channelMeans, 1e-6)
    return np.clip(image * gains, 0, 255).astype(np.uint8)


# CLAHE on the lightness channel only, so colours are not shifted
def applyClahe(imageBgr, clipLimit=claheClipLimit, tileGridSize=claheTileGridSize):
    lightness, greenRed, blueYellow = cv2.split(cv2.cvtColor(imageBgr, cv2.COLOR_BGR2LAB))
    equaliser = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)
    return cv2.cvtColor(cv2.merge((equaliser.apply(lightness), greenRed, blueYellow)), cv2.COLOR_LAB2BGR)


# The full classical pipeline used in experiment U1
def enhanceImage(imageBgr):
    return applyClahe(greyWorldWhiteBalance(imageBgr))


# Write an enhanced copy of a YOLO dataset: images of the chosen splits are enhanced, label folders are copied unchanged
# Splits that do not exist in the source are skipped. Returns the target root folder.
def enhanceDataset(sourceRoot, targetRoot, splitNames=("train", "val", "test")):
    sourceRoot, targetRoot = Path(sourceRoot), Path(targetRoot)
    for splitName in splitNames:
        sourceImages = sourceRoot / "images" / splitName
        if not sourceImages.exists(): continue
        for imagePath in listImages(sourceImages):
            writeImageBgr(targetRoot / "images" / splitName / imagePath.name, enhanceImage(readImageBgr(imagePath)))
        sourceLabels = sourceRoot / "labels" / splitName
        if sourceLabels.exists(): shutil.copytree(sourceLabels, targetRoot / "labels" / splitName, dirs_exist_ok=True)
    return targetRoot


# Enhanced copy of the dataset that a dataset.yaml describes, with its own dataset.yaml (same class names); returns the new yaml path
# The yaml is written last, so an interrupted copy has none and the next call redoes it; a finished copy is kept as it is
def enhanceDatasetFromYaml(sourceYaml, targetRoot):
    targetRoot = Path(targetRoot).resolve()
    targetYaml = targetRoot / "dataset.yaml"
    if targetYaml.exists(): return targetYaml
    settings = yaml.safe_load(Path(sourceYaml).read_text(encoding="utf-8"))
    sourceRoot = Path(settings["path"])
    if not sourceRoot.is_absolute(): sourceRoot = Path(sourceYaml).parent / sourceRoot
    names = settings["names"]
    classNames = [names[number] for number in sorted(names)] if isinstance(names, dict) else list(names)
    enhanceDataset(sourceRoot, targetRoot)
    return writeDatasetYaml(targetRoot, classNames, testSplit="images/test" if settings.get("test") else None)


# Command line entry point: python -m underwater.enhance --source <dataset.yaml> --output <folder>
def main():
    parser = argparse.ArgumentParser(description="Write a grey-world + CLAHE copy of a YOLO dataset (experiment U1)")
    parser.add_argument("--source", required=True, help="dataset.yaml of the source dataset")
    parser.add_argument("--output", required=True, help="folder of the enhanced copy; it gets its own dataset.yaml")
    arguments = parser.parse_args()
    print(f"Enhanced dataset: {enhanceDatasetFromYaml(arguments.source, arguments.output)}")


if __name__ == "__main__":
    main()
