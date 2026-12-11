# Tests for the underwater image processing (underwater/enhance.py, underwater/degrade.py); they need OpenCV and NumPy only
import pytest

numpy = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from underwater.degrade import buildDegradedTestSets, degradeImage, severityLevels  # noqa: E402
from underwater.enhance import enhanceDataset, enhanceDatasetFromYaml, enhanceImage, greyWorldWhiteBalance  # noqa: E402
from underwater.prepareBrackish import arrangeDataset, getClipName, regroupByClip  # noqa: E402


# A blue-green image with a weak red channel, like an underwater photograph
def makeUnderwaterImage():
    randomGenerator = numpy.random.default_rng(0)
    image = randomGenerator.integers(0, 256, (64, 64, 3)).astype(numpy.float32)
    image[:, :, 2] *= 0.3
    return image.astype(numpy.uint8)


# Grey-world white balance makes the three channel means almost equal
def testGreyWorldEqualisesChannels():
    balanced = greyWorldWhiteBalance(makeUnderwaterImage())
    channelMeans = balanced.reshape(-1, 3).mean(axis=0)
    assert channelMeans.max() - channelMeans.min() < 12


# Enhancement keeps the shape and type of the image
def testEnhanceKeepsShape():
    image = makeUnderwaterImage()
    enhanced = enhanceImage(image)
    assert enhanced.shape == image.shape and enhanced.dtype == numpy.uint8


# Severity 0 leaves the image untouched, and each higher severity moves it further from the original
def testDegradationGrowsWithSeverity():
    image = makeUnderwaterImage()
    assert numpy.array_equal(degradeImage(image, 0), image)
    differences = [numpy.abs(degradeImage(image, severity).astype(int) - image.astype(int)).mean() for severity in severityLevels]
    assert differences == sorted(differences) and differences[-1] > differences[1] > 0
    with pytest.raises(ValueError):
        degradeImage(image, 9)


# The degraded test sets keep file names and labels, and each severity gets its own dataset YAML
def testDegradedSetsKeepLabels(tmp_path):
    from common.datasets import writeImageBgr
    writeImageBgr(tmp_path / "data" / "images" / "test" / "frame.png", makeUnderwaterImage())
    (tmp_path / "data" / "labels" / "test").mkdir(parents=True)
    (tmp_path / "data" / "labels" / "test" / "frame.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    yamlBySeverity = buildDegradedTestSets(tmp_path / "data", tmp_path / "degraded", ["fish"], severities=(0, 4))
    assert sorted(yamlBySeverity) == [0, 4]
    for severity in (0, 4):
        assert (tmp_path / "degraded" / f"severity{severity}" / "images" / "test" / "frame.png").exists()
        assert (tmp_path / "degraded" / f"severity{severity}" / "labels" / "test" / "frame.txt").read_text(encoding="utf-8").startswith("0 0.5")
    enhancedRoot = enhanceDataset(tmp_path / "data", tmp_path / "enhanced")
    assert (enhancedRoot / "images" / "test" / "frame.png").exists() and (enhancedRoot / "labels" / "test" / "frame.txt").exists()
    (tmp_path / "data" / "dataset.yaml").write_text("path: .\ntrain: images/test\nval: images/test\ntest: images/test\nnames:\n  0: fish\n", encoding="utf-8")
    enhancedYaml = enhanceDatasetFromYaml(tmp_path / "data" / "dataset.yaml", tmp_path / "enhancedFromYaml")
    assert "0: fish" in enhancedYaml.read_text(encoding="utf-8") and "test: images/test" in enhancedYaml.read_text(encoding="utf-8")
    assert (tmp_path / "enhancedFromYaml" / "images" / "test" / "frame.png").exists()


# Build a tiny Roboflow export (train/, valid/ and test/ with images/ and labels/, plus data.yaml) with the given class names
def makeRoboflowExport(exportFolder, classNames):
    for roboflowName, shardNames in (("train", ("shard_000", "shard_001")), ("valid", ("",)), ("test", ("",))):
        for shardName in shardNames:
            shardFolder = exportFolder / roboflowName / shardName
            (shardFolder / "images").mkdir(parents=True)
            (shardFolder / "labels").mkdir(parents=True)
            frameName = f"frame{shardName}"
            cv2.imwrite(str(shardFolder / "images" / f"{frameName}.jpg"), numpy.zeros((16, 16, 3), dtype=numpy.uint8))
            (shardFolder / "labels" / f"{frameName}.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            (shardFolder / "images" / "metadata.jsonl").write_text("{}\n", encoding="utf-8")
    (exportFolder / "data.yaml").write_text(f"nc: {len(classNames)}\nnames: {list(classNames)}\n", encoding="utf-8")


# The Roboflow folders are renamed to images/<split> and labels/<split> and dataset.yaml lists the test split
def testBrackishExportIsArranged(tmp_path):
    classNames = ["crab", "fish", "jellyfish", "shrimp", "small_fish", "starfish"]
    makeRoboflowExport(tmp_path / "export", classNames)
    yamlPath = arrangeDataset(tmp_path / "export", tmp_path / "out", classNames)
    datasetRoot = tmp_path / "out" / "brackish"
    assert yamlPath == datasetRoot / "dataset.yaml" and "images/test" in yamlPath.read_text(encoding="utf-8")
    assert sorted(file.name for file in (datasetRoot / "images" / "train").glob("*.jpg")) == ["frameshard_000.jpg", "frameshard_001.jpg"]
    for splitName in ("val", "test"):
        assert (datasetRoot / "images" / splitName / "frame.jpg").exists() and (datasetRoot / "labels" / splitName / "frame.txt").exists()
    assert not list((datasetRoot / "train").glob("shard_*")) and not list((datasetRoot / "images").rglob("metadata.jsonl"))


# A different class order in the download is refused, because it would mislabel every box
def testBrackishClassOrderMismatchIsRefused(tmp_path):
    makeRoboflowExport(tmp_path / "export", ["fish", "crab", "jellyfish", "shrimp", "small_fish", "starfish"])
    with pytest.raises(ValueError):
        arrangeDataset(tmp_path / "export", tmp_path / "out", ["crab", "fish", "jellyfish", "shrimp", "small_fish", "starfish"])


# Build a dataset whose clips are cut into all three splits, like the Roboflow copy: ten clips of ten frames, each frame with one box
def makeClipDataset(datasetRoot):
    for clipIndex in range(10):
        for frameIndex in range(10):
            splitName = ("val" if frameIndex == 0 else "test" if frameIndex == 1 else "train")
            imageName = f"2019-02-20_19-0{clipIndex}-02to2019-02-20_19-0{clipIndex}-13_1-{frameIndex:04d}_jpg.rf.abc"
            (datasetRoot / "images" / splitName).mkdir(parents=True, exist_ok=True)
            (datasetRoot / "labels" / splitName).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(datasetRoot / "images" / splitName / f"{imageName}.jpg"), numpy.zeros((16, 16, 3), dtype=numpy.uint8))
            (datasetRoot / "labels" / splitName / f"{imageName}.txt").write_text(f"{clipIndex % 2} 0.5 0.5 0.2 0.2\n", encoding="utf-8")


# After the re-split every clip lies in one split, images and labels moved together, the original lists were saved, and nothing was lost
def testClipResplitKeepsClipsWhole(tmp_path):
    datasetRoot = tmp_path / "brackish"
    makeClipDataset(datasetRoot)
    summary = regroupByClip(datasetRoot, 2, tmp_path / "splits")
    splitsOfClip = {}
    for splitName in ("train", "val", "test"):
        imageNames = sorted(file.stem for file in (datasetRoot / "images" / splitName).glob("*.jpg"))
        assert imageNames == sorted(file.stem for file in (datasetRoot / "labels" / splitName).glob("*.txt"))
        for imageName in imageNames: splitsOfClip.setdefault(getClipName(imageName), set()).add(splitName)
    assert len(splitsOfClip) == 10 and all(len(splits) == 1 for splits in splitsOfClip.values())
    assert sum(summary["images"].values()) == 100 and summary["images"]["val"] >= 10 and summary["images"]["test"] >= 10
    assert len((tmp_path / "splits" / "original-val.txt").read_text(encoding="utf-8").splitlines()) == 10
    assert len((tmp_path / "splits" / "train.txt").read_text(encoding="utf-8").splitlines()) == summary["images"]["train"]


# A file name that does not tell its clip is refused instead of being put in a split at random
def testUnreadableClipNameIsRefused():
    with pytest.raises(ValueError): getClipName("frame.jpg")

