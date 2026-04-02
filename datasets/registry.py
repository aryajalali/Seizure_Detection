from datasets.shortterm import ShortTermDataset
from datasets.longterm import LongTermDataset
from datasets.mayo import MayoDataset
from datasets.fnusa import FNUSADataset

DATASET_REGISTRY = {
    "swec_shortterm": ShortTermDataset,
    "swec_longterm":  LongTermDataset,
    "mayo":           MayoDataset,
    "fnusa":          FNUSADataset,
}