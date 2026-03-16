from datasets import load_dataset


data = load_dataset("webdataset", data_files='/lpai/volumes/so-volume-bd-ga/lhp/code/DIVA/dataset/cc3m/cc3m-train-0000.tar', streaming=True)["train"]

print(data)