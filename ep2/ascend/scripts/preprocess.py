import torch
from train_fsdp2 import (
    Arguments,
    TokenizerFactory,
    fsdp2_parse_args,
    get_template_and_fix_tokenizer,
    setup_global_logging,
)
from mindspeed_llm.fsdp2.data.data_utils import get_dataset
import glob, pyarrow.parquet as pq, collections

files = sorted(glob.glob("/work/formal/data/data/*.parquet"))
domains = collections.Counter()
for f in files:
    for b in pq.ParquetFile(f).iter_batches(columns=["domain"]):
        domains.update(b.column(0).to_pylist())
print("SOURCE", domains, flush=True)
assert (
    len(files) == 13
    and not any("reasoning" in k.lower() for k in domains)
    and sum(domains.values()) == 1231406
)
torch.distributed.init_process_group(
    "gloo", init_method="tcp://127.0.0.1:29721", rank=0, world_size=1
)
setup_global_logging(level="INFO")
a = fsdp2_parse_args(Arguments)
t = TokenizerFactory.create(a.model)
ds = get_dataset(
    get_template_and_fix_tokenizer(t, a.data), a.model, a.data, a.training, "sft", t
)
assert len(ds["train_dataset"]) == 1231406
torch.distributed.destroy_process_group()
