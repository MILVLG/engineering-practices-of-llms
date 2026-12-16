import sys
from pathlib import Path

task, ckpt, root, port = sys.argv[1:]
port = int(port)
model = Path(ckpt).name
data = str(Path(root) / task)
limit, batch = (1024, 64) if task == "humaneval" else (2048, 192)
print(f"""from ais_bench.benchmark.models import VLLMCustomAPIChat
from ais_bench.benchmark.datasets import GSM8KDataset, Gsm8kEvaluator
from ais_bench.benchmark.openicl.icl_prompt_template import PromptTemplate
from ais_bench.benchmark.openicl.icl_retriever import ZeroRetriever
from ais_bench.benchmark.openicl.icl_inferencer import GenInferencer
models=[dict(attr='service', type=VLLMCustomAPIChat, abbr={model!r},path={ckpt!r},model={model!r},stream=False,host_ip='127.0.0.1',host_port={port},max_out_len={limit},batch_size={batch},retry=2,request_rate=0,generation_kwargs=dict(temperature=0,seed=42,stop_token_ids=[65512,65510]))]
datasets=[dict(abbr={task!r},type=GSM8KDataset,path={data!r},reader_cfg=dict(input_columns=['question'],output_column='answer'),infer_cfg=dict(prompt_template=dict(type=PromptTemplate,template=dict(round=[dict(role='HUMAN',prompt='{{question}}')])),retriever=dict(type=ZeroRetriever),inferencer=dict(type=GenInferencer)),eval_cfg=dict(evaluator=dict(type=Gsm8kEvaluator)))]
""")
