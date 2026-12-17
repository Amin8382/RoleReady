"""Full-model QLoRA engineering smoke on two authored fixtures, from ai/."""
import argparse
import gc
from pathlib import Path
import re
import time

from roleready_ai.experiment_protocol import git
from roleready_ai.tracking import read_json, write_json, digest
from .prepare import tokenize_record


def smoke(out):
    import torch
    import mlflow
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig, set_seed
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    cfg = read_json(Path("finetuning/mission004.json"))
    prompts = ["Ask one question about testing duplicate rows.", "Ask one question about checking missing values."]
    answers = ["How would you test for duplicate rows?", "How would you check for missing values?"]
    messages = [[dict(role="system",content="Write one interview question."),dict(role="user",content=p),
                 dict(role="assistant",content=a)] for p,a in zip(prompts,answers)]
    out.mkdir(parents=True,exist_ok=False)
    mlflow.set_tracking_uri(cfg["tracking_uri"])
    mlflow.set_experiment("roleready-mission005-engineering")
    with mlflow.start_run() as run:
        set_seed(17)
        settings = dict(model=cfg["model"], revision=cfg["revision"], rank=8,alpha=16,dropout=0.,
                        seed=17,accumulation=2,learning_rate=1e-4,optimizer="AdamW",quantization="NF4 double BF16",
                        git_commit=git("rev-parse","HEAD"),dataset="two-authored-development-fixtures",
                        fixtures_sha256=digest(messages), target_modules=cfg["target_modules"],
                        device=torch.cuda.get_device_name(0),production_data_used=False)
        mlflow.log_params(settings)
        mlflow.log_dict(messages,"fixtures.json")
        mlflow.log_dict(read_json(Path(".runtime/mission005-base-hashes.json")),"verified-base-shards.json")
        mlflow.log_artifact("finetuning/requirements-windows-py311.lock.txt")
        mlflow.set_tag("data_lineage","Authored fixtures embedded in engineering.py and fixtures.json")
        mlflow.set_tag("production_release_used","false")
        mlflow.log_dict(cfg,"production-config.json")
        src=dict(revision=cfg["revision"],local_files_only=True)
        tok=AutoTokenizer.from_pretrained(cfg["model"],**src)
        rows=[tokenize_record(dict(messages=m),tok,max_length=256) for m in messages]
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        def base():
            m=AutoModelForImageTextToText.from_pretrained(cfg["model"],**src,quantization_config=quant,
                           dtype=torch.bfloat16,device_map={"":0})
            m.config.use_cache=False
            return prepare_model_for_kbit_training(m,use_gradient_checkpointing=True)
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        model=base()
        modules=[n for n,_ in model.named_modules() if re.fullmatch(cfg["target_modules"],n)]
        assert len(modules)==32
        model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,target_modules=modules,task_type="CAUSAL_LM"))
        mlflow.log_metric("load_seconds",time.perf_counter()-start)
        metrics={}
        for step in (1,2):
            opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1e-4)
            if step==2:
                opt.load_state_dict(torch.load(out/"optimizer.pt",map_location="cuda",weights_only=True))
                assert any(int(s["step"])==1 for s in opt.state.values())
            model.train()
            loss_sum=0.
            for row in rows:
                batch={k:torch.tensor([v],device="cuda") for k,v in row.items()}
                loss=model(**batch,use_cache=False).loss
                if not torch.isfinite(loss): raise ValueError("Nonfinite fixture loss")
                (loss/2).backward()
                loss_sum+=loss.item()/2
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            if norm.item()<=0: raise ValueError("Empty gradient")
            probe = next(p for p in model.parameters() if p.requires_grad and p.grad is not None and torch.count_nonzero(p.grad).item())
            before = probe.detach().clone()
            opt.step()
            delta = (probe.detach()-before).abs().max().item()
            if not delta > 0: raise ValueError("Adapter parameters did not update")
            mlflow.log_metric("adapter_parameter_max_change",delta,step=step)
            del probe,before
            opt.zero_grad(set_to_none=True)
            metrics=dict(loss=loss_sum,gradient_norm=norm.item(),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                         peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            mlflow.log_metrics(metrics,step=step)
            checkpoint=out/("checkpoint-1" if step==1 else "adapter")
            model.save_pretrained(checkpoint)
            tok.save_pretrained(checkpoint)
            if step==1: torch.save(opt.state_dict(),out/"optimizer.pt")
            del loss,opt,model
            gc.collect()
            torch.cuda.empty_cache()
            model=PeftModel.from_pretrained(base(),checkpoint,is_trainable=step==1)
        model.eval()
        prompt=tok.apply_chat_template(messages[0][:2],tokenize=True,add_generation_prompt=True,
                         enable_thinking=False,return_tensors="pt",return_dict=False).to("cuda")
        with torch.no_grad():
            generated=model.generate(prompt,max_new_tokens=64,do_sample=False,use_cache=True)
        answer=tok.decode(generated[0,prompt.shape[-1]:],skip_special_tokens=True)
        report=dict(run_id=run.info.run_id,settings=settings,metrics=metrics,generated=answer,
                    checkpoint_recovered=True,optimizer_steps=2)
        write_json(out/"result.json",report,exclusive=True)
        mlflow.log_artifacts(str(out),artifact_path="engineering")
        print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    smoke(p.parse_args().output)
