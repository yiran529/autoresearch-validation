"""Execute frozen driver fragments using CPU-only, dependency-free fixtures."""
import ast
import contextlib
import copy
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from glval import bridge
from glval.build import adapt_formal_runtime, instrument
from glval.common import ROOT, VENDOR, inventory, read_json, write_json
from glval.plans import driver_args, validate_recipe
from glval.results import inspect_job


def recipe(work):
    names = {"llama": "llama130m-muon-full-v1", "glue": "glue-sst2-roberta-adamw-3epochs-offline-v5",
             "resnet": "resnet18-cifar10-muon-full-v1"}
    return read_json(ROOT / "recipes" / (names[work] + ".json"))


def execute(nodes, namespace):
    class Fragment(ast.NodeTransformer):
        def visit_Return(self, node):
            return ast.parse("raise RuntimeError('Unexpected early driver return')").body[0]
        def visit_FunctionDef(self, node): return node
    tree = Fragment().visit(ast.Module(body=copy.deepcopy(nodes), type_ignores=[]))
    exec(compile(ast.fix_missing_locations(tree), "driver-fixture", "exec"), namespace)


class Loss(float):
    def item(self): return float(self)
    def __truediv__(self, value): return Loss(float(self) / value)


class Values(list):
    def argmax(self, **kwargs): return self
    def squeeze(self): return self


class Metric:
    def __init__(self): self.rows = []; self.counts = []
    def add_batch(self, predictions, references): self.rows.extend(zip(predictions, references))
    def compute(self):
        self.counts.append(len(self.rows))
        result = {"accuracy": sum(p == r for p, r in self.rows) / len(self.rows)}
        self.rows = []
        return result


class Model:
    def __init__(self): self.updates = 0
    def train(self): pass
    def eval(self): pass
    def __call__(self, **batch): return NS(loss=Loss(1), logits=Values(batch.get("predictions", batch["labels"])))


class SearchBudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="_test-budget-", dir=ROOT / "runs")
        self.path = Path(self.temp.name)
    def tearDown(self): self.temp.cleanup()

    def runtime(self, value):
        runtime = self.path / value["workload"]
        shutil.copytree(VENDOR, runtime)
        write_json(runtime / "recipe.json", value)
        instrument(runtime, value["workload"])
        adapt_formal_runtime(runtime, value, {"parameters": {}})
        return runtime

    def test_llama_declared_prefix_uses_ceil_without_changing_scheduler(self):
        value = recipe("llama")
        value["args"]["num_training_steps"] = 8393
        value["search_budget"] = {"fraction": .3}
        value["completion"] = {"status": "completed", "update_step": 2518, "completed_steps": 2518, "expected_steps": 2518}
        validate_recipe(value)
        args = driver_args(value, self.path, 1243)
        self.assertIn("--stop_after_steps", args)
        self.assertEqual(args[args.index("--stop_after_steps") + 1], "2518")
        self.assertEqual(args[args.index("--num_training_steps") + 1], "8393")
        tree=ast.parse((VENDOR / "c4/run_llama_pretraining.py").read_text())
        function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="training_target_steps")
        namespace={}
        execute([function],namespace)
        self.assertEqual(namespace["training_target_steps"](8393,2518),2518)
        self.assertEqual(namespace["training_target_steps"](8393,None),8393)
        value["args"]["stop_after_steps"] = 2
        with self.assertRaises(ValueError): validate_recipe(value)

    def test_rejects_malformed_or_incompatible_budget_and_split(self):
        for change in ({"search_budget": {"fraction": 0}}, {"search_budget": {"fraction": True}},
                       {"search_budget": {"fraction": float("nan")}}, {"search_budget": {"fraction": 1.1}},
                       {"search_budget": {"fraction": .3, "steps": 10}},
                       {"validation_split": {"fraction": .1, "seed": 20261120}},
                       {"evaluation_protocol": "unknown"}):
            value = recipe("llama"); value.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError): validate_recipe(value)
        value = recipe("llama"); value["search_budget"] = {"fraction": .3}
        with self.assertRaises(ValueError): validate_recipe(value)  # full completion is false evidence

    def test_llama_completion_accepts_only_cutoff(self):
        value = recipe("llama"); value["search_budget"] = {"fraction": .3}
        write_json(self.path / "recipe.json", value)
        fake_torch = NS(cuda=NS(max_memory_allocated=lambda: 12))
        with patch.object(bridge, "__file__", str(self.path / "glval/bridge.py")), patch.dict(sys.modules, {"torch": fake_torch}), patch.dict("os.environ", {"WORLD_SIZE": "4"}):
            result = bridge.completion_evidence({"args": NS(num_training_steps=8393), "update_step": 2518})
            self.assertEqual(result["expected_steps"], 2518)
            self.assertEqual(result["scheduler_steps"], 8393)
            with self.assertRaises(RuntimeError):
                bridge.completion_evidence({"args": NS(num_training_steps=8393), "update_step": 8393})

    def test_glue_prefix_executes_exact_updates_and_one_final_eval(self):
        value = recipe("glue"); value["search_budget"] = {"fraction": .3}
        value["completion"] = {"status": "completed"}
        runtime = self.runtime(value)
        tree = ast.parse((runtime / "glue/run_glue_no_trainer_HF.py").read_text())
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        start = next(i for i,n in enumerate(main.body) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "num_update_steps_per_epoch")
        end = next(i for i,n in enumerate(main.body) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "lr_scheduler" and "accelerator.prepare" in ast.unparse(n.value))
        loop = next(n for n in main.body if isinstance(n, ast.For) and ast.unparse(n.target) == "epoch")
        counter = NS(updates=0, schedule=None)
        def update(): counter.updates += 1
        accelerator = NS(prepare=lambda x:x, backward=lambda x:None, num_processes=1,
                         gather=lambda x:x, gather_for_metrics=lambda x:x)
        args = NS(gradient_accumulation_steps=1, max_train_steps=None, num_train_epochs=3,
                  lr_scheduler_type="cosine", warmup_fraction=.1, with_tracking=False,
                  resume_from_checkpoint=False, check_grad=False, checkpointing_steps=None, task_name="sst2")
        def scheduler(**kwargs): counter.schedule=kwargs; return NS(step=lambda:None)
        namespace = dict(math=math, args=args, train_dataloader=[{"labels": [0,1]}]*4,
                         eval_dataloader=[{"labels": [0,1]}], optimizer=NS(step=update, zero_grad=lambda:None, param_groups=[{"lr":1}]),
                         accelerator=accelerator, overrode_max_train_steps=True, get_scheduler=scheduler,
                         model=Model(), metric=Metric(), logger=NS(info=lambda x:None),
                         progress_bar=NS(update=lambda x:None), completed_steps=0, starting_epoch=0,
                         best_metric=None, checkpointing_steps=None, is_regression=False,
                         torch=NS(no_grad=contextlib.nullcontext, cuda=NS(max_memory_allocated=lambda:0)))
        fake_torch = namespace["torch"]
        with patch.dict(sys.modules, {"torch": fake_torch}):
            execute(main.body[start:end+1], namespace)
            # Include the inserted cutoff immediately after the scheduler preparation.
            execute(main.body[end+1:next(i for i,n in enumerate(main.body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0]) == "process_group")], namespace)
            execute([loop], namespace)
        self.assertEqual(counter.schedule["num_training_steps"], 12)
        self.assertEqual(counter.schedule["num_warmup_steps"], 1)
        self.assertEqual(counter.updates, 4)
        self.assertEqual(namespace["metric"].counts, [2])
        fake_torch = NS(cuda=NS(max_memory_allocated=lambda: 0))
        with patch.object(bridge,"__file__",str(runtime / "glval/bridge.py")), patch.dict(sys.modules,{"torch":fake_torch}), patch.dict("os.environ",{"WORLD_SIZE":"4"}):
            evidence = bridge.completion_evidence(namespace)
        self.assertEqual(evidence["expected_steps"],4)
        self.assertEqual(evidence["scheduler_steps"],12)

    def test_cifar_holdout_is_stratified_disjoint_and_uses_eval_transform(self):
        value = recipe("resnet")
        value.update(validation_split={"fraction": .1,"seed":20261120}, evaluation_split="validation")
        runtime = self.runtime(value)
        tree = ast.parse((runtime / "pytorch-cifar/train_ddp.py").read_text())
        function = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name == "make_datasets")
        class Dataset:
            def __init__(self, root, train, download, transform=None):
                self.targets = [i//10 for i in range(100)] if train else [-1]*20
                self.transform=transform; self.train=train
            def __len__(self): return len(self.targets)
        class Subset:
            def __init__(self,dataset,indices): self.dataset=dataset; self.indices=indices
            def __len__(self): return len(self.indices)
        transforms = NS(Normalize=lambda *x: "normalize", Compose=lambda x:x, RandomCrop=lambda *x,**y:"crop",
                        RandomHorizontalFlip=lambda:"flip",ToTensor=lambda:"tensor")
        namespace = dict(transforms=transforms, torchvision=NS(datasets=NS(CIFAR10=Dataset,CIFAR100=Dataset)),
                         Subset=Subset, dist=NS(barrier=lambda:None))
        execute([function],namespace)
        train, valid = namespace["make_datasets"](NS(smoke_steps=0,dataset="cifar10",data_dir="unused"),0)
        self.assertEqual((len(train),len(valid)),(90,10))
        self.assertFalse(set(train.indices) & set(valid.indices))
        self.assertEqual(set(train.indices) | set(valid.indices),set(range(100)))
        self.assertEqual(sorted(valid.dataset.targets[i] for i in valid.indices),list(range(10)))
        self.assertEqual(valid.dataset.transform,["tensor","normalize"])
        self.assertTrue(valid.dataset.train)
        self.assertEqual(namespace["make_datasets"](NS(smoke_steps=0,dataset="cifar10",data_dir="unused"),3)[1].indices,valid.indices)

    def test_resnet_adamw_executes_common_optimizer_and_parser(self):
        value=recipe("resnet"); value["args"]={k:v for k,v in value["args"].items() if not k.startswith("muon_")}
        value["args"]["optimizer"]="adamw"
        runtime=self.runtime(value)
        tree=ast.parse((runtime / "pytorch-cifar/train_ddp.py").read_text())
        parser=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="parse_args")
        import argparse
        namespace=dict(argparse=argparse,__doc__="fixture")
        execute([parser],namespace)
        args=namespace["parse_args"](["--output-dir",str(self.path),"--optimizer","adamw","--lr",".005"])
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="main")
        assign=next(n for n in main.body if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=="optimizer")
        class AdamW:
            def __init__(self,parameters,**kwargs): self.parameters=list(parameters); self.settings=kwargs
        namespace.update(torch=NS(optim=NS(AdamW=AdamW)),args=args,model=NS(parameters=lambda:iter(["weight","bias"])))
        execute([assign],namespace)
        self.assertEqual(namespace["optimizer"].settings,{"lr":.005,"betas":(.9,.999),"eps":1e-8,"weight_decay":.0005})
        self.assertEqual(namespace["optimizer"].parameters,["weight","bias"])

    def test_cifar_holdout_completion_uses_actual_loader_and_validation_sample_counts(self):
        value=recipe("resnet")
        value.update(validation_split={"fraction":.1,"seed":20261120},evaluation_split="validation")
        runtime=self.runtime(value)
        tree=ast.parse((runtime / "pytorch-cifar/train_ddp.py").read_text())
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="main")
        final=next(n for n in reversed(main.body) if isinstance(n,ast.If) and ast.unparse(n.test)=="rank == 0")
        start=next(i for i,n in enumerate(final.body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=="result")
        namespace=dict(row={"validation_samples":10},args=NS(smoke_steps=0,epochs=40),accuracy=75.,
                       test_loss=.5,update_step=120,trainloader=[1,2,3],trainset=list(range(90)),world_size=4)
        execute(final.body[start:start+3],namespace)
        self.assertEqual(namespace["result"]["final_validation_accuracy"],75.)
        self.assertEqual(namespace["result"]["validation_samples"],10)
        self.assertEqual(namespace["result"]["training_samples"],90)
        self.assertEqual(namespace["result"]["expected_steps"],120)
        self.assertEqual(namespace["result"]["evaluation_split"],"validation")
        namespace["update_step"]=119
        with self.assertRaises(RuntimeError): execute(final.body[start:start+3],namespace)

    def test_mnli_tail_evaluates_deduplicated_splits_with_both_metrics(self):
        value=recipe("glue"); value["args"]["task_name"]="mnli"; value["evaluation_protocol"]="glue-deduplicated-v2"
        runtime=self.runtime(value)
        tree=ast.parse((runtime / "glue/run_glue_no_trainer_HF.py").read_text())
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="main")
        tail=next(n for n in main.body if isinstance(n,ast.If) and ast.unparse(n.test)=="args.task_name == 'mnli'")
        # The matched eval has already run; mismatched padding must be removed too.
        metric=Metric()
        accelerator=NS(prepare=lambda x:x, gather=lambda x:x, gather_for_metrics=lambda pair:tuple(Values(v[:2]) for v in pair))
        namespace=dict(args=NS(task_name="mnli",per_device_eval_batch_size=8),eval_metric={"accuracy":.75},
                       processed_datasets={"validation_mismatched":[{"labels":[0,1,1],"predictions":[0,0,1]}]},
                       DataLoader=lambda data,**kw:data,data_collator=None,accelerator=accelerator,model=Model(),metric=metric,
                       logger=NS(info=lambda x:None),torch=NS(no_grad=contextlib.nullcontext))
        with patch.dict(sys.modules,{"torch":namespace["torch"]}): execute([tail],namespace)
        self.assertEqual(namespace["eval_metric"]["matched_accuracy"],.75)
        self.assertEqual(namespace["eval_metric"]["mismatched_accuracy"],.5)
        self.assertEqual(metric.counts,[2])

    def test_result_validation_checks_dynamic_prefix_against_scheduler_horizon(self):
        value=recipe("glue"); value["search_budget"]={"fraction":.3}; value["completion"]={"status":"completed"}
        job={"output":"output", "method_id":"dense", "runtime_files":{"hook.py":"abc"}}
        for rank in range(4):
            write_json(self.path / "output" / f"runtime-rank-{rank}.json", {
                "method_id":"dense", "hook_registrations":1, "hook_calls":4,
                "last_bucket_calls":4,"hook_source":"hook.py","hook_sha256":"abc"})
        raw={"status":"completed", "scheduler_steps":12, "expected_steps":4, "completed_steps":4,"eval_accuracy":.5}
        write_json(self.path / "output/all_results.json",raw)
        self.assertEqual(inspect_job(self.path,job,value)["status"],"verified")
        for changes in ({"expected_steps":12,"completed_steps":12}, {"scheduler_steps":None},
                        {"scheduler_steps":0}, {"expected_steps":3,"completed_steps":3}):
            write_json(self.path / "output/all_results.json",{**raw,**changes})
            with self.subTest(changes=changes):
                self.assertEqual(inspect_job(self.path,job,value)["status"],"invalid")

    def test_no_protocol_recipe_leaves_driver_bytes_unchanged(self):
        value=recipe("glue")
        runtime=self.path / "unchanged"
        shutil.copytree(VENDOR,runtime)
        instrument(runtime,"glue")
        before=inventory(runtime)
        adapt_formal_runtime(runtime,value,{"parameters":{}})
        self.assertEqual(inventory(runtime),before)

    def test_runtime_adaptations_preserve_vendor_and_record_hashes(self):
        before=inventory(VENDOR)
        value=recipe("glue"); value["evaluation_protocol"]="glue-deduplicated-v2"
        runtime=self.runtime(value)
        records=read_json(runtime/"formal_adaptations.json")
        self.assertTrue(records)
        self.assertNotEqual(records[0]["before"],records[0]["after"])
        self.assertEqual(inventory(VENDOR),before)
