"""Explicit search protocols applied only to newly frozen runtime copies."""
import ast
import math
import random

from .common import file_hash


def prefix_steps(full_steps, fraction):
    if type(full_steps) is not int or full_steps < 1:
        raise ValueError("Expected a positive integer scheduler horizon")
    if type(fraction) not in {int, float} or not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("Search budget fraction must be finite and between zero and one")
    return math.ceil(full_steps * fraction)


def validate_search_recipe(recipe):
    work = recipe["workload"]
    budget = recipe.get("search_budget")
    split = recipe.get("validation_split")
    protocol = recipe.get("evaluation_protocol")
    if "search_budget" in recipe:
        if (not isinstance(budget, dict) or set(budget) != {"fraction"}
                or work not in {"llama", "glue"} or recipe.get("kind") == "timing"):
            raise ValueError("Search budget requires an explicit LLaMA/GLUE prefix fraction")
        prefix_steps(1, budget["fraction"])
        completion = recipe["completion"]
        if work == "llama":
            target = prefix_steps(recipe["args"]["num_training_steps"], budget["fraction"])
            if any(completion.get(key) != target for key in ("update_step", "completed_steps", "expected_steps")):
                raise ValueError("LLaMA prefix completion must match the search budget cutoff")
        elif any(key in completion for key in ("completed_epochs", "expected_epochs", "completed_steps", "expected_steps")):
            raise ValueError("GLUE prefix completion uses its dynamically computed update budget")
    if "validation_split" in recipe:
        if (work != "resnet" or not isinstance(split, dict) or set(split) != {"fraction", "seed"}
                or type(split.get("seed")) is not int or split["seed"] < 0
                or recipe.get("evaluation_split") != "validation"):
            raise ValueError("Validation split requires a ResNet training holdout with an explicit seed")
        prefix_steps(1, split["fraction"])
        if any("test" in key for key in recipe["completion"]):
            raise ValueError("Holdout completion cannot claim test-set evaluation")
    if "evaluation_protocol" in recipe and (work != "glue" or protocol != "glue-deduplicated-v2"):
        raise ValueError("Unsupported evaluation protocol")
    if budget or split or protocol:
        if recipe.get("checkpoint_policy", "none") != "none" or recipe["args"].get("checkpointing_steps") is not None:
            raise ValueError("Search protocols do not save training checkpoints")
    if work == "resnet" and recipe["args"].get("optimizer") == "adamw":
        args = recipe["args"]
        for key, default in (("beta1", .9), ("beta2", .999), ("eps", 1e-8)):
            value = args.get(key, default)
            if type(value) not in {int, float} or not math.isfinite(value) or (not 0 <= value < 1 if key != "eps" else value <= 0):
                raise ValueError("Invalid AdamW " + key)
        if any(key.startswith("muon_") for key in args):
            raise ValueError("AdamW ResNet recipes cannot include Muon arguments")


def stratified_split_indices(labels, fraction, seed):
    """Stable class-wise holdout, independent of training seed and process rank."""
    prefix_steps(1, fraction)
    if type(seed) is not int or seed < 0:
        raise ValueError("Split seed must be a nonnegative integer")
    classes = {}
    for index, label in enumerate(labels):
        classes.setdefault(label, []).append(index)
    train, validation = [], []
    generator = random.Random(seed)
    for label in sorted(classes):
        indices = classes[label][:]
        generator.shuffle(indices)
        count = round(len(indices) * fraction)
        if not 0 < count < len(indices):
            raise ValueError("Each class must have training and validation examples")
        validation.extend(indices[:count])
        train.extend(indices[count:])
    return sorted(train), sorted(validation)


def glue_evaluate(model, dataloader, accelerator, metric, is_regression=False):
    """Accelerate removes padding based on its prepared loader's actual remainder."""
    import torch
    model.eval()
    for batch in dataloader:
        with torch.no_grad():
            outputs = model(**batch)
        predictions = outputs.logits.squeeze() if is_regression else outputs.logits.argmax(dim=-1)
        predictions, references = accelerator.gather_for_metrics((predictions, batch["labels"]))
        metric.add_batch(predictions=predictions, references=references)
    return metric.compute()


def _nodes(source):
    return ast.parse(source).body


def _name(node, name):
    return isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)


def _glue(tree, recipe):
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    loop = next(n for n in main.body if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == "epoch")
    if recipe.get("search_budget"):
        fraction = recipe["search_budget"]["fraction"]
        index = next(i for i,n in enumerate(main.body) if _name(n, "lr_scheduler") and isinstance(n.value,ast.Call) and ast.unparse(n.value.func) == "accelerator.prepare")
        main.body[index+1:index+1] = _nodes(f"from glval.budgets import prefix_steps\nargs.stop_after_steps = prefix_steps(args.max_train_steps, {fraction!r})")
        for node in ast.walk(loop):
            if isinstance(node,ast.Compare) and ast.unparse(node) == "completed_steps >= args.max_train_steps":
                node.comparators[0] = ast.parse("args.stop_after_steps",mode="eval").body
        loop.body.extend(_nodes("if completed_steps >= args.stop_after_steps:\n    break"))
    # Use one common exact evaluation protocol for prefix or explicitly versioned runs.
    start = next(i for i,n in enumerate(loop.body) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func) == "model.eval")
    end = next(i for i,n in enumerate(loop.body) if _name(n,"eval_metric"))
    loop.body[start:end+1] = _nodes("from glval.budgets import glue_evaluate\neval_metric = glue_evaluate(model, eval_dataloader, accelerator, metric, is_regression)")
    tail = next(n for n in main.body if isinstance(n,ast.If) and ast.unparse(n.test) == "args.task_name == 'mnli'")
    start = next(i for i,n in enumerate(tail.body) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func) == "model.eval")
    tail.body[start:] = _nodes(
        "from glval.budgets import glue_evaluate\n"
        "matched_metric = dict(eval_metric)\n"
        "mismatched_metric = glue_evaluate(model, eval_dataloader, accelerator, metric)\n"
        "eval_metric = dict(mismatched_metric)\n"
        "eval_metric.update({f'matched_{k}': v for k, v in matched_metric.items()})\n"
        "eval_metric.update({f'mismatched_{k}': v for k, v in mismatched_metric.items()})\n"
        "logger.info(f'mnli matched: {matched_metric}, mismatched: {mismatched_metric}')")


def _resnet(tree, recipe):
    split = recipe.get("validation_split")
    adamw = recipe["args"].get("optimizer") == "adamw"
    if adamw:
        tree.body = [n for n in tree.body if not (isinstance(n,ast.ImportFrom) and n.module == "optimizer")]
        parser = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name == "parse_args")
        parser.body = [n for n in parser.body if not (
            isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id == "add_muon_args"
            or isinstance(n,ast.If) and "args.muon_scalar_" in ast.unparse(n.test))]
        index = next(i for i,n in enumerate(parser.body) if _name(n,"args"))
        parser.body[index:index] = _nodes("parser.add_argument('--optimizer', choices=['adamw'], default='adamw')\nparser.add_argument('--beta1', type=float, default=.9)\nparser.add_argument('--beta2', type=float, default=.999)\nparser.add_argument('--eps', type=float, default=1e-8)")
    if split:
        function = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name == "make_datasets")
        # No test dataset is opened during search, even on rank zero.
        for node in ast.walk(function):
            if isinstance(node,ast.If) and ast.unparse(node.test) == "rank == 0":
                node.body = [n for n in node.body if "train=False" not in ast.unparse(n)]
        function.body[-1:] = _nodes(
            "from glval.budgets import stratified_split_indices\n"
            "train_data = dataset_type(args.data_dir, train=True, download=False, transform=train_transform)\n"
            "validation_data = dataset_type(args.data_dir, train=True, download=False, transform=test_transform)\n"
            f"train_indices, validation_indices = stratified_split_indices(train_data.targets, {split['fraction']!r}, {split['seed']!r})\n"
            "return Subset(train_data, train_indices), Subset(validation_data, validation_indices)")
    main = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name == "main")
    for node in ast.walk(main):
        if adamw and _name(node,"optimizer"):
            node.value = ast.parse("torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(args.beta1, args.beta2), eps=args.eps, weight_decay=args.weight_decay)",mode="eval").body
        if isinstance(node, ast.keyword):
            if adamw:
                replacements = {"optimizer": "'adamw'", "orthogonalization_dtype": "None",
                                "compression_stage": "'DDP gradients before AdamW update'",
                                "muon_collective_bits": "0", "muon_payload_scope": "'AdamW is local; no optimizer collectives'"}
                if node.arg in replacements:
                    if node.arg == "muon_collective_bits": node.arg = "optimizer_collective_bits"
                    elif node.arg == "muon_payload_scope": node.arg = "optimizer_payload_scope"
                    key = {"optimizer_collective_bits":"muon_collective_bits","optimizer_payload_scope":"muon_payload_scope"}.get(node.arg,node.arg)
                    node.value = ast.parse(replacements[key],mode="eval").body
            if split:
                if node.arg == "evaluation_split": node.value = ast.Constant("validation")
                if node.arg in {"test_loss","test_accuracy","test_samples","best_test_accuracy","final_test_accuracy","final_test_loss"}:
                    node.arg = node.arg.replace("test", "validation")
    if adamw:
        index = next(i for i,n in enumerate(main.body) if _name(n,"config"))
        main.body[index+1:index+1] = _nodes("config.update(optimizer_class='torch.optim.AdamW', optimizer_betas=[args.beta1, args.beta2], optimizer_eps=args.eps)")
    # Record actual loader-derived completion, especially after taking a holdout.
    result_if = next(n for n in reversed(main.body) if isinstance(n,ast.If) and ast.unparse(n.test) == "rank == 0")
    index = next(i for i,n in enumerate(result_if.body) if _name(n,"result"))
    result_if.body[index+1:index+1] = _nodes(
        "result.update(completed_steps=update_step, expected_steps=args.epochs * len(trainloader), training_samples=len(trainset), "
        f"evaluation_split={recipe['evaluation_split']!r}, world_size=world_size)\n"
        "if update_step != args.epochs * len(trainloader):\n    raise RuntimeError('Incomplete ResNet training budget')")


def apply_budget_runtime(runtime, recipe):
    """Return provenance for explicit adaptations; never mutate vendor or methods."""
    work = recipe["workload"]
    enabled = (work == "glue" and (recipe.get("search_budget") or recipe.get("evaluation_protocol"))) or (
        work == "resnet" and (recipe.get("validation_split") or recipe["args"].get("optimizer") == "adamw"))
    if not enabled:
        return []
    relative = {"glue":"glue/run_glue_no_trainer_HF.py", "resnet":"pytorch-cifar/train_ddp.py"}[work]
    path = runtime / relative
    before = file_hash(path)
    tree = ast.parse(path.read_text())
    (_glue if work == "glue" else _resnet)(tree, recipe)
    text = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    compile(text,str(path),"exec")
    path.write_text(text)
    return [{"file":relative,"before":before,"after":file_hash(path),
             "reason":"Explicit search budget, evaluation protocol, training holdout or common AdamW recipe bridge."}]
