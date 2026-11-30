# LR search and three-seed validation

Approved in conversation on 2026-11-20, including Astra review and user “开始”.

Scope: Llama 60M and 130M Muon; eight GLUE tasks AdamW; ResNet18 CIFAR10/100 AdamW. Exclude 350M and timing. Search seed 1243; final seeds 1243,1244,1245. Each method/rank selects independently. Llama and SST2/QNLI/QQP/MNLI search complete-schedule prefixes (ceil 30%); small GLUE and CIFAR search full epochs. Preserve full warmup/scheduler horizon and compression onset.

Grids: Muon matrix LR 60M [.01,.02,.04],130M [.005,.01,.02], scalar LR .001; GLUE [1e-5,2e-5,4e-5]; CIFAR10 [.0025,.005,.01], CIFAR100 [.00025,.0005,.001]. One outward factor-two extension when initial boundary wins, at most one per method. Tie chooses smaller LR. Nonfinite/diverged candidates are invalid, infrastructure failure blocks that cell rather than selecting from incomplete grid. Three seeds include search seed and are not independent confirmation.

CIFAR uses a fixed stratified 10% train holdout (split seed 20261120); no random eval augmentation; 40 epochs on 90% data for search, full train for final. Recompute updates, retain step-defined compression settings. Test never selects LR.

Reuse requires complete verified evidence, exact LR/seed and budget, data and optimizer/schedule identity, and compatible actual training/method sources. Full results cannot stand in for prefix metrics. Historical artifacts are read-only. Rejected or unverifiable reuse must be explicit, never silently match by LR alone. No exact checkpoint continuation assumption.

Use glval plan/run and an integrated study subcommand for orchestration; no independent controller. Artifacts remain under new runs directories. No dependency/environment/source-repository changes. Do not move or rewrite existing artifacts. Commit core results/provenance, exclude detailed logs/traces/runtime/checkpoints. GPU execution is authorized, allocation must be idle and locked; detached long-running workflow, no agent polling until completion.
