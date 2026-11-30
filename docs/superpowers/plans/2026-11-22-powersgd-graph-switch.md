# PowerSGD optimized execution switch

Approved by user: “要用优化版，不然太慢了”.

Scope: switch BF16 Llama60M/130M rank32 PowerSGD to existing powersgd-r32-graph-v1. Leave GLUE/CIFAR FP32 methods and completed artifacts unchanged. Stop only the verified owned old study controller. No checkpoint exists, so interrupted seed restarts. Maintain grids, seeds, optimizer/data/schedules and original task order.

1. Preserve switch provenance and interrupt owned old study through its normal KeyboardInterrupt handling.
2. Add explicitly reviewed quality-only method equivalence to glval study reuse. Require exact source/target metadata hashes, same PowerSGD parameters except CUDA-graph execution flag, same pinned source and workload/BF16 scope; freeze diagnostic evidence hashes. Never transfer timing/elapsed metrics. Preserve original method identity in reuse provenance. Existing source/recipe/budget/rank-evidence checks remain mandatory.
3. Write failing CPU tests for alias scope/hash/direction, evidence mutation and actual old/new runtime cache reuse. Implement minimum code; run full suite and independent review.
4. Create new frozen study with original full matrix, replacing only Llama PowerSGD method. Add completed child plans as history; existing completed cells must all hit quality cache and no completed trial is relaunched. Failed/interrupted child is excluded.
5. Verify static plan and cache for the actual60M optimized trial, commit source/config/provenance, start new study on idle GPU4–7 in tmux. Verify actual startup; full graph activation after Dense prefix remains a separate evidence boundary.
